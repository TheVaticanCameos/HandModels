import trimesh  # 机械手网格生成与导出
import numpy as np
import pytorch_kinematics as pk
import torch
from pytorch_kinematics.urdf_parser_py.urdf import URDF
import os
import xml.etree.ElementTree as ET

from mesh_utils import parse_origin, as_mesh, apply_transform, create_primitive_mesh

from typing import Optional, Dict, List


class Allegro:
    # 基于URDF的AllegroHand模型：前向运动学与网格处理
    def __init__(self, urdf_path: str, part_dir: str, hand_scale: float = 1.0) -> None:
        self.robot = pk.build_chain_from_urdf(open(urdf_path).read())
        self.current_status: Dict[str, torch.Tensor] = {}
        self.mesh_verts: Dict[str, np.ndarray] = {}
        self.mesh_faces: Dict[str, np.ndarray] = {}
        self.visual = URDF.from_xml_string(open(urdf_path).read())  # 可视化几何
        self.urdf_path = urdf_path
        self.part_dir = part_dir
        self.scale = hand_scale
        self.offset: Optional[np.ndarray] = None
        R_x = trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0])
        R_y = trimesh.transformations.rotation_matrix(np.radians(-90), [0, 0, 1])
        self.R = np.dot(R_y, R_x)
        # self.R = trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0])
        self.dof = len(self.robot.get_joint_parameter_names())
        self._prepare_mesh()

    def _prepare_mesh(self) -> bool:
        urdf_dir = os.path.dirname(self.urdf_path)
        tree = ET.parse(self.urdf_path)
        root = tree.getroot()
        
        for link in root.findall("link"):
            link_name = link.attrib["name"]
            if link_name in self.robot.get_link_names():
                geom_index = "visual"
                link_mesh = []
                for visual in link.findall(".//" + geom_index):
                    geometry = visual.find("geometry")
                    xyz, rotation = parse_origin(visual)              
                    try:
                        if geometry[0].tag.endswith("mesh"):
                            mesh_filename = geometry[0].attrib["filename"]
                            if mesh_filename.startswith("package://"):
                                mesh_filename = mesh_filename.replace("package://", self.part_dir + "/")
                            full_mesh_path = os.path.join(urdf_dir, mesh_filename)
                            mesh = as_mesh(trimesh.load(full_mesh_path))
                            scale = np.fromstring(geometry[0].attrib.get("scale", "1 1 1"), sep=" ")
                            mesh.apply_scale(scale)
                            mesh = apply_transform(mesh, xyz, rotation)
                            link_mesh.append(mesh)
                        else:  # Handle primitive shapes
                            mesh = create_primitive_mesh(geometry[0], xyz, rotation)
                            scale = np.fromstring(geometry[0].attrib.get("scale", "1 1 1"), sep=" ")
                            mesh.apply_scale(scale)
                            link_mesh.append(mesh)
                    except Exception as e:
                        print(f"Failed to load geometry for {link_name}: {e}")
                if len(link_mesh) == 0:
                    continue
                elif len(link_mesh) > 1:
                    link_trimesh = as_mesh(trimesh.Scene(link_mesh))
                elif len(link_mesh) == 1:
                    link_trimesh = link_mesh[0]

            self.mesh_verts[link_name] = np.array(link_trimesh.vertices)
            self.mesh_faces[link_name] = np.array(link_trimesh.faces)
        
        return True

    def get_meshes_from_joint(self, joint_angles: torch.Tensor) -> List[trimesh.Trimesh]:
        data = []
        self.current_status = self.robot.forward_kinematics(joint_angles)
        for _, link_name in enumerate(self.mesh_verts):
            if link_name in ['forearm']:
                continue
            trans_matrix = self.current_status[link_name].get_matrix().squeeze(0)
            trans_matrix = trans_matrix.detach().cpu().numpy()
            v = self.mesh_verts[link_name]
            transformed_v = np.concatenate([v, np.ones([len(v), 1])], axis=-1)
            transformed_v = np.matmul(trans_matrix, transformed_v.T).T[:, :3]
            transformed_v = transformed_v * self.scale
            f = self.mesh_faces[link_name]
            data.append(trimesh.Trimesh(vertices=transformed_v, faces=f))
        return data

    def get_template_meshes_from_joint(self) -> List[trimesh.Trimesh]:
        # 零姿态参考网格，用于计算整体偏移
        data = []
        self.current_status = self.robot.forward_kinematics(torch.zeros(size=(1, self.dof)))
        for _, link_name in enumerate(self.mesh_verts):
            if link_name in ['forearm']:
                continue
            trans_matrix = self.current_status[link_name].get_matrix().squeeze(0)
            trans_matrix = trans_matrix.detach().cpu().numpy()
            v = self.mesh_verts[link_name]
            transformed_v = np.concatenate([v, np.ones([len(v), 1])], axis=-1)
            transformed_v = np.matmul(trans_matrix, transformed_v.T).T[:, :3]
            transformed_v = transformed_v * self.scale
            f = self.mesh_faces[link_name]
            data.append(trimesh.Trimesh(vertices=transformed_v, faces=f))
        return data

    def compute_template_offset(self, save_parts_dir: Optional[str] = None) -> np.ndarray:
        # 合并零姿态网格，取质心作为偏移，用于坐标对齐
        hand_mesh_list = self.get_template_meshes_from_joint()
        if save_parts_dir is not None:
            os.makedirs(save_parts_dir, exist_ok=True)
            for i, hand_mesh in enumerate(hand_mesh_list):
                hand_mesh.export(os.path.join(save_parts_dir, f"hand_part_{i}.ply"))
        all_vertices = []
        all_faces = []
        vertex_offset = 0
        for hand_mesh in hand_mesh_list:
            all_vertices.append(hand_mesh.vertices)
            all_faces.append(hand_mesh.faces + vertex_offset)
            vertex_offset += len(hand_mesh.vertices)
        all_vertices = np.concatenate(all_vertices, axis=0)
        all_faces = np.concatenate(all_faces, axis=0)
        hand_trimesh = trimesh.Trimesh(vertices=all_vertices, faces=all_faces)
        self.offset = hand_trimesh.centroid
        return self.offset

    def merge_meshes(self, mesh_list: List[trimesh.Trimesh], substract_offset: bool = True, use_R: bool = True) -> trimesh.Trimesh:
        # 合并多连杆网格，必要时减去质心偏移并统一坐标
        all_vertices = []
        all_faces = []
        vertex_offset = 0
        for hand_mesh in mesh_list:
            all_vertices.append(hand_mesh.vertices)
            all_faces.append(hand_mesh.faces + vertex_offset)
            vertex_offset += len(hand_mesh.vertices)
        all_vertices = np.concatenate(all_vertices, axis=0)
        if substract_offset and self.offset is not None:
            all_vertices = all_vertices - self.offset
        all_faces = np.concatenate(all_faces, axis=0)
        hand_trimesh = trimesh.Trimesh(vertices=all_vertices, faces=all_faces)
        if use_R:
            hand_trimesh.apply_transform(self.R)
        return hand_trimesh

    def update_status(self, q: torch.Tensor) -> None:
        if q.shape[-1] != self.dof:
            from rotation_utils import q_rot6d_to_q_euler
            q = q_rot6d_to_q_euler(q)
        self.current_status = self.robot.forward_kinematics(q.unsqueeze(0))

    def get_trimesh_q(self, q: torch.Tensor) -> Dict[str, trimesh.Trimesh]:
        self.update_status(q)
        scene = trimesh.Scene()
        for link_name in self.mesh_verts:
            if link_name in ['forearm']:
                continue
            mesh_transform_matrix = self.current_status[link_name].get_matrix().squeeze(0).cpu().numpy()
            scene.add_geometry(trimesh.Trimesh(vertices=self.mesh_verts[link_name], faces=self.mesh_faces[link_name]).copy().apply_transform(mesh_transform_matrix))

        vertices = []
        faces = []
        vertex_offset = 0
        for geom in scene.geometry.values():
            if isinstance(geom, trimesh.Trimesh):
                vertices.append(geom.vertices)
                faces.append(geom.faces + vertex_offset)
                vertex_offset += len(geom.vertices)
        all_vertices = np.vstack(vertices) if len(vertices) > 0 else np.zeros((0, 3))
        all_faces = np.vstack(faces) if len(faces) > 0 else np.zeros((0, 3), dtype=int)

        parts: Dict[str, trimesh.Trimesh] = {}
        for link_name in self.mesh_verts:
            if link_name in ['forearm']:
                continue
            mesh_transform_matrix = self.current_status[link_name].get_matrix().squeeze(0).cpu().numpy()
            part_mesh = trimesh.Trimesh(vertices=self.mesh_verts[link_name], faces=self.mesh_faces[link_name]).copy().apply_transform(mesh_transform_matrix)
            parts[link_name] = part_mesh

        visual = trimesh.Trimesh(vertices=all_vertices, faces=all_faces)
        visual.apply_transform(self.R)
        for k in parts:
            parts[k].apply_transform(self.R)

        return {
            'visual': visual,
            'parts': parts
        }

    def align_object_mesh(self, obj_mesh: trimesh.Trimesh, hand_rot_mat: torch.Tensor, global_trans: torch.Tensor, scale: float) -> trimesh.Trimesh:
        # 将物体顶点从世界坐标转换到手坐标，并减去偏移
        obj_mesh.apply_scale(scale)
        obj_vertices = obj_mesh.vertices
        obj_vertices = obj_vertices - global_trans.detach().cpu().numpy()
        obj_vertices = np.matmul(hand_rot_mat.detach().cpu().numpy().T, obj_vertices.T).T
        if self.offset is not None:
            obj_vertices = obj_vertices - self.offset
        obj_mesh.vertices = obj_vertices
        obj_mesh.apply_transform(self.R)
        return obj_mesh

    def process_one(
        self,
        hand_rot_mat: torch.Tensor,
        joint_angle: torch.Tensor,
        global_trans: torch.Tensor,
        object_vertices: np.ndarray,
        object_faces: np.ndarray,
        target_name: str
    ) -> bool:
        obj_mesh = trimesh.Trimesh(vertices=object_vertices, faces=object_faces)
        obj_mesh = self.align_object_mesh(obj_mesh, hand_rot_mat, global_trans, scale=1.0)  # 对齐并导出物体
        obj_mesh.export(target_name + "_object.ply")
        hand_mesh_list = self.get_meshes_from_joint(joint_angle.unsqueeze(0))
        hand_trimesh = self.merge_meshes(hand_mesh_list, substract_offset=True)  # 合并并导出手
        hand_trimesh.export(target_name + "_hand.ply")
        return True
