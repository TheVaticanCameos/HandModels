import trimesh  # 机械手网格生成与导出
import numpy as np
import pytorch_kinematics as pk
import torch
from pytorch_kinematics.urdf_parser_py.urdf import URDF, Mesh, Box, Cylinder, Sphere
import os
import transforms3d
from typing import Optional, Dict, List


class ShadowHand:
    # 基于URDF的ShadowHand模型：前向运动学与网格处理
    def __init__(self, urdf_path: str, part_dir: str, hand_scale: float = 1.0) -> None:
        self.robot = pk.build_chain_from_urdf(open(urdf_path).read())  # 运动学链
        self.current_status: Dict[str, torch.Tensor] = {}
        self.mesh_verts: Dict[str, np.ndarray] = {}
        self.mesh_faces: Dict[str, np.ndarray] = {}
        self.visual = URDF.from_xml_string(open(urdf_path).read())  # 可视化几何
        self.part_dir = part_dir
        self.scale = hand_scale
        self.offset: Optional[np.ndarray] = None
        self.R = trimesh.transformations.rotation_matrix(np.radians(-90), [0, 1, 0])  # 统一坐标到PLY约定
        self._prepare_mesh()
        self.dof = len(self.robot.get_joint_parameter_names())

    def _prepare_mesh(self) -> bool:
        # 读取URDF中的各连杆几何并转换到本坐标系
        for link in self.visual.links:
            if link.name == 'forearm':
                continue
            if len(link.visuals) == 0:
                continue
            if type(link.visuals[0].geometry) is Mesh:
                filename = link.visuals[0].geometry.filename.split('/')[-1]
                mesh = trimesh.load(os.path.join(self.part_dir, filename), force='mesh', process=False)
            elif type(link.visuals[0].geometry) is Box:
                mesh = trimesh.primitives.Box(extents=link.visuals[0].geometry.size)
            elif type(link.visuals[0].geometry) is Cylinder:
                mesh = trimesh.primitives.Cylinder(radius=link.visuals[0].geometry.radius, height=link.visuals[0].geometry.length)
            elif type(link.visuals[0].geometry) is Sphere:
                mesh = trimesh.primitives.Sphere(radius=link.visuals[0].geometry.radius)
            else:
                raise NotImplementedError
            try:
                scale = np.array(link.visuals[0].geometry.scale).reshape([1, 3])
            except AttributeError:
                scale = np.array([[1, 1, 1]])
            try:
                rotation = transforms3d.euler.euler2mat(*link.visuals[0].origin.rpy)
                translation = np.reshape(link.visuals[0].origin.xyz, [1, 3])
            except AttributeError:
                rotation = transforms3d.euler.euler2mat(0, 0, 0)
                translation = np.array([[0, 0, 0]])
            
            self.mesh_verts[link.name] = np.array(mesh.vertices) * scale  # 应用URDF缩放
            self.mesh_verts[link.name] = self.mesh_verts[link.name][:, [0, 2, 1]]
            self.mesh_verts[link.name][:, 1] *= -1
            self.mesh_verts[link.name] = np.matmul(rotation, self.mesh_verts[link.name].T).T + translation  # 原点偏移
            self.mesh_faces[link.name] = np.array(mesh.faces)
        
        return True

    def get_meshes_from_joint(self, joint_angles: torch.Tensor) -> List[trimesh.Trimesh]:
        # 由关节角前向运动学得到各连杆变换，并生成网格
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
        self.current_status = self.robot.forward_kinematics(torch.zeros(size=(1, 24)))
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

    def debug(self, joint_angles: torch.Tensor, global_orient: torch.Tensor, global_transl: torch.Tensor):
        # 调试用，可视化当前姿态下的手网格
        hand_mesh_list = self.get_meshes_from_joint(joint_angles)
        hand_trimesh = self.merge_meshes(hand_mesh_list, subtract_offset=False, use_R=False)
        verts = hand_trimesh.vertices
        
        # 应用全局旋转（轴角）和平移
        angle = torch.norm(global_orient, dim=-1, keepdim=True) + 1e-8
        axis = global_orient / angle
        rot_mat = pk.axis_angle_to_matrix(axis * angle)
        verts = torch.matmul(rot_mat, torch.from_numpy(verts).float().T).T.numpy()
        verts += global_transl.detach().cpu().numpy()
        hand_trimesh.vertices = verts
        
        hand_trimesh.export("./debug_hand.ply")
