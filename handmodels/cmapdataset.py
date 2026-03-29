import os
import torch
from torch.utils.data import Dataset
import numpy as np
import trimesh
import json

from shadowhand import ShadowHand
from allegro import Allegro
from barrett import Barrett
from rotation_utils import q_euler_to_q_rot6d, rot6d_to_matrix

from typing import Dict, Any, List


class CMapDataset(Dataset):
    def __init__(
        self, 
        cmap_path: str,
        object_path: str,
        pc_path: str,
        split_json_path: str,
    ) -> None:
        cmap = torch.load(cmap_path, map_location="cpu", weights_only=False)
        self.info: Dict[str, Any] = cmap['info']
        self.metadata: List[Dict[str, Any]] = cmap['metadata']
        del cmap

        self.object_pcs = torch.load(pc_path, map_location="cpu", weights_only=False)

        with open(split_json_path, 'r') as f:
            split_json = json.load(f)
        
        self.train_objects = split_json["train"]
        self.val_objects = split_json["validate"]

        self.object_path = object_path
    
    def filter(self, hand_type: str) -> List[int]:
        target_idx = []
        for i in range(len(self.metadata)):
            mdata = self.metadata[i]
            if mdata[3] == hand_type:
                target_idx.append(i)
        
        return target_idx


class CMapDatasetShadowHand(CMapDataset):
    def __init__(
        self, 
        cmap_path: str,
        object_path: str,
        pc_path: str,
        urdf_path: str,
        part_path: str,
        split_json_path: str,
        hand_scale: float = 1.0,
    ) -> None:
        super().__init__(
            cmap_path=cmap_path,
            object_path=object_path,
            pc_path=pc_path,
            split_json_path=split_json_path,
        )
        self.shadowhand = ShadowHand(urdf_path=urdf_path, part_dir=part_path, hand_scale=hand_scale)
        self.hand_type = "shadowhand"
        target_idx = self.filter(self.hand_type)
        self.metadata = [self.metadata[i] for i in target_idx]

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, idx: int):
        _, joint_positions, object_name, _ = self.metadata[idx]
        object_pc = self.object_pcs[object_name]
        
        q_rot6d = q_euler_to_q_rot6d(joint_positions)
        global_transl, global_rot6d, qpos = q_rot6d[..., :3], q_rot6d[..., 3:9], q_rot6d[..., 9:]
        global_rot_mat = rot6d_to_matrix(global_rot6d)
        
        H1 = np.eye(4)
        H1[:3, :3] = global_rot_mat.numpy()
        H1[:3, 3] = global_transl.numpy()

        object_trimesh = trimesh.load(os.path.join(self.object_path, object_name.split("+")[0], object_name.split("+")[1], object_name.split("+")[1] + ".stl"))
        
        hand_mesh_list = self.shadowhand.get_meshes_from_joint(qpos.unsqueeze(0))
        hand_trimesh = self.shadowhand.merge_meshes(hand_mesh_list, substract_offset=False, use_R=False)

        hand_trimesh.apply_transform(H1) 

        hand_trimesh.export("test-hand.ply")
        object_trimesh.export("test-object.ply")
        

class CMapDatasetAllegro(CMapDataset):
    def __init__(
        self, 
        cmap_path: str,
        object_path: str,
        pc_path: str,
        urdf_path: str,
        part_path: str,
        split_json_path: str,
        hand_scale: float = 1.0,
    ) -> None:
        super().__init__(
            cmap_path=cmap_path,
            object_path=object_path,
            pc_path=pc_path,
            split_json_path=split_json_path,
        )
        self.allegro = Allegro(urdf_path=urdf_path, part_dir=part_path, hand_scale=hand_scale)
        self.hand_type = "allegro"
        target_idx = self.filter(self.hand_type)
        self.metadata = [self.metadata[i] for i in target_idx]

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, idx: int):
        _, joint_positions, object_name, _ = self.metadata[idx]
        object_pc = self.object_pcs[object_name]
        
        q_rot6d = q_euler_to_q_rot6d(joint_positions)
        global_transl, global_rot6d, qpos = q_rot6d[..., :3], q_rot6d[..., 3:9], q_rot6d[..., 9:]
        global_rot_mat = rot6d_to_matrix(global_rot6d)

        pose = joint_positions.clone()
        pose[:6] = torch.zeros_like(pose[:6])
        hand_mesh_list = self.allegro.get_meshes_from_joint(pose)
        hand_trimesh = self.allegro.merge_meshes(hand_mesh_list, substract_offset=False, use_R=False)
        
        H1 = np.eye(4)
        H1[:3, :3] = global_rot_mat.numpy()
        H1[:3, 3] = global_transl.numpy()

        object_trimesh = trimesh.load(os.path.join(self.object_path, object_name.split("+")[0], object_name.split("+")[1], object_name.split("+")[1] + ".stl"))
        
        hand_trimesh.apply_transform(H1) 

        hand_trimesh.export("test-hand.ply")
        object_trimesh.export("test-object.ply")


class CMapDatasetBarrett(CMapDataset):
    def __init__(
        self, 
        cmap_path: str,
        object_path: str,
        pc_path: str,
        urdf_path: str,
        part_path: str,
        split_json_path: str,
        hand_scale: float = 1.0,
    ) -> None:
        super().__init__(
            cmap_path=cmap_path,
            object_path=object_path,
            pc_path=pc_path,
            split_json_path=split_json_path
        )
        self.barrett = Barrett(urdf_path=urdf_path, part_dir=part_path, hand_scale=hand_scale)
        self.hand_type = "barrett"
        target_idx = self.filter(self.hand_type)
        self.metadata = [self.metadata[i] for i in target_idx]

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, idx: int):
        _, joint_positions, object_name, _ = self.metadata[idx]
        object_pc = self.object_pcs[object_name]
        
        q_rot6d = q_euler_to_q_rot6d(joint_positions)
        global_transl, global_rot6d, qpos = q_rot6d[..., :3], q_rot6d[..., 3:9], q_rot6d[..., 9:]
        global_rot_mat = rot6d_to_matrix(global_rot6d)

        pose = joint_positions.clone()
        pose[:6] = torch.zeros_like(pose[:6])
        hand_mesh_list = self.barrett.get_meshes_from_joint(pose)
        hand_trimesh = self.barrett.merge_meshes(hand_mesh_list, substract_offset=False, use_R=False)
        
        H1 = np.eye(4)
        H1[:3, :3] = global_rot_mat.numpy()
        H1[:3, 3] = global_transl.numpy()

        object_trimesh = trimesh.load(os.path.join(self.object_path, object_name.split("+")[0], object_name.split("+")[1], object_name.split("+")[1] + ".stl"))
        
        hand_trimesh.apply_transform(H1) 

        hand_trimesh.export("test-hand.ply")
        object_trimesh.export("test-object.ply")
