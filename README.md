# HandModels

## Usage

Set the root to be
```bash
export PROJ_ROOT=$(pwd)
```

Download the [DRO-data](https://github.com/zhenyuwei2003/DRO-Grasp/releases/tag/v1.0) to `$PROJ_ROOT/data` 

Enter the `handmodels` directory
```bash
cd handmodels
```

For ShadowHand:
```bash
python example.py --hand_type shadowhand \
 --cmap_path $PROJ_ROOT/data/CMapDataset_filtered/cmap_dataset_heatmap.pt \
 --object_path $PROJ_ROOT/data/data_urdf/object \
 --pc_path $PROJ_ROOT/data/CMapDataset_filtered/object_point_clouds.pt \
 --split_json_path $PROJ_ROOT/data/CMapDataset_filtered/split_train_validate_objects.json \
 --urdf_path $PROJ_ROOT/assets_clean/shadow/urdf/sr_grasp_description/urdf/shadowhand.urdf \
 --part_path $PROJ_ROOT/assets_clean/shadow/urdf/sr_grasp_description/meshes \
 --hand_scale 1.0 \
 --sample_idx 0
```

For Allegro:
```bash
python example.py --hand_type allegro \
 --cmap_path $PROJ_ROOT/data/CMapDataset_filtered/cmap_dataset_heatmap.pt \
 --object_path $PROJ_ROOT/data/data_urdf/object \
 --pc_path $PROJ_ROOT/data/CMapDataset_filtered/object_point_clouds.pt \
 --split_json_path $PROJ_ROOT/data/CMapDataset_filtered/split_train_validate_objects.json \
 --urdf_path $PROJ_ROOT/assets_clean/allegro/allegro_hand_left_extended.urdf \
 --part_path $PROJ_ROOT/assets_clean/allegro/meshes/visual \
 --hand_scale 1.0 \
 --sample_idx 0
```

For Barrett:
```bash
python example.py --hand_type barrett \
 --cmap_path $PROJ_ROOT/data/CMapDataset_filtered/cmap_dataset_heatmap.pt \
 --object_path $PROJ_ROOT/data/data_urdf/object \
 --pc_path $PROJ_ROOT/data/CMapDataset_filtered/object_point_clouds.pt \
 --split_json_path $PROJ_ROOT/data/CMapDataset_filtered/split_train_validate_objects.json \
 --urdf_path $PROJ_ROOT/assets_clean/barrett/model_extended.urdf \
 --part_path $PROJ_ROOT/assets_clean/barrett/meshes \
 --hand_scale 1.0 \
 --sample_idx 0
```
