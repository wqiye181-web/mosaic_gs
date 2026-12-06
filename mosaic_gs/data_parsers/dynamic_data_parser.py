from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Tuple, Type

import cv2
import numpy as np
import torch

from nerfstudio.cameras import camera_utils
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig, DataparserOutputs
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.utils.io import load_from_json
from nerfstudio.utils.rich_utils import CONSOLE

from mosaic_gs.initialization.raft_initialization import RaftInitializationConfig
from mosaic_gs.initialization.file_initialization import BaseInitializationConfig, BaseInitialization
from mosaic_gs.utils.mosca_camera import MonocularCameras
from mosaic_gs.utils.camera_torch import project_to_world

import pdb

@dataclass
class MetadataInfo:
    time_id: int
    camera_id: int    

def _load_metadata_info(data_dir: Path) -> Tuple[dict[str, MetadataInfo], list[str], list[str]]:
    """Load metadata info from json file.
    Args:
        data_dir: data path

    Returns:
        A tuple of scene info: frame_names_map, time_ids, camera_ids, train_ids, val_ids
    """
    dataset_dict = load_from_json(data_dir / "dataset.json")
    metadata_dict = load_from_json(data_dir / "metadata.json")
    ids = np.array(dataset_dict["ids"])
    train_ids = np.array(dataset_dict["train_ids"])
    val_ids = np.array(dataset_dict["val_ids"])

    metadata = {name: MetadataInfo(metadata_dict[name]["time_id"], metadata_dict[name]["camera_id"]) for name in ids}

    return metadata, train_ids, val_ids

def _load_scene_info(data_dir: Path) -> Tuple[float, float, float]:
    """Function from DyCheck's repo. Load scene info from json.

    Args:
        data_dir: data path

    Returns:
        A tuple of scene info: center, scale, near, far
    """
    scene_dict = load_from_json(data_dir / "scene.json")
    scale = scene_dict["scale"]
    near = scene_dict["near"]
    far = scene_dict["far"]
    return scale, near, far

def normalize_to_unit_box(points: torch.Tensor, scene_scale: float):
    """
    Normalize 3D points into the cube [-1,1]^3.

    Args:
        points: (N,3) torch tensor of 3D points
    Returns:
        normalized_points: (N,3) tensor in [-1,1]^3
        scale: scalar scale factor
        center: (3,) tensor center of the original scene
    """
    min_pt = points.min(dim=0).values
    max_pt = points.max(dim=0).values

    # center of bounding box
    center = (min_pt + max_pt) / 2.0
    # extent of bounding box
    extent = max_pt - min_pt
    max_extent = extent.max()

    # scale so that half of max_extent maps to 1
    scale = scene_scale / max_extent

    normalized_points = (points - center) * scale
    return normalized_points, scale.item(), center

def get_scale_and_offset(scene_box: SceneBox, target_scale: float):
    """
    Get scale and offset to normalize scene box into the cube [-1,1]^3.

    Args:
        scene_box: SceneBox object
        target_scale: target scale for the scene
    Returns:
        scale: scalar scale factor
        offset: (3,) tensor offset from normalize_to_unit_box
    """
    min_pt = scene_box.aabb[0]
    max_pt = scene_box.aabb[1]

    # center of bounding box
    center = (min_pt + max_pt) / 2.0
    # extent of bounding box
    extent = max_pt - min_pt
    max_extent = extent.max()

    # scale so that half of max_extent maps to 1
    scale = target_scale / max_extent

    return scale.item(), center

def normalize_cameras(c2w_matrices: torch.Tensor, scale: float, offset: torch.Tensor):
    """
    Normalize camera-to-world transforms to match scene scaling.
    
    Args:
        c2w_matrices: (N,4,4) torch tensor of c2w matrices
        scale: scalar scale factor
        offset: (3,) tensor offset from normalize_to_unit_box
    Returns:
        c2w_normalized: (N,4,4) normalized c2w matrices
    """
    c2w_normalized = c2w_matrices.clone()
    c2w_normalized[:, :3, 3] = (c2w_matrices[:, :3, 3] - offset) * scale
    return c2w_normalized


@dataclass
class DynamicGSParserConfig(DataParserConfig):
    _target: Type = field(default_factory=lambda: DynamicGSParser)

    initializationcfg: BaseInitializationConfig = field(default_factory=RaftInitializationConfig)
    """The points initialization config for the parser."""

    downscale_factor: int = 1
    """The downscale factor for the images."""
    orientation_method: Literal["pca", "up", "vertical", "none"] = "up"
    """The method to use for orientation."""
    center_method: Literal["poses", "focus", "none"] = "poses"
    """The method to use to center the poses."""
    downscale_rounding_mode: Literal["floor", "round", "ceil"] = "floor"
    """How to round downscale image height and Image width."""
    depth_unit_scale_factor: float = 1.0

    should_rotate_orientation: bool = True
    scale_factor: float = 10.0
    scene_scale: float = 2.0

    should_normalize_to_box: bool = True
    use_mosca_cameras: bool = True
    with_covisibility_masks: bool = True

@dataclass
class DynamicGSParser(DataParser):
    config: DynamicGSParserConfig
    includes_time: bool = True

    def __init__(self, config: DynamicGSParserConfig):
        super().__init__(config=config)

        self._initialization_method: BaseInitialization = config.initializationcfg.setup()
        self.data: Path = config.data
        self._metadata_by_ids, self._train_ids, self._val_ids = _load_metadata_info(self.data)
        
        ids = self._metadata_by_ids.keys()
        self._time_max = max([self._metadata_by_ids[frame].time_id for frame in ids]) 

        self.scene_scale = 1
        self.scene_offset = torch.tensor([0, 0, 0], dtype=torch.float32)
        self._camera_mosca_path = self.data / "camera_mosca"
        self._refined_camera_flag = self._camera_mosca_path.exists() and self.config.use_mosca_cameras

        if self._refined_camera_flag:
            bundle_data = torch.load(self._camera_mosca_path / "bundle.pth")
            self._depth_scale = bundle_data.get("depth_scale", 1.0)
        else:
            self._depth_scale = 1

    def _generate_dataparser_outputs(self, split="train"):
        split_ids = self._train_ids if split == "train" else self._val_ids
        time_ids = np.array([self._metadata_by_ids[frame].time_id for frame in split_ids])
        if split == "train":
            idx = np.argsort(time_ids)
            time_ids = time_ids[idx]
            split_ids = split_ids[idx]

        image_filenames, depth_filenames, covisible_masks, cams = self.process_frames(split_ids, time_ids, split)
     
        depth_unit_scale_factor = self.config.depth_unit_scale_factor * self._depth_scale
        metadata = {
            "depth_filenames": depth_filenames if len(depth_filenames) > 0 else None,
            "depth_unit_scale_factor": depth_unit_scale_factor, 
            "covisible_masks": covisible_masks if len(covisible_masks) > 0 and self.config.with_covisibility_masks else None,
            "max_time_t": self._time_max
        }      

        cameras = Cameras(
            fx=torch.tensor(cams["fx"], dtype=torch.float32),
            fy=torch.tensor(cams["fy"], dtype=torch.float32),
            cx=torch.tensor(cams["cx"], dtype=torch.float32),
            cy=torch.tensor(cams["cy"], dtype=torch.float32),
            height=torch.tensor(cams["height"], dtype=torch.int32) ,
            width=torch.tensor(cams["width"], dtype=torch.int32),
            times=torch.tensor(cams["times"], dtype=torch.float32),
            camera_to_worlds=torch.tensor(cams["camera_to_worlds"]).float()[:, :3, :4],
            camera_type=CameraType.PERSPECTIVE,
            metadata={
                "camera_ids": torch.tensor(cams["camera_ids"], dtype=torch.int32).unsqueeze(-1),
                "indices": torch.tensor(cams["indices"], dtype=torch.int32).unsqueeze(-1),
            }
        )

        scene_box = None
        should_normalize = self.config.should_normalize_to_box
        if split == "train":            
            cameras.camera_to_worlds[:, 0:3, 1:3] *= -1
            if should_normalize:
                scene_box = self._get_scene_box_from_depths(cameras, depth_filenames, depth_unit_scale_factor)
                self.scene_scale, self.scene_offset = get_scale_and_offset(scene_box, self.config.scene_scale)
                cameras.camera_to_worlds = normalize_cameras(cameras.camera_to_worlds, self.scene_scale, self.scene_offset.cpu())
            metadata["depth_unit_scale_factor"] *= self.scene_scale

            static_dict, dynamic_dict, segmentation_filenames = self._initialization_method.get_init_points(
                image_filenames, 
                depth_filenames, 
                cameras, 
                self.data, 
                metadata["depth_unit_scale_factor"]
            )
            if len(segmentation_filenames) > 0:
                metadata["segmentation_filenames"] = segmentation_filenames

            points3D = static_dict["points"] 
            if points3D.shape[0] == 0:
                points3D = dynamic_dict["points"]
            aa, bb = list(points3D.min(dim=0).values), list(points3D.max(dim=0).values)
            scene_box = SceneBox(
                aabb=torch.tensor([aa, bb], dtype=torch.float32)
            ) 
            metadata["static_dict"] = static_dict
            metadata["dynamic_dict"] = dynamic_dict
            print(f"Scene aa {aa}, bb {bb}")           
        else:
            cameras.camera_to_worlds[:, 0:3, 1:3] *= -1
            cameras.camera_to_worlds = normalize_cameras(cameras.camera_to_worlds, self.scene_scale, self.scene_offset.cpu())

        dataparser_outputs = DataparserOutputs(
            image_filenames=image_filenames,
            cameras=cameras,
            scene_box=scene_box,
            metadata=metadata,
        )
        CONSOLE.print("Parsing finished")
        return dataparser_outputs

    def _backproject_all_points(self, cameras: Cameras, depth_filenames: list[str], depth_unit_scale: float) -> torch.Tensor:
        all_points_3d = []
        stride = 5
        uv_step = 3
        for frame_idx in range(0, len(depth_filenames), stride):
            depth_map = torch.tensor(np.load(depth_filenames[frame_idx]))
            H, W = depth_map.shape[:2]
            sample_uv = torch.stack(torch.meshgrid(
                torch.arange(0, H, uv_step), 
                torch.arange(0, W, uv_step), 
                indexing='ij'
            ), dim=-1)
            points_3d = project_to_world(cameras[frame_idx], depth_map * depth_unit_scale, sample_uv)
            all_points_3d.append(points_3d)
        return torch.cat(all_points_3d, dim=0)
    
    def _get_scene_box_from_depths(self, cameras: Cameras, depth_filenames: list[str], depth_unit_scale: float) -> SceneBox:
        all_points_3d = self._backproject_all_points(cameras, depth_filenames, depth_unit_scale)
        aa, bb = list(all_points_3d.min(dim=0).values), list(all_points_3d.max(dim=0).values)
        scene_box = SceneBox(
            aabb=torch.tensor([aa, bb], dtype=torch.float32)
        ) 
        return scene_box

    def process_frames(self, frame_names: List[str], time_ids: np.ndarray, split: str) -> Tuple[List, List, List]:
        """Read cameras and filenames from the name list.

        Args:
            frame_names: list of file names.
            time_ids: time id of each frame.

        Returns:
            A list of camera, each entry is a dict of the camera.
        """
        image_filenames, depth_filenames, covisible_masks = [], [], []
        cams: dict[str, list] = defaultdict(list)
        d = self.config.downscale_factor
        if d != 2:
            print(f"Warning: all results were evaluated with downscale factor of 2, but got {d}.")

        org_img_dir = self.data / "rgb/1x"
        org_depth_dir = self.data / "depth" / "1x"
        org_depth_dir = org_depth_dir if org_depth_dir.exists() else self.data / "depth" / "2x"
        # Novel-view evaluation uses images and official covisibility masks;
        # loading test depth here would only create multi-GB zero placeholders.
        should_load_depth = org_depth_dir.parent.exists() and split == "train"

        covisible_masks_dir = self.data / "covisible" / f"{d}x" / "val"
        should_load_covisible = covisible_masks_dir.exists() and split != "train"

        img_ext = "jpg" if (org_img_dir / f"{frame_names[0]}.jpg").exists() else "png"

        traget_img_dir = self.data / f"processed_rgb/{split}/{d}x"
        target_depth_dir = self.data / f"processed_depth/{d}x"

        if self._refined_camera_flag:
            train_cams_path = self._camera_mosca_path / "bundle_cams.pth"
            if split == "train":
                mosca_cams: MonocularCameras = MonocularCameras.load_from_ckpt(
                    torch.load(train_cams_path)
                )
                c2w_list = mosca_cams.T_wc_list().detach().cpu().numpy()
            else:
                camera_ids = set([self._metadata_by_ids[frame].camera_id for frame in frame_names])
                w2c_list = []
                for camera_id in camera_ids:
                    camera_pose_path = self._camera_mosca_path / f"tto_test_pose_{camera_id - 1}.npz"
                    assert camera_pose_path.exists(), f"{camera_pose_path} not exist"
                    camera_poses = np.load(camera_pose_path)["poses"]
                    w2c_list.append(camera_poses)
                w2c_list = np.concatenate(w2c_list, axis=0)
                c2w_list = np.array([np.linalg.inv(w2c) for w2c in w2c_list])

        for idx, frame in enumerate(frame_names):
            image_filenames.append(traget_img_dir / f"{frame}.jpg")
            if should_load_depth:
                depth_filenames.append(target_depth_dir / f"{frame}.npy")
            if should_load_covisible:
                covisible_masks.append(covisible_masks_dir / f"{frame}.png")

            cam_json = load_from_json(self.data / f"camera/{frame}.json")
            if self._refined_camera_flag:
                c2w = c2w_list[idx]
            else:
                rotation = np.array(cam_json["orientation"])
                translation = np.array(cam_json["position"]).reshape(3, 1)
                if self.config.should_rotate_orientation:
                    rotation = rotation.T
                c2w = np.concatenate([rotation, translation], 1)
                c2w = np.concatenate([c2w, np.array([[0, 0, 0, 1]])], 0)

            cams["camera_to_worlds"].append(c2w)
            cams["fx"].append(cam_json["focal_length"] / d)
            cams["fy"].append(cam_json["focal_length"] * cam_json["pixel_aspect_ratio"] / d)
            cams["cx"].append(cam_json["principal_point"][0] / d)
            cams["cy"].append(cam_json["principal_point"][1] / d)
            cams["height"].append(cam_json["image_size"][1] // d)
            cams["width"].append(cam_json["image_size"][0] // d)

            time_idx = time_ids[idx]
            cams["times"].append(time_idx / self._time_max)
            cams["camera_ids"].append(self._metadata_by_ids[frame].camera_id)
            cams["indices"].append(time_idx)

        if not image_filenames[0].exists():
            CONSOLE.print(f"downscale factor {d}x not exist, converting")
            ori_h, ori_w = cv2.imread(org_img_dir / f"{frame_names[0]}.{img_ext}").shape[:2]
            traget_img_dir.mkdir(exist_ok=True, parents=True)
            h, w = ori_h // d, ori_w // d
            for frame in frame_names:
                cv2.imwrite(
                    traget_img_dir / f"{frame}.jpg",
                    cv2.resize(cv2.imread(org_img_dir / f"{frame}.{img_ext}"), (w, h)),
                )

        if should_load_depth:
            CONSOLE.print(f"Depth downscale factor {d}x not exist, converting")
            target_depth_dir.mkdir(exist_ok=True, parents=True)
            height, width = cams["height"][0], cams["width"][0]
            zero_depth = np.zeros((height, width))

            for idx, frame in enumerate(frame_names):
                target_depth_file = target_depth_dir / f"{frame}.npy"
                org_depth_file = org_depth_dir / f"{frame}.npy"
                
                if target_depth_file.exists():
                    continue

                if not org_depth_file.exists():
                    np.save(target_depth_file, zero_depth)
                    continue

                depth = np.load(org_depth_file).astype(np.float32)

                downscaled_depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
                np.save(target_depth_file, downscaled_depth)

        return image_filenames, depth_filenames, covisible_masks, cams
