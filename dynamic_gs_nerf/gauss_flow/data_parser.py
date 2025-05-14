from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Literal, Tuple, Type

import cv2
import numpy as np
import torch

from nerfstudio.cameras import camera_utils
from nerfstudio.data.dataparsers.dycheck_dataparser import DycheckDataParserConfig, rescale, _load_scene_info, _rescale_depth
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig, DataparserOutputs
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.utils.colors import get_color
from nerfstudio.utils.io import load_from_json
from nerfstudio.utils.rich_utils import CONSOLE
 
translation_1 = np.array([
    [0, -1, 0, 0],
    [0, 0, 1, 0],
    [-1, 0, 0, 0],
    [0, 0, 0, 1]
], dtype=np.float32)
translation_inv = np.linalg.inv(translation_1)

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


@dataclass
class DynamicGSParserConfig(DataParserConfig):
    _target: Type = field(default_factory=lambda: DynamicGSParser)

    downscale_factor: int = 1
    """The downscale factor for the images."""
    load_points_from_depth: bool = False
    """Whether to load initial 3d points from depth."""
    orientation_method: Literal["pca", "up", "vertical", "none"] = "up"
    """The method to use for orientation."""
    center_method: Literal["poses", "focus", "none"] = "poses"
    """The method to use to center the poses."""
    downscale_rounding_mode: Literal["floor", "round", "ceil"] = "floor"
    """How to round downscale image height and Image width."""
    depth_unit_scale_factor: float = 1.0
    """"""

    normalize_cameras: bool = False

@dataclass
class DynamicGSParser(DataParser):
    config: DynamicGSParserConfig
    includes_time: bool = True

    def __init__(self, config: DynamicGSParserConfig):
        super().__init__(config=config)
        self.data: Path = config.data
        self._metadata_by_ids, self._train_ids, self._val_ids = _load_metadata_info(self.data)
        
        ids = self._metadata_by_ids.keys()
        self._time_max = max([self._metadata_by_ids[frame].time_id for frame in ids])

        cam2worlds = self.extract_cam2worlds(ids)
        cam2worlds, self.transform_matrix = camera_utils.auto_orient_and_center_poses(
            cam2worlds,
            method=self.config.orientation_method,
            center_method=self.config.center_method,
        ) 
        self.scale_factor = 100
        if self.config.normalize_cameras:
            camera_locations = cam2worlds[:, :3, 3]
            self.scale_factor = self.scale_factor / camera_locations.abs().max().item()
        
        self.config.depth_unit_scale_factor = self.scale_factor / 1000

    def _generate_dataparser_outputs(self, split="train"):
        split_ids = self._train_ids if split == "train" else self._val_ids
        time_ids = np.array([self._metadata_by_ids[frame].time_id for frame in split_ids])
        image_filenames, depth_filenames, cams = self.process_frames(split_ids, time_ids, split == "train")
     
        poses = torch.tensor(cams["camera_to_worlds"]).float()
        poses, _ = camera_utils.auto_orient_and_center_poses(
            poses,
            method=self.config.orientation_method,
            center_method=self.config.center_method,
        ) 

        cams["camera_to_worlds"] = np.array(poses)
        points3D = self._extract_init_points(depth_filenames, cams)
        points_rgb = (torch.rand((points3D.shape[0], 3)) * 255).to(torch.uint8)

        poses[:, :3, 3] *= self.scale_factor
        
        aabb_scale = torch.max(torch.abs(points3D - points3D.mean(dim=0)), dim=0).values
        print(f"AABB {aabb_scale}")
        scene_box = SceneBox(
            aabb=torch.tensor(
                [[-aabb_scale[0], -aabb_scale[1], -aabb_scale[2]], [aabb_scale[0], aabb_scale[1], aabb_scale[2]]], dtype=torch.float32
            )
        )
        
        cameras = Cameras(
            fx=torch.tensor(cams["fx"], dtype=torch.float32),
            fy=torch.tensor(cams["fy"], dtype=torch.float32),
            cx=torch.tensor(cams["cx"], dtype=torch.float32),
            cy=torch.tensor(cams["cy"], dtype=torch.float32),
            height=torch.tensor(cams["height"], dtype=torch.int32) ,
            width=torch.tensor(cams["width"], dtype=torch.int32),
            times=torch.tensor(cams["times"], dtype=torch.float32),
            camera_to_worlds=poses[:, :3, :4],
            camera_type=CameraType.PERSPECTIVE,
        )

        dataparser_outputs = DataparserOutputs(
            image_filenames=image_filenames,
            cameras=cameras,
            dataparser_transform=self.transform_matrix,
            scene_box=scene_box,
            metadata={
                "depth_filenames": depth_filenames if len(depth_filenames) > 0 else None,
                "points3D_xyz": points3D,
                "points3D_rgb": points_rgb,
                "depth_unit_scale_factor": self.config.depth_unit_scale_factor
            },
        )
        CONSOLE.print("Parsing finished")
        return dataparser_outputs
    
    def _extract_init_points(self, depth_filenames: list[Path], cams: dict[str, list]) -> torch.Tensor:
        if not self.config.load_points_from_depth:
            points3D = np.load(self.data / "points.npy") 
            points3D = torch.from_numpy(points3D).to(torch.float32)
            points3D = (
                torch.cat(
                    (
                        points3D,
                        torch.ones_like(points3D[..., :1]),
                    ),
                    -1,
                )
                @ self.transform_matrix.T
            )
            points3D *= self.scale_factor
            return points3D
        
        CONSOLE.print("Loading points from depth")
        frame_id = 0
        depth_file = depth_filenames[frame_id]
        depth_2d = np.load(depth_file) 
        depth_2d *= -1 * self.config.depth_unit_scale_factor

        height, width, _  = depth_2d.shape
        cam2world = cams["camera_to_worlds"][frame_id]
        fx, fy, cx, cy = cams["fx"][frame_id], cams["fy"][frame_id], cams["cx"][frame_id], cams["cy"][frame_id]

        x_indices, y_indices = np.meshgrid(np.arange(width), np.arange(height))
        index_grid = np.array(np.dstack((x_indices, y_indices)), dtype=np.float64)
        index_grid -= [cx, cy]
        index_grid = np.concatenate((index_grid, np.ones((height, width, 1))), axis=2)
        
        points3D = (index_grid * depth_2d / [fx, fy, 1]).reshape((-1, 3))
        points_homogeneous = np.hstack((points3D, np.ones((points3D.shape[0], 1))))
        points3D = torch.from_numpy(points_homogeneous @ cam2world.T).to(torch.float32)[::2, :3]
        return points3D
        
    
    def extract_cam2worlds(self, frame_names: List[str]) -> torch.Tensor:
        cam2worlds = []
        for frame in frame_names:
            cam_json = load_from_json(self.data / f"camera/{frame}.json")
            rotation = np.array(cam_json["orientation"])
            translation = np.array(cam_json["position"]).reshape(3, 1)
            # w2c = np.concatenate([rotation, -rotation @ translation], 1)
            # w2c = np.concatenate([w2c, np.array([[0, 0, 0, 1]])], 0)
            # c2w = np.linalg.inv(w2c)
            w2c = np.concatenate([rotation, translation], 1)
            w2c = np.concatenate([w2c, np.array([[0, 0, 0, 1]])], 0)
            c2w = np.linalg.inv(w2c)


            c2w[0:3, 1:3] *= -1
            cam2worlds.append(c2w)

        cam2worlds = np.stack(cam2worlds, axis=0)
        return torch.tensor(cam2worlds).float()

    def process_frames(self, frame_names: List[str], time_ids: np.ndarray, is_train_set: bool) -> Tuple[List, List, List]:
        """Read cameras and filenames from the name list.

        Args:
            frame_names: list of file names.
            time_ids: time id of each frame.

        Returns:
            A list of camera, each entry is a dict of the camera.
        """
        image_filenames, depth_filenames = [], []
        cams: dict[str, list] = defaultdict(list)
        d = self.config.downscale_factor

        target_depth_dir = self.data / f"processed_depth/{d}x"
        for idx, frame in enumerate(frame_names):
            image_filenames.append(self.data / f"rgb/{d}x/{frame}.png")
            if self.config.load_points_from_depth:
                depth_filenames.append(target_depth_dir / f"{frame}.npy")

            cam_json = load_from_json(self.data / f"camera/{frame}.json")
            rotation = np.array(cam_json["orientation"])
            translation = np.array(cam_json["position"]).reshape(3, 1)
            # w2c = np.concatenate([rotation, -rotation @ translation], 1)
            # w2c = np.concatenate([w2c, torch.tensor([[0, 0, 0, 1]])], 0)
            # c2w = np.linalg.inv(w2c)

            w2c = np.concatenate([rotation, translation], 1)
            w2c = np.concatenate([w2c, np.array([[0, 0, 0, 1]])], 0)
            c2w = np.linalg.inv(w2c)
            c2w[0:3, 1:3] *= -1

            cams["camera_to_worlds"].append(c2w)
            cams["fx"].append(cam_json["focal_length"] / d)
            cams["fy"].append(cam_json["focal_length"] * cam_json["pixel_aspect_ratio"] / d)
            cams["cx"].append(cam_json["principal_point"][0] / d)
            cams["cy"].append(cam_json["principal_point"][1] / d)
            cams["height"].append(cam_json["image_size"][1] // d)
            cams["width"].append(cam_json["image_size"][0] // d)
            cams["times"].append(torch.as_tensor(time_ids[idx] / self._time_max).float())

        if not image_filenames[0].exists():
            CONSOLE.print(f"downscale factor {d}x not exist, converting")
            ori_h, ori_w = cv2.imread(str(self.data / f"rgb/1x/{frame_names[0]}.png")).shape[:2]
            (self.data / f"rgb/{d}x").mkdir(exist_ok=True)
            h, w = ori_h // d, ori_w // d
            for frame in frame_names:
                cv2.imwrite(
                    str(self.data / f"rgb/{d}x/{frame}.png"),
                    cv2.resize(cv2.imread(str(self.data / f"rgb/1x/{frame}.png")), (w, h)),
                )
            CONSOLE.print("finished")

        if self.config.load_points_from_depth:
            CONSOLE.print(f"Depth downscale factor {d}x not exist, converting")
            target_depth_dir.mkdir(exist_ok=True, parents=True)
            height, width = cams["height"][0], cams["width"][0]
            zero_depth = np.zeros((height, width, 1))

            for idx, frame in enumerate(frame_names):
                target_depth_file = target_depth_dir / f"{frame}.npy"
                org_depth_file = self.data / f"depth/1x/{frame}.npy"
                
                if target_depth_file.exists():
                    continue

                if not org_depth_file.exists():
                    np.save(target_depth_file, zero_depth)
                    continue

                depth = np.load(org_depth_file)
                mask = rescale((depth != 0).astype(np.uint8) * 255, 1 / d, cv2.INTER_AREA)
                depth = rescale(depth, 1 / d, cv2.INTER_AREA)
                depth[mask != 255] = 0
                cam = {key: list_value[idx] for key, list_value in cams.items()}
                cam["camera_to_worlds"] = cam["camera_to_worlds"][[0, 1, 2], :]
                depth = _rescale_depth(depth, cam)
                np.save(target_depth_file, depth)

            CONSOLE.print("finished")

        return image_filenames, depth_filenames, cams
