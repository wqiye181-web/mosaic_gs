from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Tuple, Type

import cv2
import numpy as np
import torch

from nerfstudio.cameras import camera_utils
from nerfstudio.data.dataparsers.dycheck_dataparser import rescale, _rescale_depth
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig, DataparserOutputs
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.utils.io import load_from_json
from nerfstudio.utils.rich_utils import CONSOLE

from gauss_flow.utils import map_depth_to_world, get_new_points, map_points_to_uv, PointInfo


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


def _get_cams_matrices(cams: dict[str, list], frame_num: int):
    fx, fy, cx, cy = cams["fx"][frame_num], cams["fy"][frame_num], cams["cx"][frame_num], cams["cy"][frame_num]
    return cams["camera_to_worlds"][frame_num], np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    
@dataclass
class DynamicGSParserConfig(DataParserConfig):
    _target: Type = field(default_factory=lambda: DynamicGSParser)

    downscale_factor: int = 1
    """The downscale factor for the images."""
    load_points_from_depth: bool = True
    """Whether to load initial 3d points from depth."""
    orientation_method: Literal["pca", "up", "vertical", "none"] = "up"
    """The method to use for orientation."""
    center_method: Literal["poses", "focus", "none"] = "poses"
    """The method to use to center the poses."""
    downscale_rounding_mode: Literal["floor", "round", "ceil"] = "floor"
    """How to round downscale image height and Image width."""
    depth_unit_scale_factor: float = 1.0
    """"""

    should_rotate_orientation: bool = True
    scale_factor: float = 10.0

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
        self.scale_factor = self.config.scale_factor   
        self.config.depth_unit_scale_factor *= self.scale_factor

    def _generate_dataparser_outputs(self, split="train"):
        split_ids = self._train_ids if split == "train" else self._val_ids
        time_ids = np.array([self._metadata_by_ids[frame].time_id for frame in split_ids])
        image_filenames, depth_filenames, cams = self.process_frames(split_ids, time_ids)
     
        metadata = {
            "depth_filenames": depth_filenames if len(depth_filenames) > 0 else None,
            "depth_unit_scale_factor": self.config.depth_unit_scale_factor
        }
        scene_box = None
        if split == "train":
            points3D, points_rgb, points_flag = self._extract_init_points(image_filenames, depth_filenames, cams)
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
            metadata["points3D_xyz"] = points3D
            metadata["points3D_rgb"] = points_rgb
            metadata["points3D_flag"] = points_flag
            aa, bb = list(points3D.min(dim=0).values), list(points3D.max(dim=0).values)
            scene_box = SceneBox(
                aabb=torch.tensor([aa, bb], dtype=torch.float32)
            )
        
        poses = torch.tensor(cams["camera_to_worlds"]).float()
        poses[:, 0:3, 1:3] *= -1
        poses = self.transform_matrix @ poses
        poses[:, :3, 3] *= self.scale_factor
        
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
            metadata={
                "camera_ids": torch.tensor(cams["camera_ids"], dtype=torch.int32).unsqueeze(-1),
            }
        )

        dataparser_outputs = DataparserOutputs(
            image_filenames=image_filenames,
            cameras=cameras,
            dataparser_transform=self.transform_matrix,
            scene_box=scene_box,
            metadata=metadata,
        )
        CONSOLE.print("Parsing finished")
        return dataparser_outputs
        
    def _extract_init_points(self, img_filenames: list[Path], depth_filenames: list[Path], cams: dict[str, list]) -> torch.Tensor:
        if not self.config.load_points_from_depth:
            points3D = np.load(self.data / "points.npy") 
            points3D = torch.from_numpy(points3D).to(torch.float32)
            points_rgb = (torch.rand((points3D.shape[0], 3)) * 255).to(torch.uint8)
            return points3D, points_rgb
        
        test_dir = Path("/cluster/home/smorkva/workspace/test")
        test_dir.mkdir(exist_ok=True)
        CONSOLE.print("Loading points from depth")

        step = 2
        points_info: list[PointInfo] = []
        for frame_num in range(step, len(img_filenames), step):
            prev_rgb_img = cv2.imread(img_filenames[frame_num - step], cv2.IMREAD_COLOR)
            prev_rgb_img = cv2.cvtColor(prev_rgb_img, cv2.COLOR_BGR2RGB)

            if len(points_info) == 0:
                prev_depth_img = np.load(depth_filenames[frame_num - step])
                prev_depth_img *= self.config.depth_unit_scale_factor / self.scale_factor
                prev_cam2world, prev_K = _get_cams_matrices(cams, frame_num - step)
                points_info = list(map_depth_to_world(prev_depth_img, prev_rgb_img, prev_cam2world, prev_K).values())

            rgb_img = cv2.imread(img_filenames[frame_num], cv2.IMREAD_COLOR)
            rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)

            img_size = (rgb_img.shape[0], rgb_img.shape[1])
            cam2world, K = _get_cams_matrices(cams, frame_num)
            mapped_points, points_info = map_points_to_uv(points_info, cam2world, K, img_size)

            depth_img = np.load(depth_filenames[frame_num])
            depth_img *= self.config.depth_unit_scale_factor / self.scale_factor
            current_points = map_depth_to_world(depth_img, rgb_img, cam2world, K)

            mapped_rgb = np.zeros_like(rgb_img, dtype=np.float32)
            for (y, x), point in mapped_points.items():
                mapped_rgb[y, x] = point.rgb

            flow = cv2.calcOpticalFlowFarneback(
                prev=cv2.cvtColor(mapped_rgb, cv2.COLOR_RGB2GRAY), 
                next=cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY),
                flow=None, pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            new_points = get_new_points(mapped_points, current_points, flow)
            points_info.extend(new_points)
            print(f"Finished extracting {frame_num}/{len(img_filenames)}")

        points_xyz = torch.from_numpy(np.array([point.xyz for point in points_info])).to(torch.float32)
        points_rgb = torch.from_numpy(np.array([point.rgb for point in points_info])).to(torch.uint8)
        points_flag = torch.from_numpy(np.array([int(point.is_dynamic) for point in points_info])).to(torch.float32)
        return points_xyz, points_rgb, points_flag
    
    def extract_cam2worlds(self, frame_names: List[str]) -> torch.Tensor:
        cam2worlds = []
        for frame in frame_names:
            cam_json = load_from_json(self.data / f"camera/{frame}.json")
            rotation = np.array(cam_json["orientation"])
            translation = np.array(cam_json["position"]).reshape(3, 1)
            if self.config.should_rotate_orientation:
                rotation = rotation.T
            c2w = np.concatenate([rotation, translation], 1)
            c2w = np.concatenate([c2w, np.array([[0, 0, 0, 1]])], 0)
            c2w[0:3, 1:3] *= -1
            cam2worlds.append(c2w)

        cam2worlds = np.stack(cam2worlds, axis=0)
        return torch.tensor(cam2worlds).float()

    def process_frames(self, frame_names: List[str], time_ids: np.ndarray) -> Tuple[List, List, List]:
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
            cams["times"].append(time_ids[idx] / self._time_max)
            cams["camera_ids"].append(self._metadata_by_ids[frame].camera_id)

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

        if self.config.load_points_from_depth:
            CONSOLE.print(f"Depth downscale factor {d}x not exist, converting")
            target_depth_dir.mkdir(exist_ok=True, parents=True)
            height, width = cams["height"][0], cams["width"][0]
            zero_depth = np.zeros((height, width))

            for idx, frame in enumerate(frame_names):
                target_depth_file = target_depth_dir / f"{frame}.npy"
                org_depth_file = self.data / f"depth/1x/{frame}.npy"
                
                if target_depth_file.exists():
                    continue

                if not org_depth_file.exists():
                    np.save(target_depth_file, zero_depth)
                    continue

                depth = np.load(org_depth_file)
                downscaled_depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
                np.save(target_depth_file, downscaled_depth)

        return image_filenames, depth_filenames, cams
