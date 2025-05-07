from dataclasses import dataclass
import json
from typing import Any, Dict
from PIL import Image

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from pathlib import Path
import json

from utils.datasets.normalize import (
    align_principle_axes,
    similarity_from_cameras,
    transform_cameras,
    transform_points,
)

@dataclass
class ImageData:
    cam2world: np.ndarray
    intrinsic_K: np.ndarray
    image_size: tuple[int, int]
    time_id: int 

    depth: np.ndarray | None = None
    
T_origin_cam_1 = np.array([[0.0075669399992223775, -0.8622642531908509, 0.5064021120495771, -0.10888508706140533],
                            [-0.9991131122325053, -0.027496361847876103, -0.03188948181152849, 0.04128046529792671],
                            [0.04142137593230472, -0.5057116844154926, -0.8617075848926475, 0.3671096225108125],
                            [0.0, 0.0, 0.0, 1.0]])
T_origin_cam_2 = np.array([[-0.9999440125148735, -0.010517000786099987, 0.0011681310135393612, 0.114427991488931],
                            [-0.009479051715092569, 0.841209242924175, -0.5406266338218129, 0.19848493946374854],
                            [0.004703128127351303, -0.5406074382705002, -0.8412618369285532, 0.36245716317098636],
                            [0.0, 0.0, 0.0, 1.0]])
T_origin_cam_3 = np.array([[-0.034666515092594226, 0.8591262226400788, -0.5105882551561873, 0.2919138355990748],
                            [0.9976076017538381, -0.0008279158114980703, -0.06912588139281654, 0.005529247557228796],
                            [-0.059810581457297764, -0.5117630781206511, -0.8570421496158571, 0.3827483216661754],
                            [0.0, 0.0, 0.0, 1.0]])

T_origin = {0: T_origin_cam_1, 1: T_origin_cam_2, 2: T_origin_cam_3}

def _reproject_depth(depth_2d: np.ndarray, K_src: np.ndarray, K_dst: np.ndarray, target_size: np.ndarray) -> np.ndarray:
    height, width = depth_2d.shape[:2]
    fx, fy, cx, cy = K_src[0, 0], K_src[1, 1], K_src[0, 2], K_src[1, 2]

    # Create pixel index grid (float64 only if needed)
    y, x = np.indices((height, width))
    x = x.astype(np.float32)
    y = y.astype(np.float32)

    z = depth_2d.squeeze()  # (H, W)
    valid_mask = z > 0

    # Backproject to camera space
    x_cam = (x - cx) * z / fx
    y_cam = (y - cy) * z / fy

    x_cam = x_cam[valid_mask]
    y_cam = y_cam[valid_mask]
    z = z[valid_mask]

    # Project to new camera intrinsics
    fx_dst, fy_dst = K_dst[0, 0], K_dst[1, 1]
    cx_dst, cy_dst = K_dst[0, 2], K_dst[1, 2]

    x_proj = np.round((x_cam * fx_dst / z) + cx_dst).astype(int)
    y_proj = np.round((y_cam * fy_dst / z) + cy_dst).astype(int)

    H_dst, W_dst = target_size
    mask = (x_proj >= 0) & (x_proj < W_dst) & (y_proj >= 0) & (y_proj < H_dst)

    projected_depth = np.zeros((H_dst, W_dst), dtype=np.float32)
    projected_depth[y_proj[mask], x_proj[mask]] = z[mask]
    return projected_depth[..., np.newaxis]

def _extract_intrinsics(camera_info: dict[str, float]) -> np.ndarray:
    fx = camera_info["focal_length"]
    fy = fx * camera_info["pixel_aspect_ratio"]
    cx, cy = camera_info["principal_point"]
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

def _camera_info(camera_dir: str, file_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open(camera_dir / f"{file_name}.json") as file:
        camera_info_file = json.load(file)

    cam_num = int(file_name.split("_")[1]) - 1
    K = _extract_intrinsics(camera_info_file)

    # rot = np.array(camera_info_file["orientation"])
    # trans = np.array(camera_info_file["position"]).reshape(3, 1)

    bottom = np.array([0, 0, 0, 1]).reshape(1, 4)
    # w2c = np.concatenate([np.concatenate([rot, -rot @ trans], axis=1), bottom], axis=0)
    c2w = np.copy(T_origin[cam_num])
    c2w[:3, 3] *= 1000
    image_size = camera_info_file["image_size"]
    image_size = image_size if image_size[1] > image_size[0] else (image_size[1], image_size[0])

    depth_K = _extract_intrinsics(camera_info_file["depth"]) if "depth" in camera_info_file else None
    # return K, np.linalg.inv(w2c), image_size, depth_K
    return K, c2w, image_size, depth_K

def _parse_camera_info(camera_dir: Path, item_ids: list[int], factor: int, depth_dir: Path) -> dict[str, ImageData]:
    cam2worlds = []
    img_info_by_id: dict[str, ImageData] = {}
    has_depth = depth_dir.exists()
    for item_id in item_ids:
        K, cam2world, image_size, depth_K = _camera_info(camera_dir, item_id)
        time_id = int(item_id.split("_")[-1])
        depth_2d = None
        depth_path = depth_dir / f"{item_id}.npy"
        if has_depth and depth_path.exists():
            depth_2d = np.array(np.load(depth_path), dtype=np.float32)
            if depth_K is not None:
                depth_2d = _reproject_depth(depth_2d, depth_K, K, image_size)
        
        K[:2, :] /= factor
        img_info_by_id[item_id] = ImageData(
            cam2world=cam2world,
            intrinsic_K=K,
            image_size=(image_size[0] // factor, image_size[1] // factor),
            time_id=time_id,
            depth=depth_2d,
        )
        cam2worlds.append(cam2world)

    return img_info_by_id

def _extract_init_points_from_depth(img_info_by_id: dict[str, ImageData], item_ids: list[str]) -> np.ndarray:
    all_points3D = []
    for item_id in item_ids:
        if item_id not in img_info_by_id:
            raise ValueError(f"Item ID {item_id} not found in image info by ID.")
        item_info = img_info_by_id[item_id]
        if item_info.depth is None:
            raise ValueError(f"Depth data not available for item ID {item_id}.")
        depth_2d = item_info.depth
        height, width, _  = depth_2d.shape
        K, cam2world = item_info.intrinsic_K, item_info.cam2world
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        x_indices, y_indices = np.meshgrid(np.arange(width), np.arange(height))
        index_grid = np.array(np.dstack((x_indices, y_indices)), dtype=np.float64)
        index_grid -= [cx, cy]
        index_grid = np.concatenate((index_grid, np.ones((height, width, 1))), axis=2)

        points3D = (index_grid * depth_2d / [fx, fy, 1]).reshape((-1, 3))
        points_homogeneous = np.hstack((points3D, np.ones((points3D.shape[0], 1))))
        all_points3D.append((cam2world @ points_homogeneous.T).T[::2, :3])

    return np.concatenate(all_points3D, axis=0)


class Parser:
    """COLMAP parser."""

    def __init__(
        self,
        data_dir: str,
        factor: int = 1,
        normalize: bool = True,
    ):
        self.data_dir = Path(data_dir)

        self.camera_dir: Path = self.data_dir / "camera"
        dataset_info: Path = self.data_dir / "dataset.json"
        self.image_dir: Path = self.data_dir / "rgb" / "1x"
        self.factor = factor

        assert self.camera_dir.exists(), "Camera directory does not exist."
        assert dataset_info.exists(), "No dataset info file found."
        assert self.image_dir.exists(), "Image directory does not exist."

        self.depth_dir: Path = self.data_dir / "depth" / "1x"
        self.has_depth_data = self.depth_dir.exists()

        with open(dataset_info) as file:
            dataset_info_file = json.load(file)
        
        self.bounds = np.array([0.01, 1.0])
        self.train_ids = dataset_info_file["train_ids"]
        self.val_ids = dataset_info_file["val_ids"]
        
        self.img_info_by_id = _parse_camera_info(self.camera_dir, dataset_info_file["ids"], self.factor, self.depth_dir)
        time_ids = [img_info.time_id for img_info in self.img_info_by_id.values()]
        self.time_min, self.time_max = min(time_ids), max(time_ids)
        cam2worlds = [img_info.cam2world for img_info in self.img_info_by_id.values()]

        if self.has_depth_data:
            self.points = _extract_init_points_from_depth(self.img_info_by_id, self.train_ids[:1])
        else:
            self.points = np.load(self.data_dir / "points.npy")

        if normalize:
            cam2worlds = np.stack(cam2worlds, axis=0)
            T1 = similarity_from_cameras(cam2worlds)
            cam2worlds = transform_cameras(T1, cam2worlds)
            # self.points = transform_points(T1, self.points)

            T2 = align_principle_axes(transform_points(T1, self.points))
            cam2worlds = transform_cameras(T2, cam2worlds)
            # self.points = transform_points(T2, self.points)

        # for i, item_id in enumerate(self.img_info_by_id.keys()):
        #     self.img_info_by_id[item_id].cam2world = cam2worlds[i]

        camera_locations = cam2worlds[:, :3, 3]
        camera_scale = np.max(np.linalg.norm(camera_locations - np.mean(camera_locations, axis=0), axis=1))
        points_scale = np.linalg.norm(self.points.max(axis=0) - self.points.min(axis=0))
        self.scene_scale = max(camera_scale, points_scale)

        print(f"Parsed camera info for {len(self.img_info_by_id)} images")

    def get_all_cam2worlds(self) -> np.ndarray:
        """Get all camera to world matrices."""
        cam2worlds = []
        for item_info in self.img_info_by_id.values():
            cam2worlds.append(item_info.cam2world)
        return np.array(cam2worlds)
    
    def get_intrinsic_K(self) -> np.ndarray:
        """Get intrinsic K matrices."""
        return list(self.img_info_by_id.values())[0].intrinsic_K
    
    def get_image_size(self) -> tuple[int, int]:
        """Get intrinsic K matrices."""
        return list(self.img_info_by_id.values())[0].image_size
    


class Dataset:
    """A simple dataset class."""

    def __init__(
        self,
        parser: Parser,
        split: str = "train",
    ):
        self.parser = parser
        self.image_ids = self.parser.train_ids if split == "train" else self.parser.val_ids

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, item: int) -> Dict[str, Any]:
        image_id = self.image_ids[item]
        image = imageio.imread(self.parser.image_dir / (image_id + ".png"))[..., :3]
        image_pil = Image.fromarray(image)
        new_size = (image_pil.width // self.parser.factor, image_pil.height // self.parser.factor)
        image_resized = image_pil.resize(new_size, resample=Image.BILINEAR)
        image_info = self.parser.img_info_by_id[image_id]

        data = {
            "K": torch.from_numpy(image_info.intrinsic_K.copy()).float(),
            "camtoworld": torch.from_numpy(image_info.cam2world).float(),
            "image": torch.from_numpy(np.array(image_resized)).float(),
            "time": image_info.time_id / (self.parser.time_max - self.parser.time_min),
            "image_id": item,  # the index of the image in the dataset
        }

        if image_info.depth is not None:
            depth_resized = cv2.resize(image_info.depth, new_size, interpolation=cv2.INTER_AREA)[..., np.newaxis]
            data["depth"] = torch.from_numpy(depth_resized).float()
        return data
