from dataclasses import dataclass
import json
import sys
from typing import Any, Dict

import imageio.v2 as imageio
import numpy as np
import torch
from pathlib import Path
import json


@dataclass
class ImageData:
    world2cam: np.ndarray
    cam2world: np.ndarray
    intrinsic_K: np.ndarray
    image_size: tuple[int, int]
    time_id: int 

class Parser:
    """COLMAP parser."""

    def __init__(
        self,
        data_dir: str,
        factor: int = 1,
    ):
        data_dir = Path(data_dir)

        camera_dir: Path = data_dir / "camera"
        dataset_info: Path = data_dir / "dataset.json"
        self.image_dir: Path = data_dir / "rgb" / f"{factor}x"

        assert camera_dir.exists(), "Camera directory does not exist."
        assert dataset_info.exists(), "No dataset info file found."
        assert self.image_dir.exists(), "Image directory does not exist."

        with open(dataset_info) as file:
            dataset_info_file = json.load(file)

        with open(data_dir / "scene.json") as file:
            scene_info = json.load(file)

        with open(data_dir / "metadata.json") as file:
            metadata = json.load(file)

        self.points = np.load(data_dir / "points.npy")
        self.bounds = np.array([0.01, 1.0])
        self.img_info_by_id: dict[str, ImageData] = {}
        self.train_ids = dataset_info_file["train_ids"]
        self.val_ids = dataset_info_file["val_ids"]
        self.time_max, self.time_min = 0, sys.maxsize

        bottom = np.array([0, 0, 0, 1]).reshape(1, 4)
        camera_locations = []
        for item_id in dataset_info_file["ids"]:
            with open(camera_dir / f"{item_id}.json") as file:
                camera_info_file = json.load(file)

            rot = np.array(camera_info_file["orientation"])
            trans = np.array(camera_info_file["position"]).reshape(3, 1)
            w2c = np.concatenate([np.concatenate([rot, -rot @ trans], axis=1), bottom], axis=0)

            # camera intrinsics
            fx = camera_info_file["focal_length"]
            fy = fx * camera_info_file["pixel_aspect_ratio"]
            cx, cy = camera_info_file["principal_point"]
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            K[:2, :] /= factor

            time_id = metadata[item_id]["time_id"]
            self.time_max = max(self.time_max, time_id)
            self.time_min = min(self.time_min, time_id)
            image_size = camera_info_file["image_size"][1] // factor, camera_info_file["image_size"][0] // factor
            cam2world = np.linalg.inv(w2c)
            self.img_info_by_id[item_id] = ImageData(
                world2cam=w2c,
                cam2world=cam2world,
                intrinsic_K=K,
                image_size=image_size,
                time_id=time_id,
            )
            camera_locations.append(cam2world[:3, 3])
        self.scene_scale = np.max(np.linalg.norm(camera_locations - np.mean(camera_locations, axis=0), axis=1))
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
        image_info = self.parser.img_info_by_id[image_id]
        ms_per_frame = 1.0 / 5

        data = {
            "K": torch.from_numpy(image_info.intrinsic_K.copy()).float(),
            "camtoworld": torch.from_numpy(image_info.cam2world).float(),
            "image": torch.from_numpy(image).float(),
            "time": image_info.time_id * ms_per_frame / (self.parser.time_max * ms_per_frame - self.parser.time_min * ms_per_frame),
            "image_id": item,  # the index of the image in the dataset
        }
        return data
