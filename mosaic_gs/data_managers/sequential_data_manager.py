from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Tuple, Type, Union

import torch
from rich.progress import track
from torch.nn import Parameter
from typing_extensions import assert_never

from nerfstudio.cameras.cameras import Cameras
from nerfstudio.data.dataparsers.base_dataparser import DataparserOutputs
from nerfstudio.data.datamanagers.base_datamanager import DataManager
from nerfstudio.utils.rich_utils import CONSOLE
from nerfstudio.data.datamanagers.full_images_datamanager import FullImageDatamanagerConfig, _undistort_image

from mosaic_gs.datasets.dynamic_dataset import CustomDataset
from mosaic_gs.data_parsers.dynamic_data_parser import DynamicGSParser


@dataclass
class SequentialDatamanagerConfig(FullImageDatamanagerConfig):
    _target: Type = field(default_factory=lambda: SequentialDatamanager)

    cache_images: str = "gpu"

class SequentialDatamanager(DataManager):
    """
    A datamanager that outputs full images and cameras instead of raybundles. This makes the
    datamanager more lightweight since we don't have to do generate rays. Useful for full-image
    training e.g. rasterization pipelines
    """

    config: SequentialDatamanagerConfig
    train_dataset: CustomDataset
    eval_dataset: CustomDataset

    def __init__(
        self,
        config: SequentialDatamanagerConfig,
        device: Union[torch.device, str] = "cpu",
        test_mode: Literal["test", "val", "inference"] = "val",
        world_size: int = 1,
        local_rank: int = 0,
        **kwargs,
    ):
        self.config = config
        self.device = device
        self.world_size = world_size
        self.local_rank = local_rank
        self.sampler = None
        self.test_mode = test_mode
        self.dataparser_config = self.config.dataparser
        if self.config.data is not None:
            self.config.dataparser.data = Path(self.config.data)
        else:
            self.config.data = self.config.dataparser.data
        self.dataparser: DynamicGSParser = self.dataparser_config.setup()
        if test_mode == "inference":
            self.dataparser.downscale_factor = 1  # Avoid opening images
        self.includes_time = self.dataparser.includes_time

        self.train_dataparser_outputs: DataparserOutputs = self.dataparser.get_dataparser_outputs(split="train")
        self.train_dataset = self.create_dataset(self.train_dataparser_outputs)
        self.eval_dataset = self.create_dataset(self.dataparser.get_dataparser_outputs(split="val"))
        if len(self.train_dataset) > 500 and self.config.cache_images == "gpu":
            CONSOLE.print(
                "Train dataset has over 500 images, overriding cache_images to cpu",
                style="bold yellow",
            )
            self.config.cache_images = "cpu"
        self.exclude_batch_keys_from_device = self.train_dataset.exclude_batch_keys_from_device
        if self.config.masks_on_gpu is True:
            self.exclude_batch_keys_from_device.remove("mask")
        if self.config.images_on_gpu is True:
            self.exclude_batch_keys_from_device.remove("image")

        assert len(self.train_dataset) > 0, "No data found in dataset"
        
        super().__init__()

        self._train_data_by_frame = self._load_images("train", cache_images_device=self.config.cache_images)
        self._eval_data_by_frame = self._load_images("eval", cache_images_device=self.config.cache_images)

        self._num_frames = max(list(self._train_data_by_frame.keys()))

    def _load_images(
        self, split: Literal["train", "eval"], cache_images_device: Literal["cpu", "gpu"]
    ) -> Dict[str, List[Tuple[Cameras, Dict[str, torch.Tensor]]]]:
        undistorted_images: List[Dict[str, torch.Tensor]] = []

        # Which dataset?
        if split == "train":
            dataset = self.train_dataset
        elif split == "eval":
            dataset = self.eval_dataset
        else:
            assert_never(split)

        def undistort_idx(idx: int) -> Dict[str, torch.Tensor]:
            data = dataset.get_data(idx, image_type=self.config.cache_images_type)
            camera = dataset.cameras[idx].reshape(())
            assert data["image"].shape[1] == camera.width.item() and data["image"].shape[0] == camera.height.item(), (
                f'The size of image ({data["image"].shape[1]}, {data["image"].shape[0]}) loaded '
                f'does not match the camera parameters ({camera.width.item(), camera.height.item()})'
            )
            if camera.distortion_params is None or torch.all(camera.distortion_params == 0):
                return data
            K = camera.get_intrinsics_matrices().numpy()
            distortion_params = camera.distortion_params.numpy()
            image = data["image"].numpy()

            K, image, mask = _undistort_image(camera, distortion_params, data, image, K)
            data["image"] = torch.from_numpy(image)
            if mask is not None:
                data["mask"] = mask

            dataset.cameras.fx[idx] = float(K[0, 0])
            dataset.cameras.fy[idx] = float(K[1, 1])
            dataset.cameras.cx[idx] = float(K[0, 2])
            dataset.cameras.cy[idx] = float(K[1, 2])
            dataset.cameras.width[idx] = image.shape[1]
            dataset.cameras.height[idx] = image.shape[0]
            return data

        CONSOLE.log(f"Caching / undistorting {split} images")
        with ThreadPoolExecutor(max_workers=2) as executor:
            undistorted_images = list(
                track(
                    executor.map(
                        undistort_idx,
                        range(len(dataset)),
                    ),
                    description=f"Caching / undistorting {split} images",
                    transient=True,
                    total=len(dataset),
                )
            )

        # Move to device.
        def move_to_gpu(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.to(self.device)
        
        def move_to_cpu(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.pin_memory()

        assert cache_images_device in ["cpu", "gpu"], "Unexpected device for cache."
        move_to_device = move_to_gpu if cache_images_device == "gpu" else move_to_cpu
        camera_info: Cameras = move_to_device(dataset.cameras)
        for cache in undistorted_images:
            cache["image"] = move_to_device(cache["image"])
            if "mask" in cache:
                cache["mask"] = move_to_device(cache["mask"])
            if "depth" in cache:
                cache["depth"] = move_to_device(cache["depth"])

        # Organize frame data by index.
        frame_data_by_idx: dict[int, List] = defaultdict(list)
        for idx, frame_num in enumerate(camera_info.metadata["indices"]):
            frame_num = frame_num.item()
            frame_data_by_idx[frame_num].append((camera_info[idx:idx + 1], undistorted_images[idx]))

        return frame_data_by_idx
    
    @property
    def training_frame_indices(self):
        return list(self._train_data_by_frame.keys())
    
    @property
    def evaluation_frame_indices(self):
        return list(self._eval_data_by_frame.keys())

    def create_dataset(self, dataparser_outputs: DataparserOutputs) -> CustomDataset:
        """Sets up the data loaders for evaluation"""
        return CustomDataset(
            dataparser_outputs=dataparser_outputs,
            scale_factor=self.config.camera_res_scale_factor,
        )

    def get_datapath(self) -> Path:
        return self.config.dataparser.data

    def setup_train(self):
        """Sets up the data loaders for training"""

    def setup_eval(self):
        """Sets up the data loader for evaluation"""

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        """Get the param groups for the data manager.
        Returns:
            A list of dictionaries containing the data manager's param groups.
        """
        return {}

    def get_train_rays_per_batch(self):
        """Returns resolution of the image returned from datamanager."""
        if len(self._train_data_by_frame) != 0:
            _, img_data = self._train_data_by_frame[0][0]
            h = img_data["image"].shape[0]
            w = img_data["image"].shape[1]
            return h * w
        else:
            return 800 * 800

    def next_train(self, frame_idx: int) -> List[Tuple[Cameras, Dict]]:
        """Returns the next training batch

        Returns a Camera instead of raybundle"""
        assert frame_idx in self._train_data_by_frame, f"Frame index {frame_idx} isn't in train dataset."

        all_frame_data = self._train_data_by_frame[frame_idx]
        return self._next_data(all_frame_data)

    def next_eval(self, frame_idx: int) -> Tuple[Cameras, Dict]:
        """Returns the next evaluation batch

        Returns a Camera instead of raybundle"""
        return self.next_eval_image(frame_idx=frame_idx)

    def next_eval_image(self, frame_idx: int) -> Tuple[Cameras, Dict]:
        """Returns the next evaluation batch

        Returns a Camera instead of raybundle"""
        assert frame_idx in self._eval_data_by_frame, f"Frame index {frame_idx} isn't in eval dataset."

        all_frame_data = self._eval_data_by_frame[frame_idx]
        return self._next_data(all_frame_data)

    def _next_data(self, all_frame_data: List[Tuple[Cameras, Dict]]) -> Tuple[Cameras, Dict]:
        """Returns the next data batch

        Returns a Camera instead of raybundle"""
        for idx, (camera, data) in enumerate(all_frame_data):
            data = data.copy()
            for key, param in data.items():
                if not isinstance(param, torch.Tensor):
                    continue
                data[key] = param.clone().detach().to(self.device)
            all_frame_data[idx] = (camera.to(self.device), data)
        return all_frame_data

