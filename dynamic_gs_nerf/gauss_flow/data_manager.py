from dataclasses import dataclass, field
from typing import Literal, Type, Union

import torch

from nerfstudio.data.datamanagers.full_images_datamanager import FullImageDatamanager, FullImageDatamanagerConfig
from nerfstudio.data.datasets.depth_dataset import DepthDataset


@dataclass
class ImageTimeDatamanagerConfig(FullImageDatamanagerConfig):
    _target: Type = field(default_factory=lambda: ImageTimeDatamanager)

class ImageTimeDatamanager(FullImageDatamanager[DepthDataset]):
    """
    A datamanager that outputs full images and cameras instead of raybundles. This makes the
    datamanager more lightweight since we don't have to do generate rays. Useful for full-image
    training e.g. rasterization pipelines
    """

    config: ImageTimeDatamanagerConfig

    def __init__(
        self,
        config: ImageTimeDatamanagerConfig,
        device: Union[torch.device, str] = "cpu",
        test_mode: Literal["test", "val", "inference"] = "val",
        world_size: int = 1,
        local_rank: int = 0,
        **kwargs,
    ):
        super().__init__(
            config=config,
            device=device,
            test_mode=test_mode,
            world_size=world_size,
            local_rank=local_rank,
            **kwargs,
        )
        self.train_unseen_cameras = self.initial_train_cameras()

    def initial_train_cameras(self):
        return [i for i, _ in sorted(enumerate(self.train_dataset.cameras.times), key=lambda x: x[1][0])]

