from enum import Enum
import os
from pathlib import Path
from time import time
import typing
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple, Type

import random

import cv2
import imageio
import torch
import torch.distributed as dist
from torch.cuda.amp.grad_scaler import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
import torchvision.utils as vutils
from torchvision.models.optical_flow import raft_large
import torchvision.transforms as T
import torch.nn.functional as F

from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from nerfstudio.models.base_model import Model
from nerfstudio.utils import profiler
from nerfstudio.pipelines.base_pipeline import VanillaPipeline, VanillaPipelineConfig, Pipeline
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes
from nerfstudio.cameras.cameras import Cameras

from mosaic_gs.data_managers.sequential_data_manager import SequentialDatamanager
from mosaic_gs.models.mosaic_gs import MosaicModelConfig, MosaicModel, OptimizationMode
from mosaic_gs.pipelines.monocular_pipeline import MonocularPipelineConfig, MonocularPipeline
from mosaic_gs.utils.camera_torch import get_visible_regions, _project_to_world
from mosaic_gs.tracking.tracking import bootstapir_process_folder, cotracker_process_folder, visualize_tracks

import numpy as np


def resize_image(image: torch.Tensor, d: int, max_pooling: bool=False):
    """
    Downscale images using the same 'area' method in opencv

    :param image shape [H, W, C]
    :param d downscale factor (must be 2, 4, 8, etc.)

    return downscaled image in shape [H//d, W//d, C]
    """
    import torch.nn.functional as tf

    image = image.to(torch.float32)
    if max_pooling:
        return tf.max_pool2d(image.permute(2, 0, 1)[None, ...], d, stride=d).squeeze(0).permute(1, 2, 0)
    weight = (1.0 / (d * d)) * torch.ones((1, 1, d, d), dtype=torch.float32, device=image.device)
    return tf.conv2d(image.permute(2, 0, 1)[:, None, ...], weight, stride=d).squeeze(1).permute(1, 2, 0)


@dataclass
class MosaicPipelineConfig(MonocularPipelineConfig):
    _target: Type = field(default_factory=lambda: MosaicPipeline)

    model: MosaicModelConfig = field(default_factory=MosaicModelConfig)
    """specifies the model config"""

class MosaicPipeline(MonocularPipeline):
    def __init__(
        self,
        config: MosaicPipelineConfig,
        device: str,
        test_mode: Literal["test", "val", "inference"] = "val",
        world_size: int = 1,
        local_rank: int = 0,
        grad_scaler: Optional[GradScaler] = None,
        max_num_iterations: int = 30_000,
        data_path: Path = "",
    ):
        Pipeline.__init__(self)
        self.config = config
        self.test_mode = test_mode
        self.datamanager: SequentialDatamanager = config.datamanager.setup(
            device=device, test_mode=test_mode, world_size=world_size, local_rank=local_rank
        )
        assert self.datamanager.train_dataset is not None, "Missing input dataset"

        self._train_frame_indices = self.datamanager.training_frame_indices.copy()
        self._model: MosaicModel = config.model.setup(
            scene_box=self.datamanager.train_dataset.scene_box,
            num_train_data=len(self.datamanager.train_dataset),
            num_frames=len(self.datamanager.training_frame_indices),
            metadata=self.datamanager.train_dataset.metadata,
            device=device,
            grad_scaler=grad_scaler,
        )
        self.model.to(device)
        self.world_size = world_size

        if world_size > 1:
            self._model = typing.cast(Model, DDP(self._model, device_ids=[local_rank], find_unused_parameters=True))
            dist.barrier(device_ids=[local_rank])

