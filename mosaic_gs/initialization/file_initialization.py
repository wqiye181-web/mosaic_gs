from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Type

import numpy as np
import torch

import nerfstudio.configs.base_config as cfg
from nerfstudio.configs.base_config import InstantiateConfig


@dataclass
class BaseInitializationConfig(InstantiateConfig):
    """Base initialization config"""

    _target: Type = field(default_factory=lambda: BaseInitialization)
    """_target: target class to instantiate"""


class BaseInitialization(ABC):
    """A class for extarcting initial points from a file."""

    config: BaseInitializationConfig

    def __init__(self, config: BaseInitializationConfig):
        super().__init__()
        self.config = config

    @abstractmethod
    def get_init_points(self, img_filenames: list[Path], depth_filenames: list[Path], cams: dict[str, list], data_dir: Path) -> torch.Tensor:
        """Method to perform initialization."""
        raise NotImplementedError("This method should be implemented in subclasses.")


@dataclass
class FileInitializationConfig(BaseInitializationConfig):
    """Basic initialization config"""

    points_file: Path = ""
    """Path to the file containing initial points for initialization."""
    _target: Type = field(default_factory=lambda: FileInitialization)
    """_target: target class to instantiate"""

class FileInitialization:
    """A class for extarcting initial points from a file."""

    config: FileInitializationConfig

    def get_init_points(self, img_filenames: list[Path], depth_filenames: list[Path], cams: dict[str, list]) -> torch.Tensor:
        """Method to perform initialization."""
        points3D = np.load(self.config.points_file) 
        points3D = torch.from_numpy(points3D).to(torch.float32)
        num_points = points3D.shape[0]

        points_rgb = (torch.rand((num_points, 3)) * 255).to(torch.uint8)
        points_info = torch.cat((points3D, points_rgb.reshape((-1, 3)), torch.zeros((num_points, 1))), dim=-1)
        return points_info
