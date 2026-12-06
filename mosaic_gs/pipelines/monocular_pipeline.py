from pathlib import Path
import random
from time import time
import typing
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple, Type

import torch
import torch.distributed as dist
from torch.cuda.amp.grad_scaler import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
import torchvision.utils as vutils

from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from nerfstudio.data.datamanagers.base_datamanager import DataManager
from nerfstudio.models.base_model import Model
from nerfstudio.utils import profiler
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.pipelines.base_pipeline import VanillaPipeline, VanillaPipelineConfig, Pipeline

from mosaic_gs.utils.camera_torch import get_visible_regions


@dataclass
class MonocularPipelineConfig(VanillaPipelineConfig):
    """Configuration for pipeline instantiation"""

    _target: Type = field(default_factory=lambda: MonocularPipeline)
    """target class to instantiate"""

class MonocularPipeline(VanillaPipeline):
    """The pipeline class for the vanilla nerf setup of multiple cameras for one or a few scenes.

    Args:
        config: configuration to instantiate pipeline
        device: location to place model and data
        test_mode:
            'val': loads train/val datasets into memory
            'test': loads train/test dataset into memory
            'inference': does not load any dataset into memory
        world_size: total number of machines available
        local_rank: rank of current machine
        grad_scaler: gradient scaler used in the trainer

    Attributes:
        datamanager: The data manager that will be used
        model: The model that will be used
    """
    def __init__(
        self,
        *args,
        max_num_iterations: int = 30_000,
        data_path: Path = "",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._train_frame_indices = self.datamanager.training_frame_indices.copy()
    
    def _get_frame_loss_dict(self, optimization_data: List[Tuple[Cameras, Dict]]):
        batch_metrics_dict = {}
        batch_loss_dict = {}
        
        batch_len = len(optimization_data)
        for ray_bundle, batch in optimization_data:
            model_outputs = self._model(ray_bundle, batch)  # train distributed data parallel model if world_size > 1
            metrics_dict = self.model.get_metrics_dict(model_outputs, batch)
            loss_dict = self.model.get_loss_dict(model_outputs, batch, metrics_dict)
            for key in metrics_dict:
                batch_metrics_dict[key] = batch_metrics_dict.get(key, 0) + metrics_dict[key] / batch_len
            for key in loss_dict:
                batch_loss_dict[key] = batch_loss_dict.get(key, 0) + loss_dict[key] / batch_len

        return batch_loss_dict, batch_metrics_dict

    def _get_covisible_regions(self, frame_idx: int, eval_frame_data: list[tuple[Cameras, Dict[str, Any]]]):
        train_depths: list[torch.Tensor] = []
        train_cameras: list[Cameras] = []
        for camera, batch in self.datamanager.next_train(frame_idx):
            train_depths.append(batch["depth_image"])
            train_cameras.append(camera)

        covisible_masks = []
        for eval_camera, batch in eval_frame_data:
            if "covisible_mask" in batch:
                covisible_masks.append(batch["covisible_mask"].to(torch.bool).squeeze(-1))
                continue
            covisible_masks.append(get_visible_regions(train_cameras, train_depths, eval_camera))
        return covisible_masks    

    @profiler.time_function
    def get_train_loss_dict(self, step: int):
        """This function gets your training loss dict. This will be responsible for
        getting the next batch of data from the DataManager and interfacing with the
        Model class, feeding the data to the model's forward function.

        Args:
            step: current iteration step to update sampler if using DDP (distributed)
        """
        if len(self._train_frame_indices) == 0:
            self._train_frame_indices = self.datamanager.training_frame_indices.copy()
        frame_idx = random.choice(self._train_frame_indices)
        self._train_frame_indices.remove(frame_idx)

        current_frame_data = self.datamanager.next_train(frame_idx)
        return self._get_frame_loss_dict(current_frame_data)

    @profiler.time_function
    def get_eval_loss_dict(self, step: int) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
        """This function gets your evaluation loss dict. It needs to get the data
        from the DataManager and feed it to the model's forward function

        Args:
            step: current iteration step
        """
        self.eval()
        frame_idx = random.choice(self.datamanager.evaluation_frame_indices)
        current_frame_data = self.datamanager.next_eval(frame_idx)
        covisible_regions = self._get_covisible_regions(frame_idx, current_frame_data)

        batch_metrics = {}
        for idx, (camera, batch) in enumerate(current_frame_data):
            outputs = self.model.get_outputs_for_camera(camera)
            metrics_dict, images_dict = self.model.get_image_metrics_and_images(outputs, batch, covisible_regions[idx])
            assert "num_rays" not in metrics_dict
            metrics_dict["num_rays"] = (camera.height * camera.width * camera.size).item()
            batch_metrics = {key: batch_metrics.get(key, 0) + value / len(current_frame_data) for key, value in metrics_dict.items()}

        self.train()
        return outputs, batch_metrics, images_dict

    @profiler.time_function
    def get_eval_image_metrics_and_images(self, step: int):
        """This function gets your evaluation loss dict. It needs to get the data
        from the DataManager and feed it to the model's forward function

        Args:
            step: current iteration step
        """
        self.eval()
        frame_idx = random.choice(self.datamanager.evaluation_frame_indices)
        current_frame_data = self.datamanager.next_eval(frame_idx)
        covisible_regions = self._get_covisible_regions(frame_idx, current_frame_data)

        batch_metrics = {}
        for idx, (camera, batch) in enumerate(current_frame_data):
            outputs = self.model.get_outputs_for_camera(camera)
            metrics_dict, images_dict = self.model.get_image_metrics_and_images(outputs, batch, covisible_regions[idx])
            assert "num_rays" not in metrics_dict
            metrics_dict["num_rays"] = (camera.height * camera.width * camera.size).item()
            batch_metrics = {key: batch_metrics.get(key, 0) + value / len(current_frame_data) for key, value in metrics_dict.items()}

        self.train()
        return batch_metrics, images_dict
    
    @profiler.time_function
    def save_train_frame_renders(self, output_path):
        image_prefix = "train"
        self.eval()
        output_path.mkdir(exist_ok=True, parents=True)
        num_images = len(self.datamanager.training_frame_indices)
        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
            MofNCompleteColumn(),
            transient=True,
        ) as progress:
            task = progress.add_task("[green]Evaluating all images...", total=num_images)
            for frame_idx in sorted(self.datamanager.training_frame_indices):
                current_frame_data = self.datamanager.next_train(frame_idx)

                for camera, batch in current_frame_data:
                    cam_id = camera.metadata["camera_ids"].item()
                    outputs = self.model.get_outputs_for_camera(camera=camera)

                    height, width = batch["image"].shape[:2]
                    covisible_region = torch.ones((height, width), dtype=torch.bool, device=self.device)
                    _, image_dict = self.model.get_image_metrics_and_images(outputs, batch, covisible_region)

                    if output_path is not None:
                        for key in image_dict.keys():
                            image = image_dict[key]  # [H, W, C] order
                            vutils.save_image(
                                image.permute(2, 0, 1).cpu(), output_path / f"{image_prefix}_{key}_{frame_idx:04d}_{cam_id}.png"
                            )

                progress.advance(task)
                frame_idx = frame_idx + 1
        self.train()

    @profiler.time_function
    def get_average_eval_image_metrics(
        self,
        step: Optional[int] = None,
        output_path: Optional[Path] = None,
        path_by_output_name: dict[str, Path] | None = None,
        get_std: bool = False,
    ):
        """Get the average metrics for evaluation images."""
        self.eval()
        if output_path is not None:
            output_path = Path(output_path)
            output_path.mkdir(parents=True, exist_ok=True)
            path_by_output_name = {"rendered_img": output_path}
        metrics_dict_list = []
        num_images = len(self.datamanager.evaluation_frame_indices)
        if path_by_output_name is not None:
            for path in path_by_output_name.values():
                path.mkdir(exist_ok=True, parents=True)
        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
            MofNCompleteColumn(),
            transient=True,
        ) as progress:
            task = progress.add_task("[green]Evaluating all images...", total=num_images)
            for frame_idx in sorted(self.datamanager.evaluation_frame_indices):
                current_frame_data = self.datamanager.next_eval(frame_idx)
                covisible_regions = self._get_covisible_regions(frame_idx, current_frame_data)

                for cam_idx, (camera, batch) in enumerate(current_frame_data):
                    cam_id = camera.metadata["camera_ids"].item()
                    # time this the following line
                    inner_start = time()
                    outputs = self.model.get_outputs_for_camera(camera=camera)
                    inner_end = time()

                    metrics_dict, image_dict = self.model.get_image_metrics_and_images(outputs, batch, covisible_regions[cam_idx])
                    height, width = camera.height, camera.width
                    num_rays = height * width

                    if path_by_output_name is not None:
                        for key, path in path_by_output_name.items():
                            if key not in image_dict:
                                continue
                            image = image_dict[key]  # [H, W, C] order
                            vutils.save_image(
                                image.permute(2, 0, 1).cpu(), path / f"{cam_id}_{frame_idx:05d}.png"
                            )
                    assert "num_rays_per_sec" not in metrics_dict
                    metrics_dict["num_rays_per_sec"] = (num_rays / (inner_end - inner_start)).item()
                    fps_str = "fps"
                    assert fps_str not in metrics_dict
                    metrics_dict[fps_str] = (metrics_dict["num_rays_per_sec"] / (height * width)).item()
                    metrics_dict_list.append(metrics_dict)

                progress.advance(task)
                frame_idx = frame_idx + 1

        metrics_dict = {}
        for key in metrics_dict_list[0].keys():
            if get_std:
                key_std, key_mean = torch.std_mean(
                    torch.tensor([metrics_dict[key] for metrics_dict in metrics_dict_list])
                )
                metrics_dict[key] = float(key_mean)
                metrics_dict[f"{key}_std"] = float(key_std)
            else:
                metrics_dict[key] = float(
                    torch.mean(torch.tensor([metrics_dict[key] for metrics_dict in metrics_dict_list]))
                )

        self.train()
        return metrics_dict
