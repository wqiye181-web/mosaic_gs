from pathlib import Path
from time import time
import typing
from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Optional, Tuple, Type

import torch
import torch.distributed as dist
from torch.cuda.amp.grad_scaler import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
import torchvision.utils as vutils

from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from nerfstudio.data.datamanagers.base_datamanager import DataManager
from nerfstudio.models.base_model import Model
from nerfstudio.utils import profiler

from nerfstudio.pipelines.base_pipeline import VanillaPipeline, VanillaPipelineConfig, Pipeline
from nerfstudio.utils import profiler

from gauss_flow.utils.camera_torch import get_visible_regions

@dataclass
class CustomPipelineConfig(VanillaPipelineConfig):
    _target: Type = field(default_factory=lambda: CustomPipeline)


class CustomPipeline(VanillaPipeline):

    def __init__(
        self,
        config: CustomPipelineConfig,
        device: str,
        test_mode: Literal["test", "val", "inference"] = "val",
        world_size: int = 1,
        local_rank: int = 0,
        grad_scaler: Optional[GradScaler] = None,
    ):
        Pipeline.__init__(self)
        self.config = config
        self.test_mode = test_mode
        self.datamanager: DataManager = config.datamanager.setup(
            device=device, test_mode=test_mode, world_size=world_size, local_rank=local_rank
        )
        seed_pts = None
        max_time_t = 0
        if hasattr(self.datamanager, "train_dataparser_outputs"):
            max_time_t = self.datamanager.train_dataparser_outputs.metadata.get("max_time_t", 0)
            if "points3D_xyz" in self.datamanager.train_dataparser_outputs.metadata:
                pts = self.datamanager.train_dataparser_outputs.metadata["points3D_xyz"]
                pts_rgb = self.datamanager.train_dataparser_outputs.metadata["points3D_rgb"]
                pts_flag = self.datamanager.train_dataparser_outputs.metadata["points3D_flag"]
                seed_pts = (pts, pts_rgb, pts_flag)

        self._model = config.model.setup(
            scene_box=self.datamanager.train_dataset.scene_box,
            num_train_data=len(self.datamanager.train_dataset),
            metadata=self.datamanager.train_dataset.metadata,
            device=device,
            grad_scaler=grad_scaler,
            seed_points=seed_pts,
            max_time_t=max_time_t,
        )
        self.model.to(device)

        self.world_size = world_size
        if world_size > 1:
            self._model = typing.cast(Model, DDP(self._model, device_ids=[local_rank], find_unused_parameters=True))
            dist.barrier(device_ids=[local_rank])


    @profiler.time_function
    def get_train_loss_dict(self, step: int):
        """This function gets your training loss dict. This will be responsible for
        getting the next batch of data from the DataManager and interfacing with the
        Model class, feeding the data to the model's forward function.

        Args:
            step: current iteration step to update sampler if using DDP (distributed)
        """
        ray_bundle, batch = self.datamanager.next_train(step)
        model_outputs = self._model(ray_bundle, batch)  # train distributed data parallel model if world_size > 1
        metrics_dict = self.model.get_metrics_dict(model_outputs, batch)
        loss_dict = self.model.get_loss_dict(model_outputs, batch, metrics_dict)

        return model_outputs, loss_dict, metrics_dict

    @profiler.time_function
    def get_eval_loss_dict(self, step: int) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
        """This function gets your evaluation loss dict. It needs to get the data
        from the DataManager and feed it to the model's forward function

        Args:
            step: current iteration step
        """
        self.eval()
        camera, batch = self.datamanager.next_eval(step)
        camera_indices = camera.metadata.get("indices", None)
        assert camera_indices is not None, "Camera indices must be provided in metadata"

        train_cameras = self.datamanager.train_cameras[camera_indices]
        train_depths: list[torch.Tensor] = []
        for cam in train_cameras:
            indx = cam.metadata.get("indices", None)
            train_depths.append(self.datamanager.cached_train[indx]["depth_image"])

        visible_regions = get_visible_regions(train_cameras, train_depths, camera)

        model_outputs = self.model(camera)
        metrics_dict = self.model.get_metrics_dict(model_outputs, batch, visible_regions)
        loss_dict = self.model.get_loss_dict(model_outputs, batch, metrics_dict, visible_regions)
        self.train()
        return model_outputs, loss_dict, metrics_dict

    @profiler.time_function
    def get_eval_image_metrics_and_images(self, step: int):
        """This function gets your evaluation loss dict. It needs to get the data
        from the DataManager and feed it to the model's forward function

        Args:
            step: current iteration step
        """
        self.eval()
        camera, batch = self.datamanager.next_eval_image(step)
        camera_indices = camera.metadata.get("indices", None)
        assert camera_indices is not None, "Camera indices must be provided in metadata"

        train_cameras = self.datamanager.train_cameras[camera_indices]
        train_depths: list[torch.Tensor] = []
        for cam in train_cameras:
            indx = cam.metadata.get("indices", None)
            train_depths.append(self.datamanager.cached_train[indx]["depth_image"])

        visible_regions = get_visible_regions(train_cameras, train_depths, camera)

        outputs = self.model.get_outputs_for_camera(camera)
        metrics_dict, images_dict = self.model.get_image_metrics_and_images(outputs, batch, visible_regions)
        assert "num_rays" not in metrics_dict
        metrics_dict["num_rays"] = (camera.height * camera.width * camera.size).item()
        self.train()
        return metrics_dict, images_dict

    @profiler.time_function
    def get_average_image_metrics(
        self,
        data_loader,
        image_prefix: str,
        step: Optional[int] = None,
        output_path: Optional[Path] = None,
        get_std: bool = False,
    ):
        """Iterate over all the images in the dataset and get the average.

        Args:
            data_loader: the data loader to iterate over
            image_prefix: prefix to use for the saved image filenames
            step: current training step
            output_path: optional path to save rendered images to
            get_std: Set True if you want to return std with the mean metric.

        Returns:
            metrics_dict: dictionary of metrics
        """
        self.eval()
        metrics_dict_list = []
        num_images = len(data_loader)
        if output_path is not None:
            output_path.mkdir(exist_ok=True, parents=True)
        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
            MofNCompleteColumn(),
            transient=True,
        ) as progress:
            task = progress.add_task("[green]Evaluating all images...", total=num_images)
            idx = 0
            for camera, batch in data_loader:
                # time this the following line
                inner_start = time()
                outputs = self.model.get_outputs_for_camera(camera=camera)
                height, width = camera.height, camera.width
                num_rays = height * width

                camera_indices = camera.metadata.get("indices", None)
                assert camera_indices is not None, "Camera indices must be provided in metadata"

                train_cameras = self.datamanager.train_cameras[camera_indices]
                train_depths: list[torch.Tensor] = []
                for cam in train_cameras:
                    indx = cam.metadata.get("indices", None)
                    train_depths.append(self.datamanager.cached_train[indx]["depth_image"])

                visible_regions = get_visible_regions(train_cameras, train_depths, camera)

                metrics_dict, image_dict = self.model.get_image_metrics_and_images(outputs, batch, visible_regions)
                if output_path is not None:
                    for key in image_dict.keys():
                        image = image_dict[key]  # [H, W, C] order
                        vutils.save_image(
                            image.permute(2, 0, 1).cpu(), output_path / f"{image_prefix}_{key}_{idx:04d}.png"
                        )

                assert "num_rays_per_sec" not in metrics_dict
                metrics_dict["num_rays_per_sec"] = (num_rays / (time() - inner_start)).item()
                fps_str = "fps"
                assert fps_str not in metrics_dict
                metrics_dict[fps_str] = (metrics_dict["num_rays_per_sec"] / (height * width)).item()
                metrics_dict_list.append(metrics_dict)
                progress.advance(task)
                idx = idx + 1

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
