import typing
from dataclasses import dataclass, field
from typing import Literal, Optional, Type

import torch.distributed as dist
from torch.cuda.amp.grad_scaler import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP

from nerfstudio.data.datamanagers.base_datamanager import DataManager
from nerfstudio.models.base_model import Model
from nerfstudio.utils import profiler

from nerfstudio.pipelines.base_pipeline import VanillaPipeline, VanillaPipelineConfig, Pipeline
from nerfstudio.utils import profiler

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
