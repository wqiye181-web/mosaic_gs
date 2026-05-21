import random
import torch
import numpy as np
import os

from nerfstudio.plugins.types import MethodSpecification
from nerfstudio.engine.optimizers import AdamOptimizerConfig
from nerfstudio.engine.schedulers import ExponentialDecaySchedulerConfig
from nerfstudio.configs.base_config import ViewerConfig

from mosaic_gs.trainers.custom_trainer import CustomTrainerConfig
from mosaic_gs.trainers.sequential_trainer import SequantialTrainerConfig 

from mosaic_gs.pipelines.mosaic_pipeline import MosaicPipelineConfig
from mosaic_gs.pipelines.monocular_pipeline import MonocularPipelineConfig

from mosaic_gs.data_managers.sequential_data_manager import SequentialDatamanagerConfig

from mosaic_gs.data_parsers.dynamic_data_parser import DynamicGSParserConfig
from mosaic_gs.data_parsers.dynamic_data_parser_basic import DynamicGSParserBasicConfig

from mosaic_gs.initialization.raft_initialization import RaftInitializationConfig

from mosaic_gs.models.gauss_flow import GaussFlowModelConfig
from mosaic_gs.models.gsplat import GSplatModelConfig
from mosaic_gs.models.mosaic_gs import MosaicModelConfig


steps_per_eval_image = 500
steps_per_eval_batch = 0
steps_per_eval_all_images = 5000
max_num_iterations = 20_000   
steps_per_save = max_num_iterations
save_only_latest_checkpoint = True
start_paused = False
vis="viewer+tensorboard"
quit_on_train_completion=True

viewer_config = ViewerConfig(
    num_rays_per_chunk=1 << 15,
    quit_on_train_completion=quit_on_train_completion
)

def set_global_seed(seed=42):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

set_global_seed(42) 

gs_optimizers = {
    "means": {
        "optimizer": AdamOptimizerConfig(lr=1.6e-4, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(
            lr_final=1.6e-6,
            max_steps=max_num_iterations,
        ),
    },
    "features_dc": {
        "optimizer": AdamOptimizerConfig(lr=0.0025, eps=1e-15),
        "scheduler": None,
    },
    "features_rest": {
        "optimizer": AdamOptimizerConfig(lr=0.0025 / 20, eps=1e-15),
        "scheduler": None,
    },
    "opacities": {
        "optimizer": AdamOptimizerConfig(lr=0.05, eps=1e-15),
        "scheduler": None,
    },
    "scales": {
        "optimizer": AdamOptimizerConfig(lr=0.005, eps=1e-15),
        "scheduler": None,
    },
    "quats": {"optimizer": AdamOptimizerConfig(lr=0.001, eps=1e-15), "scheduler": None},
    "camera_opt": {
        "optimizer": AdamOptimizerConfig(lr=1e-4, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(
            lr_final=5e-7, max_steps=max_num_iterations, warmup_steps=1000 * 30_000 / max_num_iterations, lr_pre_warmup=0
        ),
    },
    "bilateral_grid": {
        "optimizer": AdamOptimizerConfig(lr=2e-3, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(
            lr_final=1e-4, max_steps=max_num_iterations, warmup_steps=1000 * 30_000 / max_num_iterations, lr_pre_warmup=0
        ),
    },
}

gauss_flow_optimizers = {
    "mean_deform": {
        "optimizer": AdamOptimizerConfig(lr=5e-6, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(
            lr_final=5e-8,
            max_steps=max_num_iterations,
        ),
    },
    "quat_deform": {
        "optimizer": AdamOptimizerConfig(lr=1e-6, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(
            lr_final=1e-8,
            max_steps=max_num_iterations,
        ),
    },
    "color_deform": {
        "optimizer": AdamOptimizerConfig(lr=7.5e-5, eps=1e-15),
        "scheduler": None,
    },
    "lambda_s": {
        "optimizer": AdamOptimizerConfig(lr=5e-5, eps=1e-15),
        "scheduler": None,
    },
    "lambda_b": {
        "optimizer": AdamOptimizerConfig(lr=5e-5, eps=1e-15),
        "scheduler": None,
    },
    
}

deformation_optimizers = {
    "mean_deform": {
        "optimizer": AdamOptimizerConfig(lr=5e-6, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(
            lr_final=5e-8,
            max_steps=max_num_iterations,
        ),
    },
    "quat_deform": {
        "optimizer": AdamOptimizerConfig(lr=1e-6, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(
            lr_final=1e-8,
            max_steps=max_num_iterations,
        ),
    },
    "color_deform": {
        "optimizer": AdamOptimizerConfig(lr=1e-4, eps=1e-15),
        "scheduler": None,
    },
    "lambda_s": {
        "optimizer": AdamOptimizerConfig(lr=1e-4, eps=1e-15),
        "scheduler": None,
    },
    "lambda_b": {
        "optimizer": AdamOptimizerConfig(lr=1e-4, eps=1e-15),
        "scheduler": None,
    },
}

deformation_optimizers_with_suffix = {f"d_{name}": param for name, param in deformation_optimizers.items()}

dynamic_optimizers = {
    "d_means": {
        "optimizer": AdamOptimizerConfig(lr=1.6e-4, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(
            lr_final=1.6e-6,
            max_steps=max_num_iterations,
        ),
    },
    "d_features_dc": {
        "optimizer": AdamOptimizerConfig(lr=0.0025, eps=1e-15),
        "scheduler": None,
    },
    "d_features_rest": {
        "optimizer": AdamOptimizerConfig(lr=0.0025 / 20, eps=1e-15),
        "scheduler": None,
    },
    "d_opacities": {
        "optimizer": AdamOptimizerConfig(lr=0.05, eps=1e-15),
        "scheduler": None,
    },
    "d_scales": {
        "optimizer": AdamOptimizerConfig(lr=0.005, eps=1e-15),
        "scheduler": None,
    },
    "d_quats": {"optimizer": AdamOptimizerConfig(lr=0.001, eps=1e-15), "scheduler": None},
    "d_seg_ids": {
        "optimizer": AdamOptimizerConfig(lr=0),
        "scheduler": None,
    },
}


GSplat_NV = MethodSpecification(
  config=SequantialTrainerConfig(
    method_name="gsplat_nv",
    save_only_latest_checkpoint=save_only_latest_checkpoint,
    steps_per_eval_image=steps_per_eval_image,
    steps_per_eval_batch=steps_per_eval_batch,
    steps_per_save=steps_per_save,
    steps_per_eval_all_images=steps_per_eval_all_images,
    max_num_iterations=max_num_iterations,
    start_paused=start_paused,
    mixed_precision=False,
    pipeline=MonocularPipelineConfig(
        model=GSplatModelConfig(),
        datamanager=SequentialDatamanagerConfig(
            dataparser=DynamicGSParserBasicConfig(
                downscale_factor=2, 
            ),
        ),
    ),
    optimizers=gs_optimizers,
    viewer=viewer_config,
    vis=vis,
  ),
  description="Vanilla Gaussian Splatting with NVIDIA dataset",
)

GaussFlow_NV = MethodSpecification(
  config=SequantialTrainerConfig(
    method_name="gauss_flow_nv",
    save_only_latest_checkpoint=save_only_latest_checkpoint,
    steps_per_eval_image=steps_per_eval_image,
    steps_per_eval_batch=steps_per_eval_batch,
    steps_per_save=30_000,
    steps_per_eval_all_images=steps_per_eval_all_images,
    max_num_iterations=30_000,
    start_paused=start_paused,
    mixed_precision=False,
    pipeline=MonocularPipelineConfig(
        model=GaussFlowModelConfig(),
        datamanager=SequentialDatamanagerConfig(
            dataparser=DynamicGSParserBasicConfig(
                downscale_factor=2, 
            ),
        ),
    ),
    optimizers=dict({**gs_optimizers, **gauss_flow_optimizers}),
    viewer=viewer_config,
    vis=vis,
  ),
  description="Dynamic Gaussian Flow with NVIDIA dataset",
)

Mosaic_GS_NV = MethodSpecification(
  config=SequantialTrainerConfig(
    method_name="mosaic_gs_nv",
    save_only_latest_checkpoint=save_only_latest_checkpoint,
    steps_per_eval_image=steps_per_eval_image,
    steps_per_eval_batch=steps_per_eval_batch,
    steps_per_save=steps_per_save,
    steps_per_eval_all_images=steps_per_eval_all_images,
    max_num_iterations=max_num_iterations,
    start_paused=start_paused,
    mixed_precision=False,
    pipeline=MosaicPipelineConfig(
        model=MosaicModelConfig(),
        datamanager=SequentialDatamanagerConfig(
            dataparser=DynamicGSParserConfig(
                initializationcfg=RaftInitializationConfig(),
                downscale_factor=2, 
            ),
        ),
    ),
    optimizers=dict({**gs_optimizers, **deformation_optimizers_with_suffix, **dynamic_optimizers}),
    viewer=viewer_config,
    vis=vis,
  ),
  description="MoSca with NVIDIA dataset",
)

GSplat_ROS = MethodSpecification(
  config=CustomTrainerConfig(
    method_name="gsplat_ros",
    save_only_latest_checkpoint=save_only_latest_checkpoint,
    steps_per_eval_image=steps_per_eval_image,
    steps_per_eval_batch=steps_per_eval_batch,
    steps_per_save=steps_per_save,
    steps_per_eval_all_images=steps_per_eval_all_images,
    max_num_iterations=max_num_iterations,
    start_paused=start_paused,
    mixed_precision=False,
    pipeline=MonocularPipelineConfig(
        model=GSplatModelConfig(),
        datamanager=SequentialDatamanagerConfig(
            dataparser=DynamicGSParserBasicConfig(
                downscale_factor=1, 
                should_rotate_orientation=False,
            ),
        ),
    ),
    optimizers=gs_optimizers,
    viewer=viewer_config,
    vis=vis,
  ),
  description="Vanilla Gaussian Splatting with ROS-based dataset",
)

GaussFlow_ROS = MethodSpecification(
  config=CustomTrainerConfig(
    method_name="gauss_flow_ros",
    save_only_latest_checkpoint=save_only_latest_checkpoint,
    steps_per_eval_image=steps_per_eval_image,
    steps_per_eval_batch=steps_per_eval_batch,
    steps_per_save=steps_per_save,
    steps_per_eval_all_images=steps_per_eval_all_images,
    max_num_iterations=max_num_iterations,
    start_paused=start_paused,
    mixed_precision=False,
    pipeline=MonocularPipelineConfig(
        model=GaussFlowModelConfig(),
        datamanager=SequentialDatamanagerConfig(
            dataparser=DynamicGSParserBasicConfig(
                downscale_factor=2, 
                should_rotate_orientation=False,
            ),
        ),
    ),
    optimizers=dict({**gs_optimizers, **deformation_optimizers}),
    viewer=viewer_config,
    vis=vis,
  ),
  description="Dynamic Gaussian Flow with ROS-based dataset",
)

Mosaic_GS_ROS = MethodSpecification(
  config=CustomTrainerConfig(
    method_name="mosaic_gs_ros",
    save_only_latest_checkpoint=save_only_latest_checkpoint,
    steps_per_eval_image=steps_per_eval_image,
    steps_per_eval_batch=steps_per_eval_batch,
    steps_per_save=steps_per_save,
    steps_per_eval_all_images=steps_per_eval_all_images,
    max_num_iterations=max_num_iterations,
    start_paused=start_paused,
    mixed_precision=False,
    pipeline=MosaicPipelineConfig(
        model=MosaicModelConfig(),
        datamanager=SequentialDatamanagerConfig(
            dataparser=DynamicGSParserConfig(
                initializationcfg=RaftInitializationConfig(
                    # depth_unit_scale_factor=1.0 / 1000,
                ),
                downscale_factor=1, 
                should_rotate_orientation=False,
            ),
        ),
    ),
    optimizers=dict({**gs_optimizers, **deformation_optimizers, **dynamic_optimizers}),
    viewer=viewer_config,
    vis=vis,
  ),
  description="Mosaic Gaussian Splatting with ROS-based dataset",
)
