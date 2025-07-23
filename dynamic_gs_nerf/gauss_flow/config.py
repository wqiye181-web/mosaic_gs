from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.plugins.types import MethodSpecification
from nerfstudio.engine.optimizers import AdamOptimizerConfig
from nerfstudio.engine.schedulers import ExponentialDecaySchedulerConfig
from nerfstudio.configs.base_config import ViewerConfig

from gauss_flow.pipeline import CustomPipelineConfig, VanillaPipelineConfig
from gauss_flow.data_manager import ImageTimeDatamanager, ImageTimeDatamanagerConfig, FullImageDatamanagerConfig
from gauss_flow.data_parser import DynamicGSParserConfig
from gauss_flow.model import GaussFlowModelConfig, SplatfactoModelConfig

from gauss_flow.initialization.raft_initialization import RaftInitializationConfig, CV2InitializationConfig, CoTrackerInitializationConfig

steps_per_eval_image = 100
steps_per_eval_batch = 0
steps_per_save = 15_000
steps_per_eval_all_images = 5_000
max_num_iterations = 30_000   
save_only_latest_checkpoint = False
start_paused = False
vis="viewer+tensorboard"

gs_optimizers = {
    "means": {
        "optimizer": AdamOptimizerConfig(lr=1.6e-4, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(
            lr_final=1.6e-6,
            max_steps=30000,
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
    "d_means": {
        "optimizer": AdamOptimizerConfig(lr=1e-4, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(
            lr_final=1.6e-6,
            max_steps=20000,
        ),
    },
    "d_features_dc": {
        "optimizer": AdamOptimizerConfig(lr=0.0025, eps=1e-15),
        "scheduler": None,
    },
    "d_features_rest": {
        "optimizer": AdamOptimizerConfig(lr=0.001 / 20, eps=1e-15),
        "scheduler": None,
    },
    "d_opacities": {
        "optimizer": AdamOptimizerConfig(lr=0.01, eps=1e-15),
        "scheduler": None,
    },
    "d_scales": {
        "optimizer": AdamOptimizerConfig(lr=0.005, eps=1e-15),
        "scheduler": None,
    },
    "d_quats": {"optimizer": AdamOptimizerConfig(lr=0.001, eps=1e-15), "scheduler": None},
    "seg_ids": {
        "optimizer": AdamOptimizerConfig(lr=0),
        "scheduler": None,
    },
    # "punished": {
    #     "optimizer": AdamOptimizerConfig(lr=0),
    #     "scheduler": None,
    # },
    "mean_deform": {
        "optimizer": AdamOptimizerConfig(lr=1e-4, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(
            lr_final=1e-6,
            max_steps=30000,
        ),
    },
    "quat_deform": {
        "optimizer": AdamOptimizerConfig(lr=1e-4, eps=1e-15),
        "scheduler": None,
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
    "camera_opt": {
        "optimizer": AdamOptimizerConfig(lr=1e-4, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(
            lr_final=5e-7, max_steps=30000, warmup_steps=1000, lr_pre_warmup=0
        ),
    },
    "bilateral_grid": {
        "optimizer": AdamOptimizerConfig(lr=2e-3, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(
            lr_final=1e-4, max_steps=30000, warmup_steps=1000, lr_pre_warmup=0
        ),
    },
}

default_gs_optimizers = {
    "means": {
        "optimizer": AdamOptimizerConfig(lr=1.6e-4, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(
            lr_final=1.6e-6,
            max_steps=30000,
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
    "d_means": {
        "optimizer": AdamOptimizerConfig(lr=1.6e-4, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(
            lr_final=1.6e-6,
            max_steps=30000,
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
    "seg_ids": {
        "optimizer": AdamOptimizerConfig(lr=0),
        "scheduler": None,
    },
    "mean_deform": {
        "optimizer": AdamOptimizerConfig(lr=1e-4, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(
            lr_final=1e-6,
            max_steps=30000,
        ),
    },
    "quat_deform": {
        "optimizer": AdamOptimizerConfig(lr=1e-4, eps=1e-15),
        "scheduler": None,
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
    "camera_opt": {
        "optimizer": AdamOptimizerConfig(lr=1e-4, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(
            lr_final=5e-7, max_steps=30000, warmup_steps=1000, lr_pre_warmup=0
        ),
    },
    "bilateral_grid": {
        "optimizer": AdamOptimizerConfig(lr=2e-3, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(
            lr_final=1e-4, max_steps=30000, warmup_steps=1000, lr_pre_warmup=0
        ),
    },
}

GaussFlow = MethodSpecification(
  config=TrainerConfig(
    method_name="gauss_flow",
    save_only_latest_checkpoint=save_only_latest_checkpoint,
    steps_per_eval_image=steps_per_eval_image,
    steps_per_eval_batch=steps_per_eval_batch,
    steps_per_save=steps_per_save,
    steps_per_eval_all_images=steps_per_eval_all_images,
    max_num_iterations=max_num_iterations,
    start_paused=start_paused,
    mixed_precision=False,
    pipeline=CustomPipelineConfig(
        model=GaussFlowModelConfig(),
        datamanager=ImageTimeDatamanagerConfig(
            dataparser=DynamicGSParserConfig(downscale_factor=1),
        ),
    ),
    optimizers=gs_optimizers,
    viewer=ViewerConfig(num_rays_per_chunk=1 << 15),
    vis="viewer+tensorboard",
  ),
  description="Custom description",
)

GF_NV_default = MethodSpecification(
  config=TrainerConfig(
    method_name="gf_nv_default",
    save_only_latest_checkpoint=save_only_latest_checkpoint,
    steps_per_eval_image=steps_per_eval_image,
    steps_per_eval_batch=steps_per_eval_batch,
    steps_per_save=steps_per_save,
    steps_per_eval_all_images=steps_per_eval_all_images,
    max_num_iterations=max_num_iterations,
    start_paused=start_paused,
    mixed_precision=False,
    pipeline=CustomPipelineConfig(
        model=GaussFlowModelConfig(is_default=True),
        datamanager=ImageTimeDatamanagerConfig(
            _target=ImageTimeDatamanager,
            dataparser=DynamicGSParserConfig(
                downscale_factor=1, 
                scale_factor=2.0,
            ),
        ),
    ),
    optimizers=default_gs_optimizers,
    viewer=ViewerConfig(num_rays_per_chunk=1 << 15),
    vis=vis,
  ),
  description="Custom description",
)

GF_NV_segmentation = MethodSpecification(
  config=TrainerConfig(
    method_name="gf_nv_segmentation",
    save_only_latest_checkpoint=save_only_latest_checkpoint,
    steps_per_eval_image=steps_per_eval_image,
    steps_per_eval_batch=steps_per_eval_batch,
    steps_per_save=steps_per_save,
    steps_per_eval_all_images=steps_per_eval_all_images,
    max_num_iterations=max_num_iterations,
    start_paused=start_paused,
    mixed_precision=False,
    pipeline=CustomPipelineConfig(
        model=GaussFlowModelConfig(is_default=False),
        datamanager=ImageTimeDatamanagerConfig(
            _target=ImageTimeDatamanager,
            dataparser=DynamicGSParserConfig(
                downscale_factor=1, 
                scale_factor=2.0,
            ),
        ),
    ),
    optimizers=gs_optimizers,
    viewer=ViewerConfig(num_rays_per_chunk=1 << 15),
    vis=vis,
  ),
  description="Custom description",
)


GaussFlowRos = MethodSpecification(
  config=TrainerConfig(
    method_name="gauss_flow_ros",
    save_only_latest_checkpoint=save_only_latest_checkpoint,
    steps_per_eval_image=steps_per_eval_image,
    steps_per_eval_batch=steps_per_eval_batch,
    steps_per_save=steps_per_save,
    steps_per_eval_all_images=steps_per_eval_all_images,
    max_num_iterations=max_num_iterations,
    start_paused=start_paused,
    mixed_precision=False,
    pipeline=CustomPipelineConfig(
        model=GaussFlowModelConfig(is_default=False),
        datamanager=ImageTimeDatamanagerConfig(
            _target=ImageTimeDatamanager,
            dataparser=DynamicGSParserConfig(
                initialization_config=RaftInitializationConfig(
                    depth_unit_scale_factor=1.0 / 1000,
                ),
                downscale_factor=1, 
                scale_factor=1.0,
                should_rotate_orientation=False,
            ),
        ),
    ),
    optimizers=gs_optimizers,
    viewer=ViewerConfig(num_rays_per_chunk=1 << 15),
    vis="viewer+tensorboard",
  ),
  description="Custom description",
)

GSplat_NV = MethodSpecification(
  config=TrainerConfig(
    method_name="gsplat_nv",
    save_only_latest_checkpoint=save_only_latest_checkpoint,
    steps_per_eval_image=steps_per_eval_image,
    steps_per_eval_batch=steps_per_eval_batch,
    steps_per_save=steps_per_save,
    steps_per_eval_all_images=steps_per_eval_all_images,
    max_num_iterations=max_num_iterations,
    start_paused=start_paused,
    mixed_precision=False,
    pipeline=VanillaPipelineConfig(
        model=SplatfactoModelConfig(),
        datamanager=FullImageDatamanagerConfig(
            dataparser=DynamicGSParserConfig(
                downscale_factor=1, 
                scale_factor=2.0,
            ),
        ),
    ),
    optimizers=gs_optimizers,
    viewer=ViewerConfig(num_rays_per_chunk=1 << 15),
    vis=vis,
  ),
  description="Custom description",
)

GSplat_ROS = MethodSpecification(
  config=TrainerConfig(
    method_name="gsplat_ros",
    save_only_latest_checkpoint=save_only_latest_checkpoint,
    steps_per_eval_image=steps_per_eval_image,
    steps_per_eval_batch=steps_per_eval_batch,
    steps_per_save=steps_per_save,
    steps_per_eval_all_images=steps_per_eval_all_images,
    max_num_iterations=max_num_iterations,
    start_paused=start_paused,
    mixed_precision=False,
    pipeline=VanillaPipelineConfig(
        model=SplatfactoModelConfig(),
        datamanager=FullImageDatamanagerConfig(
            dataparser=DynamicGSParserConfig(
                initialization_config=RaftInitializationConfig(
                    depth_unit_scale_factor=1.0 / 1000,
                ),
                downscale_factor=1, 
                scale_factor=1.0,
                should_rotate_orientation=False,
            ),
        ),
    ),
    optimizers=gs_optimizers,
    viewer=ViewerConfig(num_rays_per_chunk=1 << 15),
    vis=vis,
  ),
  description="Custom description",
)
