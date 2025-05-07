import json
import math
import os
import time
from collections import defaultdict
from typing import Dict, Tuple
from pathlib import Path

import cv2
import imageio
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
import roma
import tyro
import yaml
from fused_ssim import fused_ssim
from torch import Tensor
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure, MultiScaleStructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from typing_extensions import assert_never

from gsplat.compression import PngCompression
from gsplat.distributed import cli
from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy, MCMCStrategy

from utils.datasets.dynamic_parser import Dataset, Parser
from utils.datasets.traj import (
    generate_ellipse_path_z,
    generate_interpolated_path,
    generate_spiral_path,
)
from utils.utils import knn, rgb_to_sh, set_random_seed
from utils.optim_config import Config
from utils.time_viewer import TimeViewer, CameraState
from gauss_flow.dual_deform_model import get_polyfourier_fitting_deformation, get_dddm_params
from sklearn.neighbors import NearestNeighbors

def normalize_depths(depth: torch.Tensor, gt_depth: torch.Tensor):
    min_gt = gt_depth.min()
    max_gt = gt_depth.max()

    # Normalize both predicted depth and ground truth depth
    normalized_pred = (depth - min_gt) / (max_gt - min_gt)
    normalized_gt = (gt_depth - min_gt) / (max_gt - min_gt)

    return normalized_pred, normalized_gt

def visualize_depth_maps(depth_map: np.ndarray, gt_depth_map: np.ndarray):
    depth_dir = Path("results/depth")
    depth_dir.mkdir(parents=True, exist_ok=True)

    depth_vis = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
    depth_vis = depth_vis.astype(np.uint8)
    depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_PLASMA)
    
    gt_depth_vis = cv2.normalize(gt_depth_map, None, 0, 255, cv2.NORM_MINMAX)
    gt_depth_vis = gt_depth_vis.astype(np.uint8)
    gt_depth_colored = cv2.applyColorMap(gt_depth_vis, cv2.COLORMAP_PLASMA)

    cv2.imwrite(depth_dir / "depth.png", depth_colored)
    cv2.imwrite(depth_dir / "gt_depth.png", gt_depth_colored)


def create_splats_with_optimizers(
    parser: Parser,
    init_type: str = "sfm",
    init_num_pts: int = 100_000,
    init_extent: float = 3.0,
    init_opacity: float = 0.1,
    init_scale: float = 1.0,
    scene_scale: float = 1.0,
    sh_degree: int = 3,
    batch_size: int = 1,
    device: str = "cuda",
    world_rank: int = 0,
    world_size: int = 1,
) -> Tuple[torch.nn.ParameterDict, Dict[str, torch.optim.Optimizer]]:
    if init_type == "sfm":
        points = torch.from_numpy(parser.points).float()
        # rgbs = torch.from_numpy(parser.points_rgb / 255.0).float()
        rgbs = torch.rand((len(points), 3))
    elif init_type == "random":
        points = init_extent * scene_scale * (torch.rand((init_num_pts, 3)) * 2 - 1)
        rgbs = torch.rand((init_num_pts, 3))
    else:
        raise ValueError("Please specify a correct init_type: sfm or random")

    # Initialize the GS size to be the average dist of the 3 nearest neighbors
    dist2_avg = (knn(points, 4)[:, 1:] ** 2).mean(dim=-1)  # [N,]
    dist_avg = torch.sqrt(dist2_avg)
    # scales = torch.log(dist_avg * init_scale).unsqueeze(-1)  # [N, 1]
    scales = torch.log(dist_avg * init_scale).unsqueeze(-1).repeat(1, 3)

    # Distribute the GSs to different ranks (also works for single rank)
    points = points[world_rank::world_size]
    rgbs = rgbs[world_rank::world_size]
    scales = scales[world_rank::world_size]

    N = points.shape[0]
    quats = torch.rand((N, 4))  # [N, 4]
    opacities = torch.logit(torch.full((N,), init_opacity))  # [N,]

    params = [
        # name, value, lr
        ("means", torch.nn.Parameter(points), 1.6e-4, 0),
        ("scales", torch.nn.Parameter(scales), 5e-3, 0),
        ("quats", torch.nn.Parameter(quats), 2e-3, 0),
        ("opacities", torch.nn.Parameter(opacities), 5e-2, 0),
    ]

    # color is SH coefficients.
    colors = torch.zeros((N, (sh_degree + 1) ** 2, 3))  # [N, K, 3]
    colors[:, 0, :] = rgb_to_sh(rgbs)
    params.append(("sh0", torch.nn.Parameter(colors[:, :1, :]), 2.5e-3, 0))
    params.append(("shN", torch.nn.Parameter(colors[:, 1:, :]), 1.25e-4, 0))

    ddm_params = get_dddm_params(
        num_points=N,
        sh_degree=sh_degree,
    )

    params.extend(ddm_params)

    splats = torch.nn.ParameterDict({n: v for n, v, _, _ in params}).to(device)
    # Scale learning rate based on batch size, reference:
    # https://www.cs.princeton.edu/~smalladi/blog/2024/01/22/SDEs-ScalingRules/
    # Note that this would not make the training exactly equivalent, see
    # https://arxiv.org/pdf/2402.18824v1
    # BS = batch_size * world_size
    optimizers = {
        name: torch.optim.Adam(
            [{"params": splats[name], "lr": lr, "name": name, "weight_decay": decay}],
            eps=1e-15,
            # TODO: check betas logic when BS is larger than 10 betas[0] will be zero.
            # betas=(1 - BS * (1 - 0.9), 1 - BS * (1 - 0.999)),
        )
        for name, _, lr, decay in params
    }
    return splats, optimizers

T_origin_cam_1 = np.array([[0.0075669399992223775, -0.8622642531908509, 0.5064021120495771, -0.10888508706140533],
                            [-0.9991131122325053, -0.027496361847876103, -0.03188948181152849, 0.04128046529792671],
                            [0.04142137593230472, -0.5057116844154926, -0.8617075848926475, 0.3671096225108125],
                            [0.0, 0.0, 0.0, 1.0]])
T_origin_cam_2 = np.array([[-0.9999440125148735, -0.010517000786099987, 0.0011681310135393612, 0.114427991488931],
                            [-0.009479051715092569, 0.841209242924175, -0.5406266338218129, 0.19848493946374854],
                            [0.004703128127351303, -0.5406074382705002, -0.8412618369285532, 0.36245716317098636],
                            [0.0, 0.0, 0.0, 1.0]])
T_origin_cam_3 = np.array([[-0.034666515092594226, 0.8591262226400788, -0.5105882551561873, 0.2919138355990748],
                            [0.9976076017538381, -0.0008279158114980703, -0.06912588139281654, 0.005529247557228796],
                            [-0.059810581457297764, -0.5117630781206511, -0.8570421496158571, 0.3827483216661754],
                            [0.0, 0.0, 0.0, 1.0]])

T_origin = {0: T_origin_cam_1, 1: T_origin_cam_2, 2: T_origin_cam_3}

def get_cameras(camera_dir: str):
    camera_paths = [path for path in Path(camera_dir).glob("*00001.json")]
    cameras: list[tuple[np.ndarray, np.ndarray]] = []
    for cam_num, path in enumerate(camera_paths):
        with open(path) as file:
            camera_info = json.load(file)

        fx = camera_info["focal_length"]
        fy = fx * camera_info["pixel_aspect_ratio"]
        cx, cy = camera_info["principal_point"]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

        # rot = np.array(camera_info["orientation"])
        # trans = np.array(camera_info["position"]).reshape(3, 1) 

        # bottom = np.array([0, 0, 0, 1]).reshape(1, 4)
        # w2c = np.concatenate([np.concatenate([rot, -rot @ trans], axis=1), bottom], axis=0)
        c2w = np.copy(T_origin[cam_num])
        c2w[:3, 3] *= 1000
        # w2c[:3, 3] *= 10
        # cameras.append((K, np.linalg.inv(w2c)))
        # c2w = np.concatenate([np.concatenate([rot, trans], axis=1), bottom], axis=0)
        cameras.append((K, c2w))
    return cameras

class Runner:
    """Engine for training and testing."""

    def __init__(
        self, local_rank: int, world_rank, world_size: int, cfg: Config
    ) -> None:
        set_random_seed(42)

        self.cfg = cfg
        self.world_rank = world_rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.device = f"cuda:{local_rank}"

        # Where to dump results.
        os.makedirs(cfg.result_dir, exist_ok=True)

        # Setup output directories.
        self.ckpt_dir = f"{cfg.result_dir}/ckpts"
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.stats_dir = f"{cfg.result_dir}/stats"
        os.makedirs(self.stats_dir, exist_ok=True)
        self.render_dir = f"{cfg.result_dir}/renders"
        os.makedirs(self.render_dir, exist_ok=True)

        # Load data: Training data should contain initial points and colors.
        self.parser = Parser(
            data_dir=cfg.data_dir,
            factor=cfg.data_factor,
        )
        self.trainset = Dataset(
            self.parser,
            split="train",
        )
        self.valset = Dataset(self.parser, split="val")
        self.scene_scale = self.parser.scene_scale * 1.1 * cfg.global_scale
        print("Scene scale:", self.scene_scale)

        # Model
        self.splats, self.optimizers = create_splats_with_optimizers(
            self.parser,
            init_type=cfg.init_type,
            init_num_pts=cfg.init_num_pts,
            init_extent=cfg.init_extent,
            init_opacity=cfg.init_opa,
            init_scale=cfg.init_scale,
            scene_scale=self.scene_scale,
            sh_degree=cfg.sh_degree,
            batch_size=cfg.batch_size,
            device=self.device,
            world_rank=world_rank,
            world_size=world_size,
        )
        print("Model initialized. Number of GS:", len(self.splats["means"]))

        # Densification Strategy
        # self.cfg.strategy.check_sanity(self.splats, self.optimizers)
        self._knn = NearestNeighbors(n_neighbors=20, algorithm='auto', metric="euclidean")  # +1 to include self
        self._knn_indices: np.ndarray | None = None
        self._knn_weights: np.ndarray | None = None

        if isinstance(self.cfg.strategy, DefaultStrategy):
            self.strategy_state = self.cfg.strategy.initialize_state(
                scene_scale=self.scene_scale
            )
        elif isinstance(self.cfg.strategy, MCMCStrategy):
            self.strategy_state = self.cfg.strategy.initialize_state()
        else:
            assert_never(self.cfg.strategy)

        # Compression Strategy
        self.compression_method = None
        if cfg.compression is not None:
            if cfg.compression == "png":
                self.compression_method = PngCompression()
            else:
                raise ValueError(f"Unknown compression strategy: {cfg.compression}")

        # Losses & Metrics.
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)
        self.ms_ssim = MultiScaleStructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)

        if cfg.lpips_net == "alex":
            # self.lpips = LearnedPerceptualImagePatchSimilarity(
            #     net_type="alex", normalize=True
            # ).to(self.device)
            pass
        elif cfg.lpips_net == "vgg":
            # The 3DGS official repo uses lpips vgg, which is equivalent with the following:
            # self.lpips = LearnedPerceptualImagePatchSimilarity(
            #     net_type="vgg", normalize=False
            # ).to(self.device)
            pass
        else:
            raise ValueError(f"Unknown LPIPS network: {cfg.lpips_net}")

        # Viewer
        if not self.cfg.disable_viewer:
            self.viewer = TimeViewer(
                port=cfg.port,
                render_fn=self._viewer_render_fn,
                mode="training",
                cameras=get_cameras(cfg.data_dir + "/camera"),
            )

    def rasterize_splats(
        self,
        camtoworlds: Tensor,
        Ks: Tensor,
        width: int,
        height: int,
        time_t: float,
        densification_end: bool = False,
        **kwargs,
    ) -> Tuple[Tensor, Tensor, Dict]:
        scales = torch.exp(self.splats["scales"])  # [N, 3]
        opacities = torch.sigmoid(self.splats["opacities"])  # [N,]
        colors = torch.cat([self.splats["sh0"], self.splats["shN"]], 1)

        eps = 0.1 / self.parser.time_max 
        eps_time_t = time_t + eps if time_t < 1 else time_t - eps

        # DDDM
        means_diff = self._get_position_flow(time_t)  # [N, 3]
        quats_diff = self._get_rotation_flow(time_t)  # [N, 4]
        colors_diff = self._get_color_flow(time_t)  # [N, K, 3]

        t2_means_diff = self._get_position_flow(eps_time_t)
        t2_quats_diff = self._get_rotation_flow(eps_time_t)     
        t2_color_diff = self._get_color_flow(eps_time_t)

        # additional_loss = F.mse_loss(means_diff, t2_means_diff) + F.mse_loss(colors_diff, t2_color_diff)
        additional_loss = F.mse_loss(means_diff, t2_means_diff) + F.mse_loss(quats_diff, t2_quats_diff) + F.mse_loss(colors_diff, t2_color_diff)
        if densification_end:           
            mean_dist = self._knn_weights * torch.norm(means_diff[self._knn_indices] - means_diff.unsqueeze(1), dim=-1)  # [N, K]
            quat_dist = self._knn_weights * torch.norm(quats_diff[self._knn_indices] - quats_diff.unsqueeze(1), dim=-1)   # [N, K]
            colors_dist = self._knn_weights * torch.norm(colors_diff[self._knn_indices] - colors_diff.unsqueeze(1), dim=-1)   # [N, K]
 
            # additional_loss = additional_loss + torch.sum(mean_dist, dim=-1).mean() + torch.sum(colors_dist, dim=-1).mean()
            additional_loss = additional_loss + torch.sum(mean_dist, dim=-1).mean() + torch.sum(quat_dist, dim=-1).mean() + torch.sum(colors_dist, dim=-1).mean()
            
        render_colors, render_alphas, info = rasterization(
            means=self.splats["means"] + means_diff,
            # quats=torch.Tensor([1, 0, 0, 0]).repeat(len(self.splats["means"]), 1).to(self.device),
            # scales=scales.repeat(1, 3),
            quats=self.splats["quats"] + quats_diff,
            scales=scales,
            opacities=opacities,
            colors=colors + colors_diff.view(*colors.shape),
            viewmats=torch.linalg.inv(camtoworlds),  # [C, 4, 4]
            Ks=Ks,  # [C, 3, 3]
            width=width,
            height=height,
            packed=self.cfg.packed,
            absgrad=(
                self.cfg.strategy.absgrad
                if isinstance(self.cfg.strategy, DefaultStrategy)
                else False
            ),
            sparse_grad=self.cfg.sparse_grad,
            rasterize_mode="classic",
            distributed=self.world_size > 1,
            camera_model=self.cfg.camera_model,
            **kwargs,
        )
        return render_colors, render_alphas, info, additional_loss
    
    def _get_position_flow(self, time_t: float):
        return self._get_polyfourier_fitting("mean_deform", time_t)
    
    def _get_rotation_flow(self, time_t: float):
        return self._get_polyfourier_fitting("quat_deform", time_t)
    
    def _get_color_flow(self, time_t: float):
        return self._get_polyfourier_fitting("color_deform", time_t)

    def _get_polyfourier_fitting(self, param_name: str, time_t: float):
        return get_polyfourier_fitting_deformation(
            self.splats[param_name], self.splats["lambda_s"], self.splats["lambda_b"], time_t, self.device
        )

    def train(self):
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank

        # Dump cfg.
        if world_rank == 0:
            with open(f"{cfg.result_dir}/cfg.yml", "w") as f:
                yaml.dump(vars(cfg), f)

        max_steps = cfg.max_steps
        init_step = 0

        schedulers = [
            # means has a learning rate schedule, that end at 0.01 of the initial value
            torch.optim.lr_scheduler.ExponentialLR(
                self.optimizers["means"], gamma=0.01 ** (1 / max_steps)
            ),       
            torch.optim.lr_scheduler.ExponentialLR(
                self.optimizers["mean_deform"], gamma=0.01 ** (1 / max_steps)
            ),
        ]

        trainloader = torch.utils.data.DataLoader(
            self.trainset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=8,
            persistent_workers=True,
            pin_memory=True,
        )
        trainloader_iter = iter(trainloader)

        # Training loop.
        global_tic = time.time()
        pbar = tqdm.tqdm(range(init_step, max_steps))
        for step in pbar:
            if not cfg.disable_viewer:
                while self.viewer.state.status == "paused":
                    # Update the scene.
                    self.viewer.update(step, 0)
                    time.sleep(0.01)
                self.viewer.lock.acquire()
                tic = time.time()

            try:
                data = next(trainloader_iter)
            except StopIteration:
                trainloader_iter = iter(trainloader)
                data = next(trainloader_iter)

            camtoworlds = data["camtoworld"].to(device)  # [1, 4, 4]
            Ks = data["K"].to(device)  # [1, 3, 3]
            pixels = data["image"].to(device) / 255.0  # [1, H, W, 3]
            num_train_rays_per_step = (
                pixels.shape[0] * pixels.shape[1] * pixels.shape[2]
            )
            height, width = pixels.shape[1:3]
            time_t = data["time"][0] 

            # sh schedule
            sh_degree_to_use = min(step // cfg.sh_degree_interval, cfg.sh_degree)

            # forward
            renders, alphas, info, add_losses = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                time_t=time_t,
                densification_end=step>cfg.strategy.refine_stop_iter,
                sh_degree=sh_degree_to_use,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                render_mode="RGB+D",
            )
            if renders.shape[-1] == 4:
                colors, depths = renders[..., 0:3], renders[..., 3:4]
            else:
                colors, depths = renders, None

            self.cfg.strategy.step_pre_backward(
                params=self.splats,
                optimizers=self.optimizers,
                state=self.strategy_state,
                step=step,
                info=info,
            )

            # loss
            l1loss = F.l1_loss(colors, pixels)
            ssimloss = 1.0 - fused_ssim(
                colors.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2), padding="valid"
            )
            if data.get("depth") is not None:
                gt_depths = data["depth"].to(device)
                norm_depths, norm_gt_depths = normalize_depths(depths, gt_depths)
                l1depth = F.l1_loss(norm_depths, norm_gt_depths)
                loss = l1loss * (1 - self.cfg.depth_lambda) + l1depth * self.cfg.depth_lambda + 0.005 * add_losses
            else:
                loss = l1loss * (1 - self.cfg.ssim_lambda) + ssimloss * self.cfg.ssim_lambda + 0.005 * add_losses

            loss.backward()
            if data.get("depth") is not None:
                visualize_depth_maps(depths[0].detach().cpu().numpy(), gt_depths[0].detach().cpu().numpy())

            if step == cfg.strategy.refine_stop_iter:
                theta_w = 100_000
                means = self.splats["means"].detach().cpu().numpy()
                self._knn.fit(means)
                knn_distances, self._knn_indices = self._knn.kneighbors(means) 
                self._knn_indices = torch.from_numpy(self._knn_indices[:, 1:].astype(np.int32)).to(self.device)
                knn_distances = torch.from_numpy(knn_distances[:, 1:].astype(np.float32)).to(self.device)

                self._knn_weights = torch.exp(-theta_w*torch.pow(knn_distances, 2))
                self._knn_weights /= self._knn_weights.sum(dim=-1, keepdim=True) + 1e-8

            desc = f"loss={loss.item():.3f}| " f"add loss={add_losses:.4f}| "
            pbar.set_description(desc)

            # save checkpoint before updating the model
            if step in [i - 1 for i in cfg.save_steps] or step == max_steps - 1:
                mem = torch.cuda.max_memory_allocated() / 1024**3
                stats = {
                    "mem": mem,
                    "ellipse_time": time.time() - global_tic,
                    "num_GS": len(self.splats["means"]),
                }
                print("Step: ", step, stats)
                with open(
                    f"{self.stats_dir}/train_step{step:04d}_rank{self.world_rank}.json",
                    "w",
                ) as f:
                    json.dump(stats, f)
                data = {"step": step, "splats": self.splats.state_dict()}
                torch.save(
                    data, f"{self.ckpt_dir}/ckpt_{step}_rank{self.world_rank}.pt"
                )

            # optimize
            for optimizer in self.optimizers.values():
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers:
                scheduler.step()

            # Run post-backward steps after backward and optimizer
            if isinstance(self.cfg.strategy, DefaultStrategy):
                self.cfg.strategy.step_post_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                    packed=cfg.packed,
                )
            elif isinstance(self.cfg.strategy, MCMCStrategy):
                self.cfg.strategy.step_post_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                    lr=schedulers[0].get_last_lr()[0],
                )
            else:
                assert_never(self.cfg.strategy)

            # eval the full set
            if step in [i - 1 for i in cfg.eval_steps]:
                self.eval(step)
                # self.render_traj(step)

            # run compression
            if cfg.compression is not None and step in [i - 1 for i in cfg.eval_steps]:
                self.run_compression(step=step)

            if not cfg.disable_viewer:
                self.viewer.lock.release()
                num_train_steps_per_sec = 1.0 / (time.time() - tic)
                num_train_rays_per_sec = (
                    num_train_rays_per_step * num_train_steps_per_sec
                )
                # Update the viewer state.
                self.viewer.state.num_train_rays_per_sec = num_train_rays_per_sec
                # Update the scene.
                self.viewer.update(step, num_train_rays_per_step)
                # self.viewer.state.status = "paused"

    @torch.no_grad()
    def eval(self, step: int, stage: str = "val"):
        """Entry for evaluation."""
        print("Running evaluation...")
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank

        valloader = torch.utils.data.DataLoader(
            self.valset, batch_size=1, shuffle=False, num_workers=1
        )
        ellipse_time = 0
        metrics = defaultdict(list)
        for i, data in enumerate(valloader):
            camtoworlds = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            pixels = data["image"].to(device) / 255.0
            height, width = pixels.shape[1:3]

            torch.cuda.synchronize()
            tic = time.time()
            colors, _, _, _ = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                time_t=data["time"][0],
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
            )  # [1, H, W, 3]
            torch.cuda.synchronize()
            ellipse_time += time.time() - tic

            colors = torch.clamp(colors, 0.0, 1.0)
            canvas_list = [pixels, colors]

            if world_rank == 0:
                # write images
                canvas = torch.cat(canvas_list, dim=2).squeeze(0).cpu().numpy()
                canvas = (canvas * 255).astype(np.uint8)
                imageio.imwrite(
                    f"{self.render_dir}/{stage}_step{step}_{i:04d}.png",
                    canvas,
                )

                pixels_p = pixels.permute(0, 3, 1, 2)  # [1, 3, H, W]
                colors_p = colors.permute(0, 3, 1, 2)  # [1, 3, H, W]
                metrics["psnr"].append(self.psnr(colors_p, pixels_p))
                metrics["ssim"].append(self.ssim(colors_p, pixels_p))
                metrics["m-ssim"].append(self.ms_ssim(colors_p, pixels_p))
                # metrics["lpips"].append(self.lpips(colors_p, pixels_p))
                
        if world_rank == 0:
            ellipse_time /= len(valloader)

            stats = {k: torch.stack(v).mean().item() for k, v in metrics.items()}
            stats.update(
                {
                    "ellipse_time": ellipse_time,
                    "num_GS": len(self.splats["means"]),
                }
            )
            print(
                f"PSNR: {stats['psnr']:.3f}, M-SSIM: {stats['m-ssim']:.4f}, SSIM: {stats['ssim']:.4f} "
                f"Time: {stats['ellipse_time']:.3f}s/image "
                f"Number of GS: {stats['num_GS']}"
            )
            # save stats as json
            with open(f"{self.stats_dir}/{stage}_step{step:04d}.json", "w") as f:
                json.dump(stats, f)

    @torch.no_grad()
    def render_traj(self, step: int):
        """Entry for trajectory rendering."""
        if self.cfg.disable_video:
            return
        print("Running trajectory rendering...")
        cfg = self.cfg
        device = self.device

        camtoworlds_all = self.parser.get_all_cam2worlds()
        if cfg.render_traj_path == "interp":
            camtoworlds_all = generate_interpolated_path(
                camtoworlds_all, 1
            )  # [N, 3, 4]
        elif cfg.render_traj_path == "ellipse":
            height = camtoworlds_all[:, 2, 3].mean()
            camtoworlds_all = generate_ellipse_path_z(
                camtoworlds_all, height=height
            )  # [N, 3, 4]
        elif cfg.render_traj_path == "spiral":
            camtoworlds_all = generate_spiral_path(
                camtoworlds_all,
                bounds=self.parser.bounds * self.scene_scale,
                spiral_scale_r=self.parser.extconf["spiral_radius_scale"],
            )
        else:
            raise ValueError(
                f"Render trajectory type not supported: {cfg.render_traj_path}"
            )

        camtoworlds_all = np.concatenate(
            [
                camtoworlds_all,
                np.repeat(
                    np.array([[[0.0, 0.0, 0.0, 1.0]]]), len(camtoworlds_all), axis=0
                ),
            ],
            axis=1,
        )  # [N, 4, 4]

        camtoworlds_all = torch.from_numpy(camtoworlds_all).float().to(device)
        K = torch.from_numpy(self.parser.get_intrinsic_K()).float().to(device)
        width, height = self.parser.get_image_size()

        # save to video
        video_dir = f"{cfg.result_dir}/videos"
        os.makedirs(video_dir, exist_ok=True)
        writer = imageio.get_writer(f"{video_dir}/traj_{step}.mp4", fps=30)
        for i in tqdm.trange(len(camtoworlds_all), desc="Rendering trajectory"):
            camtoworlds = camtoworlds_all[i : i + 1]
            Ks = K[None]

            renders, _, _, _= self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                render_mode="RGB",
            )  # [1, H, W, 4]
            colors = torch.clamp(renders[..., 0:3], 0.0, 1.0)  # [1, H, W, 3]
            depths = renders[..., 3:4]  # [1, H, W, 1]
            depths = (depths - depths.min()) / (depths.max() - depths.min())
            canvas_list = [colors, depths.repeat(1, 1, 1, 3)]

            # write images
            canvas = torch.cat(canvas_list, dim=2).squeeze(0).cpu().numpy()
            canvas = (canvas * 255).astype(np.uint8)
            writer.append_data(canvas)
        writer.close()
        print(f"Video saved to {video_dir}/traj_{step}.mp4")

    @torch.no_grad()
    def run_compression(self, step: int):
        """Entry for running compression."""
        print("Running compression...")
        world_rank = self.world_rank

        compress_dir = f"{cfg.result_dir}/compression/rank{world_rank}"
        os.makedirs(compress_dir, exist_ok=True)

        self.compression_method.compress(compress_dir, self.splats)

        # evaluate compression
        splats_c = self.compression_method.decompress(compress_dir)
        for k in splats_c.keys():
            self.splats[k].data = splats_c[k].to(self.device)
        self.eval(step=step, stage="compress")

    @torch.no_grad()
    def _viewer_render_fn(
        self, camera_state: CameraState, img_wh: Tuple[int, int], time_step: float = 0.0
    ):
        """Callable function for the viewer."""
        W, H = img_wh
        c2w = camera_state.c2w
        K = camera_state.get_K(img_wh)
        c2w = torch.from_numpy(c2w).float().to(self.device)
        K = torch.from_numpy(K).float().to(self.device)

        render_colors, _, _, _ = self.rasterize_splats(
            camtoworlds=c2w[None],
            Ks=K[None],
            width=W,
            height=H,
            time_t=time_step,  
            sh_degree=self.cfg.sh_degree,  # active all SH degrees
            radius_clip=3.0,  # skip GSs that have small image radius (in pixels)
        )  # [1, H, W, 3]
        return render_colors[0].cpu().numpy()


def main(local_rank: int, world_rank, world_size: int, cfg: Config):
    if world_size > 1 and not cfg.disable_viewer:
        cfg.disable_viewer = True
        if world_rank == 0:
            print("Viewer is disabled in distributed training.")

    runner = Runner(local_rank, world_rank, world_size, cfg)

    if cfg.ckpt is not None:
        # run eval only
        ckpts = [
            torch.load(file, map_location=runner.device, weights_only=True)
            for file in cfg.ckpt
        ]
        for k in runner.splats.keys():
            runner.splats[k].data = torch.cat([ckpt["splats"][k] for ckpt in ckpts])
        step = ckpts[0]["step"]
        runner.eval(step=step)
        # runner.render_traj(step=step)
        if cfg.compression is not None:
            runner.run_compression(step=step)
    else:
        runner.train()

    if not cfg.disable_viewer:
        print("Viewer running... Ctrl+C to exit.")
        time.sleep(1000000)


if __name__ == "__main__":
    """
    Usage:

    ```bash
    # Single GPU training
    CUDA_VISIBLE_DEVICES=0 python simple_trainer.py default

    # Distributed training on 4 GPUs: Effectively 4x batch size so run 4x less steps.
    CUDA_VISIBLE_DEVICES=0,1,2,3 python simple_trainer.py default --steps_scaler 0.25

    """

    # Config objects we can choose between.
    # Each is a tuple of (CLI description, config object).
    configs = {
        "default": (
            "Gaussian splatting training using densification heuristics from the original paper.",
            Config(
                strategy=DefaultStrategy(verbose=True),
            ),
        ),
        "mcmc": (
            "Gaussian splatting training using densification from the paper '3D Gaussian Splatting as Markov Chain Monte Carlo'.",
            Config(
                init_opa=0.5,
                init_scale=0.1,
                opacity_reg=0.01,
                scale_reg=0.01,
                strategy=MCMCStrategy(verbose=True),
            ),
        ),
    }
    cfg = tyro.extras.overridable_config_cli(configs)
    cfg.adjust_steps(cfg.steps_scaler)

    # try import extra dependencies
    if cfg.compression == "png":
        try:
            import plas
            import torchpq
        except:
            raise ImportError(
                "To use PNG compression, you need to install "
                "torchpq (instruction at https://github.com/DeMoriarty/TorchPQ?tab=readme-ov-file#install) "
                "and plas (via 'pip install git+https://github.com/fraunhoferhhi/PLAS.git') "
            )

    cli(main, cfg, verbose=True)
