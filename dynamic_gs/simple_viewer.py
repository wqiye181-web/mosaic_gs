"""A simple example to render a (large-scale) Gaussian Splats

```bash
python examples/simple_viewer.py --scene_grid 13
```
"""

import argparse
import math
import os
import time
from typing import Tuple
from pathlib import Path

import imageio
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
import json

from gsplat._helper import load_test_data
from gsplat.distributed import cli
from gsplat.rendering import rasterization
from utils.time_viewer import TimeViewer, CameraState
from gauss_flow.dual_deform_model import get_polyfourier_fitting_deformation


def get_cameras(camera_dir: str):
    camera_paths = [path for path in Path(camera_dir).glob("*00000.json")]
    cameras: list[tuple[np.ndarray, np.ndarray]] = []
    for path in camera_paths:
        with open(path) as file:
            camera_info = json.load(file)

        fx = camera_info["focal_length"]
        fy = fx * camera_info["pixel_aspect_ratio"]
        cx, cy = camera_info["principal_point"]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

        rot = np.array(camera_info["orientation"])
        trans = np.array(camera_info["position"]).reshape(3, 1)

        bottom = np.array([0, 0, 0, 1]).reshape(1, 4)
        w2c = np.concatenate([np.concatenate([rot, -rot @ trans], axis=1), bottom], axis=0)
        cameras.append((K, np.linalg.inv(w2c)))
    return cameras

def main(local_rank: int, world_rank, world_size: int, args):
    torch.manual_seed(42)
    device = torch.device("cuda", local_rank)

    if args.ckpt is None:
        (
            means,
            quats,
            scales,
            opacities,
            colors,
            viewmats,
            Ks,
            width,
            height,
        ) = load_test_data(device=device, scene_grid=args.scene_grid)

        assert world_size <= 2
        means = means[world_rank::world_size].contiguous()
        means.requires_grad = True
        quats = quats[world_rank::world_size].contiguous()
        quats.requires_grad = True
        scales = scales[world_rank::world_size].contiguous()
        scales.requires_grad = True
        opacities = opacities[world_rank::world_size].contiguous()
        opacities.requires_grad = True
        colors = colors[world_rank::world_size].contiguous()
        colors.requires_grad = True

        viewmats = viewmats[world_rank::world_size][:1].contiguous()
        Ks = Ks[world_rank::world_size][:1].contiguous()

        sh_degree = None
        C = len(viewmats)
        N = len(means)
        print("rank", world_rank, "Number of Gaussians:", N, "Number of Cameras:", C)

        # batched render
        for _ in tqdm.trange(1):
            render_colors, render_alphas, meta = rasterization(
                means,  # [N, 3]
                quats,  # [N, 4]
                scales,  # [N, 3]
                opacities,  # [N]
                colors,  # [N, S, 3]
                viewmats,  # [C, 4, 4]
                Ks,  # [C, 3, 3]
                width,
                height,
                render_mode="RGB+D",
                packed=False,
                distributed=world_size > 1,
            )
        C = render_colors.shape[0]
        assert render_colors.shape == (C, height, width, 4)
        assert render_alphas.shape == (C, height, width, 1)
        render_colors.sum().backward()

        render_rgbs = render_colors[..., 0:3]
        render_depths = render_colors[..., 3:4]
        render_depths = render_depths / render_depths.max()

        # dump batch images
        os.makedirs(args.output_dir, exist_ok=True)
        canvas = (
            torch.cat(
                [
                    render_rgbs.reshape(C * height, width, 3),
                    render_depths.reshape(C * height, width, 1).expand(-1, -1, 3),
                    render_alphas.reshape(C * height, width, 1).expand(-1, -1, 3),
                ],
                dim=1,
            )
            .detach()
            .cpu()
            .numpy()
        )
        imageio.imsave(
            f"{args.output_dir}/render_rank{world_rank}.png",
            (canvas * 255).astype(np.uint8),
        )
    else:
        means, quats, scales, opacities, sh0, shN = [], [], [], [], [], []
        color_deform, mean_deform, quat_deform, lambda_s, lambda_b = [], [], [], [], []
        for ckpt_path in args.ckpt:
            ckpt = torch.load(ckpt_path, map_location=device)["splats"]
            means.append(ckpt["means"])
            quats.append(F.normalize(ckpt["quats"], p=2, dim=-1))
            scales.append(torch.exp(ckpt["scales"]))
            opacities.append(torch.sigmoid(ckpt["opacities"]))
            sh0.append(ckpt["sh0"])
            shN.append(ckpt["shN"])
            color_deform.append(ckpt["color_deform"])
            mean_deform.append(ckpt["mean_deform"])
            # quat_deform.append(ckpt["quat_deform"])
            lambda_s.append(ckpt["lambda_s"])
            lambda_b.append(ckpt["lambda_b"])
        means = torch.cat(means, dim=0)
        quats = torch.cat(quats, dim=0)
        scales = torch.cat(scales, dim=0)
        opacities = torch.cat(opacities, dim=0)
        sh0 = torch.cat(sh0, dim=0)
        shN = torch.cat(shN, dim=0)
        colors = torch.cat([sh0, shN], dim=-2) 
        sh_degree = int(math.sqrt(colors.shape[-2]) - 1)
        color_deform = torch.cat(color_deform, dim=0)
        mean_deform = torch.cat(mean_deform, dim=0)
        # quat_deform = torch.cat(quat_deform, dim=0)
        lambda_s = torch.cat(lambda_s, dim=0)
        lambda_b = torch.cat(lambda_b, dim=0) 

        print("Number of Gaussians:", len(means))

    # register and open viewer
    @torch.no_grad()
    def viewer_render_fn(camera_state: CameraState, img_wh: Tuple[int, int], time_step: float = 0.0):
        width, height = img_wh
        c2w = camera_state.c2w
        K = camera_state.get_K(img_wh)
        c2w = torch.from_numpy(c2w).float().to(device)
        K = torch.from_numpy(K).float().to(device)
        viewmat = c2w.inverse()

        if args.backend == "gsplat":
            rasterization_fn = rasterization
        elif args.backend == "inria":
            from gsplat import rasterization_inria_wrapper

            rasterization_fn = rasterization_inria_wrapper
        else:
            raise ValueError
        
        deformed_means = means + get_polyfourier_fitting_deformation(
            mean_deform, lambda_s, lambda_b, time_step
        )
        # deformed_quats = quats + get_polyfourier_fitting_deformation(
        #     quat_deform, lambda_s, lambda_b, time_step
        # )
        deformed_colors = colors + get_polyfourier_fitting_deformation(
            color_deform, lambda_s, lambda_b, time_step
        ).view(*colors.shape)

        render_colors, _, _ = rasterization_fn(
            deformed_means,  # [N, 3]
            # deformed_quats,  # [N, 4]
            # scales,  # [N, 3]
            torch.Tensor([1, 0, 0, 0]).repeat(len(means), 1).to(device),
            scales.repeat(1, 3),
            opacities,  # [N]
            deformed_colors,  # [N, S, 3]
            viewmat[None],  # [1, 4, 4]
            K[None],  # [1, 3, 3]
            width,
            height,
            sh_degree=sh_degree,
            render_mode="RGB",
            # this is to speedup large-scale rendering by skipping far-away Gaussians.
            radius_clip=3,
        )
        render_rgbs = render_colors[0, ..., 0:3].cpu().numpy()
        return render_rgbs

    _ = TimeViewer(
        port=args.port,
        render_fn=viewer_render_fn,
        mode="rendering",
        cameras=get_cameras(args.camera_dir)
    )
    print("Viewer running... Ctrl+C to exit.")
    time.sleep(100000)


if __name__ == "__main__":
    """
    # Use single GPU to view the scene
    CUDA_VISIBLE_DEVICES=0 python simple_viewer.py \
        --ckpt results/garden/ckpts/ckpt_3499_rank0.pt results/garden/ckpts/ckpt_3499_rank1.pt \
        --port 8081
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir", type=str, default="results/", help="where to dump outputs"
    )
    parser.add_argument(
        "--scene_grid", type=int, default=1, help="repeat the scene into a grid of NxN"
    )
    parser.add_argument(
        "--ckpt", type=str, nargs="+", default=None, help="path to the .pt file"
    )
    parser.add_argument(
        "--port", type=int, default=8080, help="port for the viewer server"
    )
    parser.add_argument(
        "--camera_dir", type=str,
    )
    parser.add_argument("--backend", type=str, default="gsplat", help="gsplat, inria")
    args = parser.parse_args()
    assert args.scene_grid % 2 == 1, "scene_grid must be odd"

    cli(main, args, verbose=True)

