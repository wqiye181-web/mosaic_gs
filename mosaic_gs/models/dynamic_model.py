from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Type
import random

import torch
import torch.nn.functional as F

from scipy.ndimage import distance_transform_edt
import matplotlib.pyplot as plt

from mosaic_gs.models.static_model import StaticGSModel, StaticGSModelConfig, RGB2SH, get_lapla_norm
from mosaic_gs.deformation_models.gauss_flow import get_polyfourier_fitting_deformation, get_dddm_params, modify_matrix
from mosaic_gs.utils.quaternions import normalize_quat, quaternion_multiply, align_quaternion_signs

from mosaic_gs.utils.camera_torch import project_to_world
from mosaic_gs.utils.visualize_tracks import visualize_point_tracks
from mosaic_gs.deformation_models.gauss_flow import expand_time_range_to_polyfourier
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.engine.optimizers import Optimizers

from pytorch3d.ops import knn_points
import numpy as np

def interpolate_visibility(skeleton, visibility):
    V, T, C = skeleton.shape
    result = skeleton.clone()
    time = np.linspace(0, 1, T)

    for v in range(V):
        vis_mask = visibility[v].cpu().numpy()  # convert to bool array
        if vis_mask.sum() < 2:
            continue
        t_vis = time[vis_mask]
        for c in range(C):
            vals = skeleton[v, vis_mask, c].cpu().numpy()
            interp_vals = np.interp(time, t_vis, vals)
            result[v, :, c] = torch.from_numpy(interp_vals).to(skeleton.device)

    return result

def extract_rigid_motion(prev_p, curr_q) -> tuple[torch.Tensor, torch.Tensor]:
    assert prev_p.shape == curr_q.shape and prev_p.shape[1] == 3, f"Shapes: prev {prev_p.shape}, curr {curr_q.shape}"
    N = prev_p.shape[0]
    if N < 3:
        return torch.eye(3, device=prev_p.device), torch.zeros(3, device=prev_p.device)

    prev_centroid = prev_p.mean(dim=0, keepdim=True)
    curr_centroid = curr_q.mean(dim=0, keepdim=True)

    prev_centered = prev_p - prev_centroid
    curr_centered = curr_q - curr_centroid

    H = prev_centered.T @ curr_centered

    U, S, Vt = torch.linalg.svd(H)
    R = Vt.T @ U.T

    if torch.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    trace_R = torch.trace(R)
    angle = torch.acos(torch.clamp((trace_R - 1) / 2, -1.0, 1.0))
    if angle < 1e-6:
        return torch.eye(3, device=prev_p.device), torch.zeros(3, device=prev_p.device)

    translation = curr_centroid - prev_centroid @ R.T

    return R, translation


def extract_rigid_motion_ransac(points_src, points_dst, n_iters=100, threshold=0.05, min_inliers_ratio=0.6):
    """
    RANSAC version of rigid motion extraction.
    Args:
        points_src: [N,3] source points
        points_dst: [N,3] destination points
        n_iters: number of RANSAC iterations
        threshold: inlier distance threshold
        min_inliers_ratio: early stop ratio (e.g. 0.8)
    Returns:
        best_R: [3,3]
        best_t: [3]
        best_inliers: bool mask [N]
    """
    N = points_src.shape[0]
    if N < 3:
        raise ValueError("Need at least 3 points for rigid motion estimation")

    best_inlier_count = 0
    best_R = torch.eye(3, device=points_src.device)
    best_t = torch.zeros(3, device=points_src.device)
    best_inliers = torch.zeros(N, dtype=torch.bool, device=points_src.device)

    for _ in range(n_iters):
        idx = torch.randperm(N, device=points_src.device)[:3]
        src_subset = points_src[idx]
        dst_subset = points_dst[idx]

        R, t = extract_rigid_motion(src_subset, dst_subset)

        pred = (R @ points_src.T).T + t
        errors = torch.norm(pred - points_dst, dim=1)

        inliers = errors < threshold
        n_inliers = inliers.sum().item()

        if n_inliers > best_inlier_count:
            best_inlier_count = n_inliers
            best_R, best_t, best_inliers = R, t, inliers

            # Early exit if sufficient ratio achieved
            if n_inliers / N > min_inliers_ratio:
                break

    if best_inlier_count >= 3:
        best_R, best_t = extract_rigid_motion(points_src[best_inliers], points_dst[best_inliers])

    return best_R, best_t, best_inliers

@dataclass
class DynamicModelConfig(StaticGSModelConfig):
    _target: Type = field(default_factory=lambda: DynamicModel)

    smooth_flow_lambda: float = 0.1
    segmentation_loss_lambda: float = 0.1
    with_segm_ids: bool = True

    num_joints: int = 1
    num_neighbors: int = 5


class DynamicModel(StaticGSModel):
    config: DynamicModelConfig

    def __init__(self, *args, num_frames: int, **kwargs):
        self._num_frames = num_frames
        self._time_step = 1 / num_frames
        super().__init__(*args, **kwargs)

        self._eval_time: float = 0
        self._eps: float = 0.1 / num_frames

        self._nearest_neighbors = None
        self._current_position_flow = None

    @property
    def num_seg_classes(self) -> int:
        return self._num_seg_classes
    
    def load_state_dict(self, dict, model_name, **kwargs):  # type: ignore            
        super().load_state_dict(dict, model_name, **kwargs)
        # segmentation_mask = (self.gauss_params["seg_ids"].long() == 1).squeeze(-1)
        # with torch.no_grad():
        #     for key, param in self.gauss_params.items():
        #         self.gauss_params[key] = param[~segmentation_mask]
    
    @property
    def segmentation_colors(self) -> torch.Tensor:
        return self._color_map.to(self.device)
    
    def dynamic_means(self, time: float):
        self._current_position_flow = self._get_position_flow(time)
        return self.means + self._current_position_flow
    
    def dynamic_quats(self, time: float):
        return quaternion_multiply(self.quats, self._get_rotation_flow(time))
    
    def get_rasterize_colors(self) -> torch.Tensor:        
        seg_feat = F.one_hot(self.gauss_params["seg_ids"].long().flatten(), num_classes=self._num_seg_classes)
        colors = self.colors
        if self._sh_degree == 0:
            seg_feat = seg_feat.view(-1, self._num_seg_classes)
        else:
            seg_feat = seg_feat[:, None].expand(-1, colors.shape[1], self._num_seg_classes)
        return torch.cat([colors, seg_feat.float()], dim=-1)  # [N, 1 + shs_bases, 3 + num_seg_classes]
    
    def calculate_rigidity_loss(self) -> torch.Tensor:
        eps = 1e-8
        diffs_t  = self._current_position_flow[:, None, :] - self._current_position_flow[self._nearest_neighbors]
        diffs_t_rand = self.gauss_params["mean_deform"][:, 0, :][:, None, :] - self.gauss_params["mean_deform"][self._nearest_neighbors, 0, :]
        # random_t = random.random()
        # position_flow_t = self._get_position_flow(random_t)
        # diffs_t_rand = position_flow_t[:, None, :] - position_flow_t[self._nearest_neighbors]
        
        # mean_dist_t = diffs_t.mean(dim=-1, keepdim=True) + eps
        # mean_dist_t_rand = diffs_t_rand.mean(dim=-1, keepdim=True) + eps

        return F.mse_loss(diffs_t, diffs_t_rand)

    def should_update_neighbors(self, step: int):
        return step % self.config.refine_every == 0 and step > self.config.warmup_length and step < self.config.stop_split_at or step < 0
    
    def update_nearest_neighbors(self):
        self._nearest_neighbors = torch.zeros(self.num_points, self.config.num_neighbors, device=self.device, dtype=torch.int64)
        unique_seg_ids = torch.unique(self.gauss_params["seg_ids"])
        with torch.no_grad():
            for seg_id in unique_seg_ids:
                seg_mask = (self.gauss_params["seg_ids"] == seg_id).squeeze(-1)
                idxs = torch.nonzero(seg_mask, as_tuple=False).squeeze(-1)
                if idxs.numel() < 2:
                    continue

                canonical_points = self.gauss_params["mean_deform"][idxs, 0, :].unsqueeze(0)  # [1, N, 3]
                knn = knn_points(canonical_points, canonical_points, K=self.config.num_neighbors + 1)
                nn_local = knn.idx[0, :, 1:]  # skip self (nearest neighbor 0)
                self._nearest_neighbors[idxs] = idxs[nn_local]

    def add_trajectories(
        self, 
        frames: torch.Tensor, 
        cameras: list[Cameras], 
        depths: list[torch.Tensor],
        query_points: torch.Tensor,
        segmentation_ids: torch.Tensor, 
    ):
        query_frames_num = torch.unique(query_points[:, 0].long())
        for frame_num in query_frames_num:
            query_points_mask = query_points[:, 0] == frame_num
            self._add_trajectory_points(
                cameras[frame_num], 
                frames[frame_num], 
                depths[frame_num].squeeze(-1),
                query_points[query_points_mask],
                segmentation_ids[query_points_mask],
                self._tracks[query_points_mask]
            )
        self.update_nearest_neighbors()

    def get_segmentation_mask(self):
        gaussian_ids = self._main_gaussian_ids[0]
        segmentation_mask = torch.zeros_like(gaussian_ids, dtype=torch.float32)
        valid_gauss_ids = gaussian_ids != -1
        if valid_gauss_ids.any() and len(self.gauss_params["seg_ids"]) > 0:
            segmentation_mask[valid_gauss_ids] = self.gauss_params["seg_ids"][gaussian_ids[valid_gauss_ids]].squeeze(-1)
        return segmentation_mask

    def populate_modules(self):
        super().populate_modules()
        dddm_params = self._get_dddm_params()
        self.gauss_params.update(dddm_params)

        segmentation_ids = self._points_dict["segmentation_ids"]
        unique_seg_ids = torch.unique(segmentation_ids)
        segmentation_ids_mapped = torch.zeros_like(segmentation_ids)
        for new_id, old_id in enumerate(unique_seg_ids):
            seg_mask = (segmentation_ids == old_id).squeeze(-1)
            segmentation_ids_mapped[seg_mask] = new_id + 1  # 0 is reserved for no segmentation
        self.gauss_params["seg_ids"] = torch.nn.Parameter(segmentation_ids_mapped.float(), requires_grad=False)

        self._num_seg_classes = int(segmentation_ids_mapped.max()) + 1  # +1 for no segmentation
        cmap = plt.get_cmap('tab20')
        if self._num_seg_classes > 20:
            print(f"Warning: number of segmentation classes {self._num_seg_classes} exceeds colormap size 20. Colors will be repeated.")
        self._color_map = torch.tensor([cmap(i % 20)[:3] for i in range(self._num_seg_classes)])

    @torch.no_grad()
    def update_parameters(self, camera: Cameras, batch: Dict, outputs: Dict):
        self._eval_time = camera.times[0]
        super().update_parameters(camera, batch, outputs)

    def _get_dddm_params(self) -> tuple[tuple[str, torch.nn.Parameter], ...]:
        self._poly_degree = self._points_dict.get("poly_degree", 3)
        fourier_degree = (self._points_dict["deformations"].shape[1] - 1 - self._poly_degree) // 2
        print(f"Extracting DDDM params with poly degree {self._poly_degree} and fourier degree {fourier_degree}")

        quats_dims = self.gauss_params["quats"].shape[1]
        params = {
            # name, value, lr
            "mean_deform": torch.nn.Parameter(self._points_dict["deformations"][:, 1:]),
            "quat_deform": torch.nn.Parameter(torch.zeros(self.num_points, self._poly_degree + fourier_degree*2, quats_dims)),
        }
        with torch.no_grad():
            self.gauss_params["means"] = self._points_dict["deformations"][:, 0, :]
        return params

    def _add_trajectory_points(
        self, 
        camera: Cameras, 
        gt_rgb: torch.Tensor, 
        gt_depth: torch.Tensor, 
        query_points: torch.Tensor, 
        segmentation_ids: torch.Tensor,
        tracks: torch.Tensor
    ):
        keypoints = query_points[:, [2, 1]]

        H, W = gt_rgb.shape[:2]
        keypoints = keypoints.long()
        keypoints[:, 0] = keypoints[:, 0].clamp(0, W - 1)  # x coordinates
        keypoints[:, 1] = keypoints[:, 1].clamp(0, H - 1)  # y coordinates

        sample_mask = torch.zeros((H, W), device=self.device, dtype=torch.bool)
        sample_mask[keypoints[:, 1], keypoints[:, 0]] = True

        camera_f = camera[0].fx

        num_tracks_points = sample_mask.sum().item()
        dddm_params = get_dddm_params(num_tracks_points, self._sh_degree)
        dddm_params = {k: par.to(self.device) for k, par in dddm_params.items()}

        mean_deform = torch.zeros((H, W, *dddm_params["mean_deform"].shape[1:]), device=self.device)
        mean_deform[keypoints[:, 1], keypoints[:, 0]] = tracks
        dddm_params["mean_deform"] = mean_deform[sample_mask]

        segmentation_mask = torch.zeros((H, W, 1), device=self.device, dtype=torch.long)
        segmentation_mask[keypoints[:, 1], keypoints[:, 0]] = segmentation_ids

        means = torch.zeros(num_tracks_points, 3, device=self.device)

        f_dc = gt_rgb[sample_mask]
        f_dc = RGB2SH(f_dc.unsqueeze(1))

        init_proba = self.config.init_proba_scaler * get_lapla_norm(gt_rgb, self.disc_kernel, pool_factor=4)
        ## Initialize Scales  eq. 4
        sampled_init_proba = init_proba[sample_mask]
        scales = 1 / (2 * torch.sqrt(sampled_init_proba))
        scales.clamp_(1, W / 10)
        scales = gt_depth[sample_mask] * scales / camera_f
        scales = torch.log(scales.clamp(1e-6, 1e6)).unsqueeze(-1).repeat(1, 3)

        opacities = torch.logit(0.3 * torch.ones((f_dc.shape[0], 1), device=self.device))
        ## Initialize SH, rotations as identity
        f_rest = torch.zeros(
            f_dc.shape[0],
            (self._sh_degree + 1) * (self._sh_degree + 1) - 1,
            3,
            device=self.device,
        )
        rots = torch.zeros(f_dc.shape[0], 4, device=self.device)
        rots[:, 0] = 1
        
        new_gaussians: dict[str, torch.Tensor] = {
            "means": means,
            "scales": scales,
            "quats": rots,
            "features_dc": f_dc,
            "features_rest": f_rest,
            "opacities": opacities,
            "seg_ids": segmentation_mask[sample_mask]
        }
        new_gaussians.update(dddm_params)
        valid_gs_mask = torch.ones(self.num_points, device=self.device, dtype=torch.bool)
        
        self._add_new_gaussians(valid_gs_mask, new_gaussians)

    def _get_additional_new_params(self, new_gaussians: dict[str, torch.Tensor], sample_mask: torch.Tensor, time: float, segmentation_img: torch.Tensor):
        new_dynamic_params: dict[str, torch.Tensor] = {}

        new_pts = new_gaussians["means"]
        num_new_points = len(new_pts)

        new_dynamic_params = get_dddm_params(num_new_points, self._sh_degree)
        new_dynamic_params = {k: par.to(self.device) for k, par in new_dynamic_params.items()}
        new_dynamic_params["means"] = new_pts
        new_dynamic_params["seg_ids"] = segmentation_img[sample_mask]
        self._find_new_dynamic_params(new_dynamic_params, time)

        return new_dynamic_params
    
    def _find_new_dynamic_params(self, new_dynamic_params: dict[str, torch.Tensor], time: float):
        if self.num_points == 0:
            return new_dynamic_params
        
        batch_size = 256
        lambda_par = torch.ones((len(self._tracks)), 1, device=self.device)
        position_flow = get_polyfourier_fitting_deformation(self._tracks, lambda_par, lambda_par, time, self.device)
        # import pdb; pdb.set_trace()
        # position_flow = self._get_position_flow(time)
        seg_ids = new_dynamic_params["seg_ids"]
        for seg_id in seg_ids.unique():
            new_seg_mask = (seg_ids == seg_id).squeeze(-1)
            new_pts_for_id = new_dynamic_params["means"][new_seg_mask]

            old_seg_mask = (self._tracks_segmentation_ids == seg_id).squeeze(-1)
            position_flow_for_id = position_flow[old_seg_mask]
            old_pts_for_id = position_flow_for_id

            if len(old_pts_for_id) == 0:
                new_dynamic_params["mean_deform"][new_seg_mask, 0] = new_pts_for_id
                print(f"No id found add {new_pts_for_id}")
                continue
            
            indices_for_id, distances = [], [] 
            for i in range(0, new_pts_for_id.shape[0], batch_size):
                pts_batch = new_pts_for_id[i:i + batch_size]
                dists = torch.cdist(pts_batch, old_pts_for_id)
                min_k_dists = dists.topk(min(self.config.num_joints, len(old_pts_for_id)), dim=1, largest=False, sorted=True)
                indices_for_id.append(min_k_dists.indices)
                distances.append(min_k_dists.values)

            closest_indices = torch.cat(indices_for_id)
            closest_distances = torch.cat(distances, dim=0) 
            inv_distances = 1.0 / (closest_distances + 1e-8)
            weights = F.softmax(inv_distances, dim=1)

            old_value = self._tracks[old_seg_mask][closest_indices]
            new_dynamic_params["mean_deform"][new_seg_mask] = old_value
            # new_dynamic_params["mean_deform"][new_seg_mask] = (old_value * weights.view(*weights.shape, *([1] * (old_value.dim() - weights.dim())))).sum(dim=1)

            lambda_s = new_dynamic_params["lambda_s"][new_seg_mask]
            lambda_b = new_dynamic_params["lambda_b"][new_seg_mask]
            new_dynamic_params["mean_deform"][new_seg_mask, 0] += (
                new_pts_for_id - 
                get_polyfourier_fitting_deformation(new_dynamic_params["mean_deform"][new_seg_mask], lambda_s, lambda_b, time, self.device)
            )

        return new_dynamic_params

    @property
    def _optimizer_name_suffix(self) -> str:
        return "d_"
        
    def _get_position_flow(self, time_t: float):
        return self._get_polyfourier_fitting("mean_deform", time_t)        

    def _get_rotation_flow(self, time_t: float):
        quat_polyfourier = self._get_polyfourier_fitting("quat_deform", time_t)
        base_quaternion = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)
        quat_diff = base_quaternion + quat_polyfourier
        return quat_diff

    def _get_polyfourier_fitting(self, param_name: str, time_t: float):
        param_diff = self._get_polyfourier_fitting_deformation(self.gauss_params[param_name], time_t)
        return param_diff

    def _get_polyfourier_fitting_deformation(
        self,
        params: torch.Tensor, # [num_points, num_polyfourier_params, par_dim]
        time: float,
    ) -> torch.Tensor:
        """Applies polynomial fitting to the input parameters."""
        # t_expanded = torch.ones((1, params.shape[1]), device=self.device) 
        fourier_degree = (params.shape[1] - self._poly_degree) // 2
        t_expanded = expand_time_range_to_polyfourier(torch.tensor([time], device=self.device), self._poly_degree, fourier_degree)  # [1, num_polyfourier_params]

        return (t_expanded @ params).squeeze(1)  # [1, par_dim]
