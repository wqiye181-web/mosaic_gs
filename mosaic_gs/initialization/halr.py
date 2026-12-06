"""Hierarchical Adaptive Local Rigidity (HALR).

The module refines tracked 3D instances after the conventional global
Kabsch+RANSAC estimate and before Poly-Fourier fitting.  Its public entry point
keeps the original ``(points, visibility)`` interface so downstream motion
encoding and rendering do not need to change.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


HALR_VERSION = "1.0.1"


@dataclass(frozen=True)
class HALRParams:
    """Configuration for hierarchical adaptive local rigidity."""

    rigid_inlier_threshold: float = 0.88
    rigid_residual_threshold: float = 0.035
    min_points: int = 15
    max_points: int = 2048
    max_parts: int = 4
    temporal_samples: int = 32
    sigma_quantile: float = 0.35
    epsilon_local: float = 0.02
    min_split_gain: float = 0.0
    parent_strength: float = 1.0
    joint_lambda: float = 0.2
    joint_radius_ratio: float = 0.12
    ransac_threshold_ratio: float = 0.015
    ransac_iters: int = 64
    seed: int = 0


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def params_from_config(config: Any) -> HALRParams:
    """Build validated HALR parameters from the initialization config."""

    default = HALRParams()
    return HALRParams(
        rigid_inlier_threshold=_as_float(
            getattr(config, "halr_rigid_inlier_threshold", None),
            default.rigid_inlier_threshold,
        ),
        rigid_residual_threshold=_as_float(
            getattr(config, "halr_rigid_residual_threshold", None),
            default.rigid_residual_threshold,
        ),
        min_points=max(
            3,
            _as_int(getattr(config, "halr_min_points", None), default.min_points),
        ),
        max_points=max(
            16,
            _as_int(getattr(config, "halr_max_points", None), default.max_points),
        ),
        max_parts=max(
            2,
            _as_int(getattr(config, "halr_max_parts", None), default.max_parts),
        ),
        temporal_samples=max(
            2,
            _as_int(
                getattr(config, "halr_temporal_samples", None),
                default.temporal_samples,
            ),
        ),
        sigma_quantile=float(
            np.clip(
                _as_float(
                    getattr(config, "halr_sigma_quantile", None),
                    default.sigma_quantile,
                ),
                0.05,
                0.95,
            )
        ),
        epsilon_local=max(
            1e-6,
            _as_float(
                getattr(config, "halr_epsilon_local", None),
                default.epsilon_local,
            ),
        ),
        min_split_gain=float(
            np.clip(
                _as_float(
                    getattr(config, "halr_min_split_gain", None),
                    default.min_split_gain,
                ),
                0.0,
                1.0,
            )
        ),
        parent_strength=max(
            1e-6,
            _as_float(
                getattr(config, "halr_parent_strength", None),
                default.parent_strength,
            ),
        ),
        joint_lambda=float(
            np.clip(
                _as_float(
                    getattr(config, "halr_joint_lambda", None),
                    default.joint_lambda,
                ),
                0.0,
                0.5,
            )
        ),
        joint_radius_ratio=max(
            1e-4,
            _as_float(
                getattr(config, "halr_joint_radius_ratio", None),
                default.joint_radius_ratio,
            ),
        ),
        ransac_threshold_ratio=max(
            1e-5,
            _as_float(
                getattr(config, "halr_ransac_threshold_ratio", None),
                default.ransac_threshold_ratio,
            ),
        ),
        ransac_iters=max(
            3,
            _as_int(
                getattr(config, "halr_ransac_iters", None),
                default.ransac_iters,
            ),
        ),
        seed=_as_int(getattr(config, "halr_seed", None), default.seed),
    )


def _kabsch(source: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``R, t`` such that ``target ~= source @ R.T + t``."""

    if source.shape[0] < 3:
        return (
            torch.eye(3, device=source.device, dtype=source.dtype),
            torch.zeros(3, device=source.device, dtype=source.dtype),
        )

    source_center = source.mean(dim=0, keepdim=True)
    target_center = target.mean(dim=0, keepdim=True)
    covariance = (source - source_center).T @ (target - target_center)
    u, _, vh = torch.linalg.svd(covariance)
    rotation = vh.T @ u.T
    if torch.linalg.det(rotation) < 0:
        vh[-1] *= -1
        rotation = vh.T @ u.T
    translation = target_center.squeeze(0) - rotation @ source_center.squeeze(0)
    return rotation, translation


def _ransac_rigid(
    source: torch.Tensor,
    target: torch.Tensor,
    threshold: float,
    iterations: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Robust rigid fit with deterministic CPU-side sample selection."""

    num_points = source.shape[0]
    identity = torch.eye(3, device=source.device, dtype=source.dtype)
    zero = torch.zeros(3, device=source.device, dtype=source.dtype)
    if num_points < 3:
        return identity, zero, torch.zeros(num_points, dtype=torch.bool, device=source.device), torch.full(
            (num_points,), float("inf"), device=source.device, dtype=source.dtype
        )

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) & 0x7FFFFFFF)
    best_rotation = identity
    best_translation = zero
    best_inliers = torch.zeros(num_points, dtype=torch.bool, device=source.device)
    best_score = -1

    for _ in range(iterations):
        sample_idx = torch.randperm(num_points, generator=generator)[:3].to(source.device)
        rotation, translation = _kabsch(source[sample_idx], target[sample_idx])
        errors = torch.linalg.vector_norm(source @ rotation.T + translation - target, dim=1)
        inliers = errors <= threshold
        score = int(inliers.sum().item())
        if score > best_score:
            best_score = score
            best_rotation = rotation
            best_translation = translation
            best_inliers = inliers

    if best_score >= 3:
        best_rotation, best_translation = _kabsch(
            source[best_inliers], target[best_inliers]
        )
        errors = torch.linalg.vector_norm(
            source @ best_rotation.T + best_translation - target, dim=1
        )
        best_inliers = errors <= threshold

    errors = torch.linalg.vector_norm(
        source @ best_rotation.T + best_translation - target, dim=1
    )
    return best_rotation, best_translation, best_inliers, errors


def _object_scale(points: torch.Tensor, visibility: torch.Tensor) -> float:
    valid = points[visibility]
    if valid.shape[0] < 3:
        return 1.0
    center = valid.mean(dim=0, keepdim=True)
    radius = torch.linalg.vector_norm(valid - center, dim=1)
    scale = torch.median(radius).item() * 2.0
    return max(float(scale), 1e-4)


def _sample_frame_indices(frames: list[int], limit: int) -> list[int]:
    if len(frames) <= limit:
        return frames
    indices = np.linspace(0, len(frames) - 1, limit)
    return [frames[int(round(index))] for index in indices]


def _parent_transforms(
    points: torch.Tensor,
    visibility: torch.Tensor,
    object_mask: torch.Tensor,
    frames: list[int],
    stride: int,
    scale: float,
    params: HALRParams,
) -> tuple[list[dict[str, Any]], float, float]:
    transforms: list[dict[str, Any]] = []
    residual_ratios: list[float] = []
    inlier_rates: list[float] = []
    threshold = params.ransac_threshold_ratio * scale

    for step, current in enumerate(frames):
        previous = current - stride
        covisible = (
            visibility[:, previous]
            & visibility[:, current]
            & object_mask
        )
        if int(covisible.sum().item()) < 3:
            continue
        source = points[covisible, previous]
        target = points[covisible, current]
        rotation, translation, inliers, errors = _ransac_rigid(
            source,
            target,
            threshold=threshold,
            iterations=params.ransac_iters,
            seed=params.seed + 7919 * step,
        )
        residual_ratios.append(float(errors.mean().item()) / scale)
        inlier_rates.append(float(inliers.float().mean().item()))
        transforms.append(
            {
                "previous": previous,
                "current": current,
                "rotation": rotation,
                "translation": translation,
            }
        )

    mean_residual = float(np.mean(residual_ratios)) if residual_ratios else float("inf")
    mean_inlier = float(np.mean(inlier_rates)) if inlier_rates else 0.0
    return transforms, mean_residual, mean_inlier


def _affinity_graph(
    points: torch.Tensor,
    visibility: torch.Tensor,
    residuals: list[torch.Tensor | None],
    frames: list[int],
    params: HALRParams,
) -> torch.Tensor:
    """Build the spatial-kinematic affinity graph on an optional sample."""

    num_points = points.shape[0]
    spatial_sum = torch.zeros(
        (num_points, num_points), device=points.device, dtype=torch.float32
    )
    spatial_count = torch.zeros_like(spatial_sum)
    spatial_frames = _sample_frame_indices(frames, params.temporal_samples)

    for frame in spatial_frames:
        frame_points = points[:, frame].float()
        valid = visibility[:, frame].float()
        distances = torch.cdist(frame_points, frame_points)
        pair_valid = valid[:, None] * valid[None, :]
        spatial_sum += distances * pair_valid
        spatial_count += pair_valid
    spatial_mean = spatial_sum / spatial_count.clamp_min(1.0)

    residual_count = torch.zeros(
        (num_points, num_points), device=points.device, dtype=torch.float32
    )
    motion_sum = torch.zeros_like(residual_count)
    for residual in residuals:
        if residual is None:
            continue
        valid = torch.isfinite(residual).all(dim=1).float()
        clean = torch.nan_to_num(residual.float())
        distances = torch.cdist(clean, clean)
        pair_valid = valid[:, None] * valid[None, :]
        motion_sum += distances * pair_valid
        residual_count += pair_valid

    upper = spatial_mean[torch.triu(torch.ones_like(spatial_mean, dtype=torch.bool), diagonal=1)]
    spatial_floor = max(float(upper.median().item()), 1e-6) if upper.numel() else 1.0
    sigma_s = max(
        float(torch.quantile(upper, params.sigma_quantile).item())
        if upper.numel()
        else spatial_floor,
        spatial_floor * 0.05,
    )

    motion_mean = motion_sum / residual_count.clamp_min(1.0)
    motion_upper = motion_mean[
        torch.triu(torch.ones_like(motion_mean, dtype=torch.bool), diagonal=1)
    ]
    if motion_upper.numel() and float(motion_upper.max().item()) > 1e-8:
        sigma_m = max(
            float(torch.quantile(motion_upper, params.sigma_quantile).item()),
            float(motion_upper.max().item()) * 0.02,
            1e-5,
        )
    else:
        sigma_m = 1e-5

    spatial_term = -0.5 * (spatial_mean / sigma_s).square()
    motion_term = -0.5 * (motion_mean / sigma_m).square()
    affinity = torch.exp(torch.clamp(spatial_term + motion_term, min=-50.0, max=0.0))
    affinity.fill_diagonal_(0.0)
    return (affinity + affinity.T) * 0.5


def _cluster_energy(
    points: torch.Tensor,
    visibility: torch.Tensor,
    cluster_mask: torch.Tensor,
    frames: list[int],
    stride: int,
    scale: float,
    params: HALRParams,
) -> float:
    errors: list[float] = []
    for current in _sample_frame_indices(frames, params.temporal_samples):
        previous = current - stride
        valid = visibility[:, previous] & visibility[:, current] & cluster_mask
        if int(valid.sum().item()) < 3:
            continue
        rotation, translation = _kabsch(points[valid, previous], points[valid, current])
        residual = torch.linalg.vector_norm(
            points[valid, previous] @ rotation.T + translation - points[valid, current],
            dim=1,
        )
        errors.append(float(residual.mean().item()) / scale)
    return float(np.mean(errors)) if errors else float("inf")


def _normalized_cut(
    affinity: torch.Tensor,
    indices: torch.Tensor,
    min_points: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if indices.numel() < 2 * min_points:
        return None

    subgraph = affinity.index_select(0, indices).index_select(1, indices).double()
    degree = subgraph.sum(dim=1)
    inv_sqrt = degree.clamp_min(1e-12).rsqrt()
    laplacian = torch.eye(
        subgraph.shape[0], device=subgraph.device, dtype=subgraph.dtype
    ) - (inv_sqrt[:, None] * subgraph * inv_sqrt[None, :])
    _, eigenvectors = torch.linalg.eigh(laplacian)
    embedding = eigenvectors[:, 1]
    order = torch.argsort(embedding)
    degrees = degree[order]
    sorted_graph = subgraph.index_select(0, order).index_select(1, order)

    lo = max(1, min_points)
    hi = subgraph.shape[0] - min_points
    if hi <= lo:
        return None

    best_score = float("inf")
    best_cut = lo
    total_degree = degrees.sum()
    running_degree = degrees.cumsum(dim=0)
    for cut in range(lo, hi + 1):
        assoc_a = running_degree[cut - 1]
        assoc_b = total_degree - assoc_a
        if assoc_a <= 0 or assoc_b <= 0:
            continue
        cut_value = sorted_graph[:cut, cut:].sum()
        score = float((cut_value / assoc_a + cut_value / assoc_b).item())
        if score < best_score:
            best_score = score
            best_cut = cut

    left = indices[order[:best_cut]]
    right = indices[order[best_cut:]]
    return left, right


def _recursive_ncut(
    affinity: torch.Tensor,
    points: torch.Tensor,
    visibility: torch.Tensor,
    frames: list[int],
    stride: int,
    scale: float,
    params: HALRParams,
) -> list[torch.Tensor]:
    num_points = points.shape[0]
    root = torch.arange(num_points, device=points.device)
    root_mask = torch.ones(num_points, dtype=torch.bool, device=points.device)
    root_energy = _cluster_energy(
        points, visibility, root_mask, frames, stride, scale, params
    )

    def visit(indices: torch.Tensor, energy: float, depth: int) -> list[torch.Tensor]:
        if depth >= int(math.ceil(math.log2(params.max_parts))):
            return [indices]
        if energy <= params.epsilon_local:
            return [indices]

        split = _normalized_cut(affinity, indices, params.min_points)
        if split is None:
            return [indices]
        left, right = split
        masks = []
        for child in (left, right):
            mask = torch.zeros(num_points, dtype=torch.bool, device=points.device)
            mask[child] = True
            masks.append(mask)
        child_energy = max(
            _cluster_energy(
                points, visibility, mask, frames, stride, scale, params
            )
            for mask in masks
        )
        if child_energy >= energy * (1.0 - params.min_split_gain):
            return [indices]
        return visit(left, child_energy, depth + 1) + visit(
            right, child_energy, depth + 1
        )

    clusters = visit(root, root_energy, 0)
    if len(clusters) > params.max_parts:
        clusters = clusters[: params.max_parts]
    return clusters


def _assign_parts(
    clusters: list[torch.Tensor],
    points: torch.Tensor,
    residuals: list[torch.Tensor | None],
    visibility: torch.Tensor,
    frames: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extend sampled cluster labels to all points and build boundary neighbors."""

    device = points.device
    num_points = points.shape[0]
    observed = visibility[:, frames]
    counts = observed.sum(dim=1).clamp_min(1)
    descriptors = (points[:, frames] * observed[..., None]).sum(dim=1) / counts[:, None]
    descriptor_scale = max(
        float(
            torch.linalg.vector_norm(
                descriptors - descriptors.mean(dim=0, keepdim=True), dim=1
            )
            .median()
            .item()
        ),
        1e-5,
    )
    descriptors = descriptors / descriptor_scale

    centers = []
    for cluster in clusters:
        centers.append(descriptors[cluster].mean(dim=0))
    center_tensor = torch.stack(centers, dim=0)
    assignments = torch.argmin(torch.cdist(descriptors, center_tensor), dim=1)

    if len(clusters) == 1:
        nearest_part = torch.full(
            (num_points,), -1, dtype=torch.int64, device=device
        )
        nearest_dist = torch.full(
            (num_points,), float("inf"), device=device, dtype=points.dtype
        )
        return assignments, nearest_part, nearest_dist

    distances = torch.cdist(descriptors, descriptors)
    same_part = assignments[:, None] == assignments[None, :]
    distances.masked_fill_(same_part | torch.eye(num_points, dtype=torch.bool, device=device), float("inf"))
    nearest_dist, nearest_index = distances.min(dim=1)
    nearest_part = assignments[nearest_index]
    return assignments, nearest_part, nearest_dist


def _cluster_transforms(
    points: torch.Tensor,
    visibility: torch.Tensor,
    part_mask: torch.Tensor,
    frames: list[int],
    stride: int,
    scale: float,
    params: HALRParams,
    seed_offset: int,
) -> dict[tuple[int, int], dict[str, Any]]:
    transforms: dict[tuple[int, int], dict[str, Any]] = {}
    threshold = params.ransac_threshold_ratio * scale
    for step, current in enumerate(frames):
        previous = current - stride
        valid = visibility[:, previous] & visibility[:, current] & part_mask
        if int(valid.sum().item()) < 3:
            continue
        rotation, translation, inliers, _ = _ransac_rigid(
            points[valid, previous],
            points[valid, current],
            threshold=threshold,
            iterations=params.ransac_iters,
            seed=params.seed + seed_offset + 104729 * step,
        )
        transforms[(previous, current)] = {
            "rotation": rotation,
            "translation": translation,
            "support": int(valid.sum().item()),
            "inlier_rate": float(inliers.float().mean().item()),
        }
    return transforms


def _apply_inverse(
    points: torch.Tensor, transform: dict[str, Any]
) -> torch.Tensor:
    rotation = transform["rotation"]
    translation = transform["translation"]
    return (points - translation) @ rotation


def _apply_forward(
    points: torch.Tensor, transform: dict[str, Any]
) -> torch.Tensor:
    return points @ transform["rotation"].T + transform["translation"]


def _propagate_object(
    points: torch.Tensor,
    visibility: torch.Tensor,
    assignments: torch.Tensor,
    nearest_part: torch.Tensor,
    nearest_dist: torch.Tensor,
    parent_transforms: dict[tuple[int, int], dict[str, Any]],
    local_transforms: list[dict[tuple[int, int], dict[str, Any]]],
    frames: list[int],
    stride: int,
    scale: float,
    params: HALRParams,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Propagate observed motion forward and backward using local SE(3)."""

    num_frames = points.shape[1]
    result = points.clone()
    interp_visibility = visibility.clone()
    num_parts = len(local_transforms)
    joint_radius = max(params.joint_radius_ratio * scale, 1e-5)

    def prediction(
        source_values: torch.Tensor,
        transform_key: tuple[int, int],
        inverse: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        parent = parent_transforms.get(transform_key)
        if parent is None:
            return None, torch.zeros(
                assignments.shape[0], dtype=torch.bool, device=assignments.device
            )
        parent_output = (
            _apply_inverse(source_values, parent)
            if inverse
            else _apply_forward(source_values, parent)
        )
        if num_parts == 1:
            return parent_output, torch.ones(
                assignments.shape[0], dtype=torch.bool, device=assignments.device
            )

        output = parent_output.clone()
        valid_prediction = torch.zeros(
            assignments.shape[0], dtype=torch.bool, device=assignments.device
        )
        for part in range(num_parts):
            local = local_transforms[part].get(transform_key)
            if local is None:
                continue
            mask = assignments == part
            if not bool(mask.any()):
                continue
            local_output = (
                _apply_inverse(source_values, local)
                if inverse
                else _apply_forward(source_values, local)
            )
            supported = local["support"]
            parent_weight = min(
                1.0,
                params.parent_strength
                * math.exp(-supported / max(params.min_points, 1)),
            )
            confidence = (1.0 - parent_weight) * np.clip(
                local["inlier_rate"], 0.0, 1.0
            )
            blended = confidence * local_output + (1.0 - confidence) * parent_output

            neighbor_mask = mask & (nearest_part >= 0) & (nearest_part != part)
            if bool(neighbor_mask.any()) and params.joint_lambda > 0:
                neighbor_part = nearest_part[neighbor_mask]
                neighbor_output = parent_output.clone()
                for neighbor in torch.unique(neighbor_part).tolist():
                    neighbor_transform = local_transforms[int(neighbor)].get(transform_key)
                    if neighbor_transform is None:
                        continue
                    selected = neighbor_mask & (nearest_part == int(neighbor))
                    neighbor_pred = (
                        _apply_inverse(source_values[selected], neighbor_transform)
                        if inverse
                        else _apply_forward(source_values[selected], neighbor_transform)
                    )
                    local_pred = blended[selected]
                    midpoint = 0.5 * (local_pred + neighbor_pred)
                    weight = (
                        params.joint_lambda
                        * torch.exp(
                            -nearest_dist[selected].float().clamp_min(0.0)
                            / joint_radius
                        )
                    ).clamp(0.0, 0.5)
                    blended[selected] = (
                        (1.0 - weight[:, None]) * local_pred + weight[:, None] * midpoint
                    )
            output[mask] = blended[mask]
            valid_prediction[mask] = True
        return output, valid_prediction

    for current in frames:
        previous = current - stride
        key = (previous, current)
        source_mask = interp_visibility[:, previous]
        predicted, valid_prediction = prediction(
            result[:, previous], key, inverse=False
        )
        if predicted is None:
            continue
        update_mask = source_mask & valid_prediction
        result[update_mask, current] = predicted[update_mask]
        interp_visibility[update_mask, current] = True

    for current in reversed(frames):
        previous = current - stride
        key = (previous, current)
        source_mask = (~interp_visibility[:, previous]) & interp_visibility[:, current]
        if not bool(source_mask.any()):
            continue
        predicted, valid_prediction = prediction(
            result[:, current], key, inverse=True
        )
        if predicted is None:
            continue
        update_mask = source_mask & valid_prediction
        result[update_mask, previous] = predicted[update_mask]
        interp_visibility[update_mask, previous] = True

    return result, interp_visibility


def _save_artifacts(
    artifact_dir: Path | None,
    diagnostics: list[dict[str, Any]],
    all_points: torch.Tensor,
    all_labels: torch.Tensor,
    all_object_ids: torch.Tensor,
) -> None:
    if artifact_dir is None:
        return
    artifact_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": HALR_VERSION,
        "object_ids": all_object_ids.detach().cpu().numpy(),
        "part_labels": all_labels.detach().cpu().numpy(),
        "points": all_points.detach().cpu().numpy(),
        "diagnostics": diagnostics,
    }
    torch.save(payload, artifact_dir / "halr_gating.pt")
    (artifact_dir / "halr_gating.json").write_text(
        json.dumps({"version": HALR_VERSION, "objects": diagnostics}, indent=2),
        encoding="utf-8",
    )

    if len(diagnostics) == 0:
        return
    shown = diagnostics[: min(6, len(diagnostics))]
    columns = min(3, len(shown))
    rows = int(math.ceil(len(shown) / columns))
    figure = plt.figure(figsize=(4.2 * columns, 3.8 * rows))
    for plot_index, diagnostic in enumerate(shown):
        axis = figure.add_subplot(rows, columns, plot_index + 1, projection="3d")
        object_id = int(diagnostic["object_id"])
        mask = all_object_ids.detach().cpu() == object_id
        points = all_points.detach().cpu()[mask]
        labels = all_labels.detach().cpu()[mask]
        axis.scatter(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            c=labels,
            cmap="tab10",
            s=2,
            alpha=0.75,
        )
        status = "rigid-gated" if diagnostic["rigid_gate"] else f"{diagnostic['num_parts']} parts"
        axis.set_title(f"object {object_id}: {status}")
        axis.set_axis_off()
    figure.tight_layout()
    figure.savefig(artifact_dir / "halr_gating.png", dpi=160)
    plt.close(figure)


def refine_halr(
    skeleton: torch.Tensor,
    visibility: torch.Tensor,
    segmentation_ids: torch.Tensor,
    frame_stride: int,
    params: HALRParams,
    artifact_dir: Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Apply HALR while preserving the global-rigid fallback.

    Args:
        skeleton: ``[num_points, num_frames, 3]`` lifted point trajectories.
        visibility: ``[num_points, num_frames]`` observed-point mask.
        segmentation_ids: ``[num_points, 1]`` or ``[num_points]`` instance IDs.
        frame_stride: temporal spacing used by the original rigid refinement.
        params: HALR hyperparameters.
        artifact_dir: optional directory for gate diagnostics and visualization.

    Returns:
        Refined trajectories, interpolation visibility, and per-instance
        diagnostic metadata.
    """

    if skeleton.ndim != 3 or skeleton.shape[-1] != 3:
        raise ValueError(f"skeleton must be [V,T,3], got {tuple(skeleton.shape)}")
    if visibility.shape != skeleton.shape[:2]:
        raise ValueError(
            f"visibility must be {tuple(skeleton.shape[:2])}, got {tuple(visibility.shape)}"
        )
    if segmentation_ids.ndim == 2:
        segmentation_ids = segmentation_ids.squeeze(-1)
    if segmentation_ids.shape[0] != skeleton.shape[0]:
        raise ValueError("segmentation_ids must have one id per track")

    num_frames = skeleton.shape[1]
    stride = max(1, int(frame_stride))
    frames = list(range(stride, num_frames, stride))
    refined = skeleton.clone()
    output_visibility = visibility.clone()
    diagnostics: list[dict[str, Any]] = []
    all_labels = torch.full(
        (skeleton.shape[0] // max(skeleton.shape[1], 1), 0),
        0,
        dtype=torch.int64,
        device=skeleton.device,
    )
    label_rows: list[torch.Tensor] = []
    object_rows: list[torch.Tensor] = []
    center_rows: list[torch.Tensor] = []

    unique_ids = torch.unique(segmentation_ids[segmentation_ids > 0])
    for object_index, object_id in enumerate(unique_ids.tolist()):
        object_mask = segmentation_ids == int(object_id)
        object_points = skeleton[object_mask]
        object_visibility = visibility[object_mask]
        scale = _object_scale(object_points, object_visibility)

        parent_list, residual_ratio, inlier_rate = _parent_transforms(
            object_points,
            object_visibility,
            torch.ones(
                object_points.shape[0], dtype=torch.bool, device=skeleton.device
            ),
            frames,
            stride,
            scale,
            params,
        )
        parent_transforms = {
            (item["previous"], item["current"]): item for item in parent_list
        }
        rigid_gate = (
            inlier_rate >= params.rigid_inlier_threshold
            and residual_ratio <= params.rigid_residual_threshold
        )

        residuals: list[torch.Tensor | None] = []
        for item in parent_list:
            residual = torch.full_like(object_points[:, 0], float("nan"))
            previous = item["previous"]
            current = item["current"]
            covisible = object_visibility[:, previous] & object_visibility[:, current]
            residual[covisible] = (
                object_points[covisible, current]
                - (
                    object_points[covisible, previous] @ item["rotation"].T
                    + item["translation"]
                )
            )
            residuals.append(residual)

        if object_points.shape[0] < params.min_points or len(parent_transforms) == 0:
            rigid_gate = True
            clusters = [torch.arange(object_points.shape[0], device=skeleton.device)]
        elif rigid_gate:
            clusters = [torch.arange(object_points.shape[0], device=skeleton.device)]
        else:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(params.seed + object_index)
            if object_points.shape[0] > params.max_points:
                sampled = torch.randperm(object_points.shape[0], generator=generator)[
                    : params.max_points
                ].to(skeleton.device)
                sampled = sampled.sort().values
            else:
                sampled = torch.arange(object_points.shape[0], device=skeleton.device)
            sampled_points = object_points[sampled]
            sampled_visibility = object_visibility[sampled]
            sampled_residuals = [
                residual[sampled] if residual is not None else None
                for residual in residuals
            ]
            sampled_frames = _sample_frame_indices(frames, params.temporal_samples)
            affinity = _affinity_graph(
                sampled_points,
                sampled_visibility,
                sampled_residuals,
                sampled_frames,
                params,
            )
            sampled_clusters = _recursive_ncut(
                affinity,
                sampled_points,
                sampled_visibility,
                sampled_frames,
                stride,
                scale,
                params,
            )
            if len(sampled_clusters) == 1:
                # A failed rigidity gate explicitly requests local
                # decomposition. Keep the normalized-cut split even when
                # real depth noise prevents the minimum gain threshold.
                forced_split = _normalized_cut(
                    affinity,
                    torch.arange(
                        sampled_points.shape[0],
                        device=sampled_points.device,
                    ),
                    params.min_points,
                )
                if forced_split is not None:
                    sampled_clusters = list(forced_split)
            clusters = [sampled[cluster] for cluster in sampled_clusters]

        assignments, nearest_part, nearest_dist = _assign_parts(
            clusters,
            object_points,
            residuals,
            object_visibility,
            _sample_frame_indices(frames, params.temporal_samples),
        )
        local_transforms = []
        if rigid_gate or len(clusters) == 1:
            local_transforms = [{}]
        else:
            for part in range(len(clusters)):
                local_transforms.append(
                    _cluster_transforms(
                        object_points,
                        object_visibility,
                        assignments == part,
                        frames,
                        stride,
                        scale,
                        params,
                        seed_offset=15485863 * (object_index + 1)
                        + 32452843 * part,
                    )
                )

        object_refined, object_interp = _propagate_object(
            object_points,
            object_visibility,
            assignments,
            nearest_part,
            nearest_dist,
            parent_transforms,
            local_transforms,
            frames,
            stride,
            scale,
            params,
        )
        refined[object_mask] = object_refined
        output_visibility[object_mask] = object_interp

        observed_frames = _sample_frame_indices(frames, params.temporal_samples)
        observed_mask = object_visibility[:, observed_frames]
        observed_count = observed_mask.sum(dim=1).clamp_min(1)
        centers = (
            object_points[:, observed_frames] * observed_mask[..., None]
        ).sum(dim=1) / observed_count[:, None]
        label_rows.append(assignments)
        object_rows.append(
            torch.full(
                (assignments.shape[0],),
                int(object_id),
                dtype=torch.int64,
                device=skeleton.device,
            )
        )
        center_rows.append(centers)
        diagnostics.append(
            {
                "object_id": int(object_id),
                "num_points": int(object_points.shape[0]),
                "num_parts": int(len(clusters)),
                "part_sizes": [int(cluster.numel()) for cluster in clusters],
                "rigid_gate": bool(rigid_gate),
                "global_residual_ratio": float(residual_ratio),
                "global_inlier_rate": float(inlier_rate),
                "object_scale": float(scale),
            }
        )

    if label_rows:
        all_labels = torch.cat(label_rows, dim=0)
        all_object_ids = torch.cat(object_rows, dim=0)
        all_centers = torch.cat(center_rows, dim=0)
    else:
        all_object_ids = torch.empty(0, dtype=torch.int64, device=skeleton.device)
        all_centers = torch.empty((0, 3), device=skeleton.device, dtype=skeleton.dtype)
    _save_artifacts(
        artifact_dir, diagnostics, all_centers, all_labels, all_object_ids
    )

    metadata = {
        "version": HALR_VERSION,
        "params": asdict(params),
        "objects": diagnostics,
        "num_refined_objects": sum(
            int(not item["rigid_gate"]) for item in diagnostics
        ),
    }
    return refined, output_visibility, metadata
