"""Focused synthetic checks for HALR; runnable without the full MOSAIC stack."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from mosaic_gs.initialization.halr import HALRParams, refine_halr


def _rotation_z(angle: torch.Tensor) -> torch.Tensor:
    cosine = torch.cos(angle)
    sine = torch.sin(angle)
    shape = (angle.shape[0], 3, 3)
    result = torch.eye(3, dtype=angle.dtype, device=angle.device).expand(shape).clone()
    result[:, 0, 0] = cosine
    result[:, 0, 1] = -sine
    result[:, 1, 0] = sine
    result[:, 1, 1] = cosine
    return result


def _articulated_fixture() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(7)
    num_per_part = 80
    num_frames = 25
    stride = 2
    left_center = torch.tensor([-0.8, 0.0, 0.0])
    right_center = torch.tensor([0.8, 0.0, 0.0])
    left_local = torch.randn(num_per_part, 3) * 0.16
    right_local = torch.randn(num_per_part, 3) * 0.16
    canonical = torch.cat(
        [left_local + left_center, right_local + right_center], dim=0
    )

    frames = torch.arange(num_frames, dtype=torch.float32)
    anchor_index = frames / stride
    global_angle = 0.10 * anchor_index
    left_angle = global_angle + 0.22 * anchor_index
    right_angle = global_angle - 0.28 * anchor_index
    global_translation = torch.stack(
        [0.025 * anchor_index, 0.012 * anchor_index, torch.zeros_like(anchor_index)],
        dim=1,
    )
    left_translation = global_translation.clone()
    right_translation = global_translation + torch.stack(
        [torch.zeros_like(anchor_index), 0.05 * anchor_index, 0.015 * anchor_index],
        dim=1,
    )

    trajectories = torch.zeros(num_frames, canonical.shape[0], 3)
    for frame in range(num_frames):
        global_rotation = _rotation_z(global_angle[frame : frame + 1])[0]
        left_rotation = _rotation_z(left_angle[frame : frame + 1])[0]
        right_rotation = _rotation_z(right_angle[frame : frame + 1])[0]
        canonical_center = canonical.mean(dim=0)
        transformed = canonical @ global_rotation.T
        transformed += global_translation[frame]
        transformed -= canonical_center @ global_rotation.T + global_translation[frame]

        left = left_local @ left_rotation.T + left_translation[frame]
        right = right_local @ right_rotation.T + right_translation[frame]
        # Preserve each part's local geometry while moving it with a shared
        # camera-space global transform.
        transformed[:num_per_part] = (
            left
            - left_local.mean(dim=0) @ left_rotation.T
            + global_translation[frame]
            + left_center @ global_rotation.T
        )
        transformed[num_per_part:] = (
            right
            - right_local.mean(dim=0) @ right_rotation.T
            + global_translation[frame]
            + right_center @ global_rotation.T
        )
        trajectories[frame] = transformed

    trajectories = trajectories.permute(1, 0, 2)
    visibility = torch.ones((canonical.shape[0], num_frames), dtype=torch.bool)
    right_mask = torch.arange(canonical.shape[0]) >= num_per_part
    for frame in range(stride, num_frames, stride):
        if (frame // stride) % 3 == 0:
            visibility[right_mask, frame] = False
    segmentation_ids = torch.ones((canonical.shape[0], 1), dtype=torch.int64)
    return trajectories, visibility, segmentation_ids


def _interpolate_visibility(
    points: torch.Tensor, visibility: torch.Tensor
) -> torch.Tensor:
    """Mirror the downstream interpolation used before Poly-Fourier fitting."""

    result = points.clone()
    time = np.linspace(0.0, 1.0, points.shape[1])
    for point_index in range(points.shape[0]):
        visible_time = time[visibility[point_index].cpu().numpy()]
        if visible_time.shape[0] < 2:
            continue
        for coordinate in range(3):
            values = points[point_index, visibility[point_index], coordinate].numpy()
            interpolated = np.interp(time, visible_time, values)
            result[point_index, :, coordinate] = torch.from_numpy(interpolated)
    return result


def test_halr_recovers_articulated_parts() -> None:
    trajectories, visibility, segmentation_ids = _articulated_fixture()
    params = HALRParams(
        rigid_inlier_threshold=0.98,
        rigid_residual_threshold=0.002,
        min_points=15,
        max_points=256,
        max_parts=4,
        temporal_samples=10,
        epsilon_local=0.002,
        min_split_gain=0.02,
        parent_strength=1.0,
        joint_lambda=0.1,
        ransac_threshold_ratio=0.01,
        ransac_iters=32,
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        refined, interpolated_visibility, metadata = refine_halr(
            trajectories,
            visibility,
            segmentation_ids,
            frame_stride=2,
            params=params,
            artifact_dir=Path(temp_dir),
        )
        assert (Path(temp_dir) / "halr_gating.png").exists()
        assert (Path(temp_dir) / "halr_gating.pt").exists()

    part_counts = [item["num_parts"] for item in metadata["objects"]]
    assert max(part_counts) >= 2, metadata
    final_points = _interpolate_visibility(refined, interpolated_visibility)
    predicted_frames = slice(2, None)
    error = torch.linalg.vector_norm(
        final_points[:, predicted_frames] - trajectories[:, predicted_frames], dim=-1
    )
    valid = interpolated_visibility[:, 2:]
    mean_error = error[valid].mean().item()
    assert mean_error < 0.02, (mean_error, metadata)


def test_rigid_gate_keeps_single_part() -> None:
    torch.manual_seed(11)
    num_points = 60
    num_frames = 21
    canonical = torch.randn(num_points, 3) * 0.3
    trajectories = []
    for frame in range(num_frames):
        angle = torch.tensor(0.05 * frame)
        rotation = _rotation_z(angle[None])[0]
        translation = torch.tensor([0.02 * frame, -0.01 * frame, 0.0])
        trajectories.append(canonical @ rotation.T + translation)
    trajectories = torch.stack(trajectories, dim=1)
    visibility = torch.ones((num_points, num_frames), dtype=torch.bool)
    segmentation_ids = torch.ones((num_points, 1), dtype=torch.int64)
    refined, _, metadata = refine_halr(
        trajectories,
        visibility,
        segmentation_ids,
        frame_stride=2,
        params=HALRParams(
            rigid_inlier_threshold=0.9,
            rigid_residual_threshold=0.02,
            min_points=15,
            max_points=128,
            temporal_samples=8,
            ransac_threshold_ratio=0.02,
        ),
    )
    assert metadata["objects"][0]["rigid_gate"]
    assert metadata["objects"][0]["num_parts"] == 1
    assert torch.linalg.vector_norm(refined - trajectories).item() < 0.02


if __name__ == "__main__":
    test_halr_recovers_articulated_parts()
    test_rigid_gate_keeps_single_part()
    print("HALR synthetic tests passed")
