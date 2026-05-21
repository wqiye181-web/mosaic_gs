import os
from pathlib import Path
import imageio
import torch
import torch.nn.functional as F

import numpy as np
import time

import tqdm

from mosaic_gs.tracking.tapnet_pt import tapir_model
from mosaic_gs.tracking.tapnet_pt import transforms
from mosaic_gs.tracking.tapnet_pt import viz_utils
from mosaic_gs.tracking.cotracker_visualizer import Visualizer
from mosaic_gs.utils.strategy import get_lapla_norm


def tracker_get_query_uv(mask, fid, num=1024):
    mask = mask.float()
    H, W = mask.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))  # u=W ind, H ind
    uv = np.stack([u, v], -1)  # H,W,2
    fg_uv = uv[mask > 0]
    weight = mask[mask > 0]
    if num < fg_uv.shape[0] and num > 0:  # set num to -1 if use all
        choice = torch.multinomial(weight, num, replacement=False)
        # choice = np.random.choice(dyn_uv.shape[0], num, replace=False)
        fg_uv = fg_uv[choice]
    queries = torch.tensor(fg_uv).float()  # N,2
    queries = torch.cat([torch.ones(queries.shape[0], 1) * fid, queries], -1)  # N,3
    return queries

def get_uniform_random_queries(
    video_pt, n_pts, t_max=-1, mask_list=None, interval=1, shift=0
):
    queries = []
    T = video_pt.shape[1]
    if t_max > 0:
        T = min(t_max, T)
    key_inds = [i for i in range(shift, T) if i % interval == 0]
    if shift == 0 and T - 1 not in key_inds:
        key_inds.append(T - 1)
    if shift == 0 and 0 not in key_inds:
        key_inds = [0] + key_inds

    T = len(key_inds)

    if mask_list is not None:
        mask_list = mask_list[key_inds]
        _count = (mask_list.reshape(T, -1) > 0).sum(-1)
        mask_weight = _count / _count.sum()
    for i, t in enumerate(key_inds):
        if mask_list is None:
            mask = torch.ones_like(video_pt[0, t, 0])
            target_num = n_pts / T
        else:
            mask = mask_list[i]
            target_num = n_pts * mask_weight[i]
        q = tracker_get_query_uv(mask, fid=t, num=int(target_num) * 3)
        queries.append(q)
    queries = torch.cat(queries, 0)
    choice = torch.randperm(queries.shape[0])[:n_pts]
    queries = queries[None, choice]
    return queries  # 1,N,3

def get_featured_queries(segmentation_masks, num_per_object=1500):
    """Get featured queries from segmentation masks.

    Args:
        frames: [num_frames, height, width, 3], [0, 255], torch.Tensor
        segmentation_masks: [num_frames, height, width], torch.Tensor

    Returns:
        queries: [num_featured_pts, 3], int32, [t, width_ind, height_ind]
    """
    queries = []
    unique_segm_ids = segmentation_masks.unique()
    for segm_id in unique_segm_ids:
        if segm_id <= 0:
            continue
        segm_mask_list = segmentation_masks == segm_id
        valid_coords = torch.nonzero(segm_mask_list, as_tuple=False) 

        num_valid = valid_coords.shape[0]
        N_sample = min(num_per_object, num_valid)
        rand_idx = torch.randperm(num_valid, device=segmentation_masks.device)[:N_sample]
        sampled_coords = valid_coords[rand_idx]
        t, y, x = sampled_coords.T
        queries.append(torch.stack([t, x, y], -1))
    queries = torch.cat(queries, 0).to(torch.int32)
    return queries  # N,3

def postprocess_occlusions(occlusions, expected_dist):
    visibles = (1 - F.sigmoid(occlusions)) * (1 - F.sigmoid(expected_dist)) > 0.5
    return visibles


def preprocess_frames(frames):
    """Preprocess frames to model inputs.

    Args:
        frames: [num_frames, height, width, 3], [0, 255], np.uint8

    Returns:
        frames: [num_frames, height, width, 3], [-1, 1], np.float32
    """
    frames = frames.float()
    frames = frames / 255 * 2 - 1
    return frames

@torch.no_grad()
def inference(frames, query_points, model):
    assert frames.dim() == 4, frames.shape
    assert frames.shape[-1] == 3, frames.shape
    # Preprocess video to match model inputs format
    frames = preprocess_frames(frames)
    num_frames, height, width = frames.shape[0:3]
    query_points = query_points.float()
    frames, query_points = frames[None], query_points[None]

    # Model inference
    outputs = model(frames, query_points)
    tracks, occlusions, expected_dist = (
        outputs["tracks"][0],
        outputs["occlusion"][0],
        outputs["expected_dist"][0],
    )

    # Binarize occlusions
    visibles = postprocess_occlusions(occlusions, expected_dist)
    return tracks, visibles  # N,T,2; N,T

def convert_img_list_to_cotracker_input(org_frames: torch.Tensor):
    video_pt = org_frames.permute(0, 3, 1, 2)[None].float()
    return video_pt  # B T C H W

@torch.no_grad()
def __online_inference_one_pass__(
    video_pt_cpu, queries_cpu, model, device, add_support_grid=True
):
    T = video_pt_cpu.shape[1]
    first_flag = True
    queries = queries_cpu.to(device)
    for i in tqdm.tqdm(range(T)):
        if i % model.step == 0 and i > 0:
            video_chunk = video_pt_cpu[:, max(0, i - model.step * 2) : i].to(device)
            pred_tracks, pred_visibility = model(
                video_chunk,
                is_first_step=first_flag,
                queries=queries,
                add_support_grid=add_support_grid,
            )
            first_flag = False
    pred_tracks, pred_visibility = model(
        video_pt_cpu[:, -(i % model.step) - model.step - 1 :].to(device),
        False,
        queries=queries,
        add_support_grid=add_support_grid,
    )
    torch.cuda.empty_cache()
    return pred_tracks.cpu(), pred_visibility.cpu()

@torch.no_grad()
def online_track_point(video_pt, queries, model, device, add_support_grid=True):
    T = video_pt.shape[1]
    N = queries.shape[1]
    # * forward
    pred_tracks_fwd, pred_visibility_fwd = __online_inference_one_pass__(
        video_pt, queries, model, device, add_support_grid
    )
    pred_tracks_fwd = pred_tracks_fwd[0, :, :N]  # T,N,2
    pred_visibility_fwd = pred_visibility_fwd[0, :, :N]  # T,N
    # * inverse manually
    video_pt_inv = video_pt.flip(1)
    queries_inv = queries.clone()
    queries_inv[..., 0] = T - 1 - queries_inv[..., 0]
    pred_tracks_bwd, pred_visibility_bwd = __online_inference_one_pass__(
        video_pt_inv, queries_inv, model, device, add_support_grid
    )
    pred_tracks_bwd = pred_tracks_bwd.flip(1)[0, :, :N]  # T,N,2
    pred_visibility_bwd = pred_visibility_bwd.flip(1)[0, :, :N]  # T,N
    # * fuse the forward and backward
    bwd_mask = torch.arange(T)[:, None] < queries[0, :, 0][None, :]  # T,N
    pred_tracks = torch.where(bwd_mask[..., None], pred_tracks_bwd, pred_tracks_fwd)
    pred_visibility = torch.where(bwd_mask, pred_visibility_bwd, pred_visibility_fwd)
    return pred_tracks, pred_visibility

def get_cotracker(device, online_flag=True, cotrakcer_version="3"):
    if online_flag:
        cotracker = torch.hub.load(
            "facebookresearch/co-tracker", f"cotracker{cotrakcer_version}_online"
        ).to(device)
    else:
        postfix = "_offline" if cotrakcer_version == "3" else ""
        cotracker = torch.hub.load(
            "facebookresearch/co-tracker", f"cotracker{cotrakcer_version}{postfix}"
        ).to(device)
    cotracker.eval()
    return cotracker

@torch.no_grad()
def bootstapir_process_folder(
    org_frames,
    sample_mask_list,
    total_n_pts,
    chunk_size=5000, 
    max_viz_cnt=3000,
    save_name="",
    device="cuda",
):
    assert Path("tapnet/checkpoints/bootstapir_checkpoint_v2.pt").exists(), "Please download the TAP-Net model and place it in tapnet/checkpoints/"
    model = tapir_model.TAPIR(pyramid_level=1)
    model.load_state_dict(
        torch.load("tapnet/checkpoints/bootstapir_checkpoint_v2.pt")
    )
    model = model.to(device).eval()

    # * prepare video,
    tap_size = 256
    # frame size is T,256,256,3 uint8
    ori_H, ori_W = org_frames.shape[1:3]
    scale_factor = tap_size / max(ori_H, ori_W)
    frames = F.interpolate(
        org_frames.permute(0, 3, 1, 2),
        scale_factor=scale_factor,
        mode='bilinear',
        align_corners=False,
    ).permute(0, 2, 3, 1)

    padding = (0, 0, 0, tap_size - frames.shape[2], 0, tap_size - frames.shape[1], 0, 0)
    frames = F.pad(frames, padding, mode='constant', value=0)

    # ! legacy old version may need the sub-sample time, here set the dummy one
    T = len(frames)
    print(f"Start tracking...")

    # ! resize the mask to tap_size
    sample_mask_list = (
        F.interpolate(
            sample_mask_list[..., None].permute(0, 3, 1, 2).float(),
        scale_factor=scale_factor,
            mode="nearest"
        ).permute(0, 2, 3, 1)
        > 0
    )  
    sample_mask_list = F.pad(sample_mask_list, padding, mode='constant', value=0).squeeze(-1).cpu().bool() # T,256,256

    # sample_mask_list = F.pad(sample_mask_list, padding, mode='constant', value=0).squeeze(-1) # T,256,256

    queries = get_uniform_random_queries(
        frames[None], total_n_pts, mask_list=sample_mask_list
    ).squeeze(
        0
    )  # N,3 [t,Wind, Hind]
    # queries = get_featured_queries(
    #     sample_mask_list
    # )  # N,3 [t,Wind, Hind]
    queries = queries[:, [0, 2, 1]]  # N,3 [t,Hind, Wind]
    queries = queries.to(torch.int32)
    queries[:, 0] = torch.clamp(queries[:, 0], 0, T - 1)
    queries[:, 1] = torch.clamp(queries[:, 1], 0, tap_size - 1)
    queries[:, 2] = torch.clamp(queries[:, 2], 0, tap_size - 1)
    queries = queries.to(device)

    # query: N,3, in the last dim is [t, [0-H=255], [0-W=255]] in int32
    # TODO: chunk wise save memory
    cur = 0
    tracks, visibility = [], []
    total_n_pts = len(queries)
    print(f"Total query points: {total_n_pts}, chunk size: {chunk_size}")
    while cur < total_n_pts:
        print(f"Processing {cur}-{cur+chunk_size}/{total_n_pts}")
        cur_queries = queries[cur : min(cur + chunk_size, len(queries))]
        _tracks, _visibility = inference(frames, cur_queries, model)
        tracks.append(_tracks)
        visibility.append(_visibility)
        cur = cur + chunk_size
    tracks = torch.cat(tracks, dim=0)
    visibility = torch.cat(visibility, dim=0)
    
    tracks = tracks.cpu()
    visibility = visibility.cpu()
    queries = queries.cpu()

    # tracks = transforms.convert_grid_coordinates(tracks, (tap_size, tap_size), (ori_W, ori_H))
    # queries[:, 1:] = transforms.convert_grid_coordinates(
    #     queries[:, 1:], (tap_size, tap_size), (ori_H, ori_W)
    # )
    tracks = tracks / scale_factor
    queries[:, 1:] = queries[:, 1:] / scale_factor

    # visualize_tracks(org_frames, tracks, visibility, save_name=save_name, max_viz_cnt=max_viz_cnt)

    return {
        "tracks": tracks.numpy(),  # N,T,2
        "visibility": visibility.numpy(),  # N,T
        "queries": queries.numpy(),  # N,3
    }

@torch.no_grad()
def cotracker_process_folder(
    org_frames,
    sample_mask_list,
    total_n_pts,
    chunk_size=10000,  # designed for 16GB GPU
    save_name="",
    device="cuda",
    max_viz_cnt=3000,
    # cotracker setting
    online_flag=True,
):
    model = get_cotracker(device, online_flag=online_flag, cotrakcer_version="3")
    full_video_pt = convert_img_list_to_cotracker_input(
        org_frames
    ).cpu()  # [B,T,3,H,W] save on cpu
    _, full_T, _, H, W = full_video_pt.shape
    print(f"T=[{full_T}], video shape: {full_video_pt.shape}")

    sample_mask_list = (sample_mask_list.cpu() > 0).squeeze(-1)
    # sta cfg
    video_pt = full_video_pt.clone()
    T = full_T

    tracks = torch.zeros(T, 0, 2)
    visibility = torch.zeros(T, 0).bool()

    start_t = time.time()
    num_slice = int(np.ceil(total_n_pts / chunk_size))
    chunk_size = int(np.ceil(total_n_pts / num_slice))
    for round in range(num_slice):
        queries = get_uniform_random_queries(
            video_pt, chunk_size, mask_list=sample_mask_list
        )
        if online_flag:
            _tracks, _visibility = online_track_point(
                video_pt, queries, model, device
            )  # T,N,2; T,N
        else:
            _tracks, _visibility = model(
                video_pt.to(device), queries.to(device), backward_tracking=True
            )
            _tracks, _visibility = _tracks[0].cpu(), _visibility[0].cpu()
        if tracks is None:
            tracks = _tracks
            visibility = _visibility
        else:
            tracks = torch.cat([tracks, _tracks], 1)
            visibility = torch.cat([visibility, _visibility], 1)
    end_t = time.time()
    print(f"Time cost: {(end_t - start_t)/60.0:.3f}min")
    mode = "online" if online_flag else "offline"

    tracks = tracks.permute(1, 0, 2).cpu()
    visibility = visibility.permute(1, 0).cpu()
    queries = queries[0].cpu()

    # visualize_tracks(org_frames, tracks, visibility, save_name=save_name, max_viz_cnt=max_viz_cnt)

    return {
        "tracks": tracks.numpy(),  # N,T,2
        "visibility": visibility.numpy(),  # N,T
        "queries": queries.numpy(),  # N,3
    }

def visualize_tracks(frames, tracks, visibility, save_name="tracks_viz.mp4", max_viz_cnt=3000):
    vis = Visualizer(
        save_dir="results/tracks",
        linewidth=2,
        draw_invisible=True,
        tracks_leave_trace=4,
    )
    viz_choice = np.random.choice(tracks.shape[1], min(tracks.shape[1], max_viz_cnt))
    vis.visualize(
        video=frames.permute(0, 3, 1, 2)[None],  # 1,T,3,H,W
        tracks=tracks.permute(1, 0, 2)[None, :, viz_choice, :2],
        visibility=visibility.permute(1, 0)[None, :, viz_choice],
        filename=save_name,
    )