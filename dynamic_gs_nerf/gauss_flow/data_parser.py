from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Tuple, Type

import cv2
import numpy as np
import torch
from torchvision.models.optical_flow import raft_large

from nerfstudio.cameras import camera_utils
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig, DataparserOutputs
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.utils.io import load_from_json
from nerfstudio.utils.rich_utils import CONSOLE

from cotracker.predictor import CoTrackerOnlinePredictor
from cotracker.utils.visualizer import Visualizer

from gauss_flow.utils.camera import map_depth_to_world, get_new_points, map_points_to_uv, get_new_points_from_sam, CameraInfo, get_camera_flow
from gauss_flow.utils.motion_flow import cv2_optical_flow, extract_difference_regions, generate_masks, cotracker_optical_flow, get_flow_difference, raft_optical_flow
from gauss_flow.models.sam2 import get_image_predictor
from gauss_flow.utils.visualization import visualize_blurred, visualize_flow, save_masks, visualize_ssim_difference, get_cotracker_vis_dir

import pdb

@dataclass
class MetadataInfo:
    time_id: int
    camera_id: int

def _load_metadata_info(data_dir: Path) -> Tuple[dict[str, MetadataInfo], list[str], list[str]]:
    """Load metadata info from json file.
    Args:
        data_dir: data path

    Returns:
        A tuple of scene info: frame_names_map, time_ids, camera_ids, train_ids, val_ids
    """
    dataset_dict = load_from_json(data_dir / "dataset.json")
    metadata_dict = load_from_json(data_dir / "metadata.json")
    ids = np.array(dataset_dict["ids"])
    train_ids = np.array(dataset_dict["train_ids"])
    val_ids = np.array(dataset_dict["val_ids"])

    metadata = {name: MetadataInfo(metadata_dict[name]["time_id"], metadata_dict[name]["camera_id"]) for name in ids}

    return metadata, train_ids, val_ids


def _extract_downscaled_img(filename: str, downscale_factor: int):
    rgb_img = cv2.imread(filename, cv2.IMREAD_COLOR)
    rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
    cv2_factor = 1.0 / downscale_factor
    rgb_img = cv2.resize(rgb_img, (0, 0), fx=cv2_factor, fy=cv2_factor)
    return rgb_img

def _extract_downscaled_depth(filename: str, downscale_factor: int):
    depth_img = np.load(filename)
    cv2_factor = 1.0 / downscale_factor
    depth_img = cv2.resize(depth_img, (0, 0), fx=cv2_factor, fy=cv2_factor, interpolation=cv2.INTER_NEAREST)
    return depth_img

def _get_cams_matrices(cams: dict[str, list], frame_num: int, downscale_factor: int = 1):
    fx, fy = cams["fx"][frame_num] / downscale_factor, cams["fy"][frame_num] / downscale_factor
    cx, cy = cams["cx"][frame_num] / downscale_factor, cams["cy"][frame_num] / downscale_factor
    return cams["camera_to_worlds"][frame_num], np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    
@dataclass
class DynamicGSParserConfig(DataParserConfig):
    _target: Type = field(default_factory=lambda: DynamicGSParser)

    downscale_factor: int = 1
    """The downscale factor for the images."""
    downscale_init_factor: int = 2
    """The downscale factor for the images during initialization."""
    init_visualization: bool = True
    """Whether to visualize the initialization process."""
    load_points_from_depth: bool = True
    """Whether to load initial 3d points from depth."""
    orientation_method: Literal["pca", "up", "vertical", "none"] = "up"
    """The method to use for orientation."""
    center_method: Literal["poses", "focus", "none"] = "poses"
    """The method to use to center the poses."""
    downscale_rounding_mode: Literal["floor", "round", "ceil"] = "floor"
    """How to round downscale image height and Image width."""
    depth_unit_scale_factor: float = 1.0
    """"""

    should_rotate_orientation: bool = True
    scale_factor: float = 10.0

@dataclass
class DynamicGSParser(DataParser):
    config: DynamicGSParserConfig
    includes_time: bool = True

    def __init__(self, config: DynamicGSParserConfig):
        super().__init__(config=config)
        self.data: Path = config.data
        self._metadata_by_ids, self._train_ids, self._val_ids = _load_metadata_info(self.data)
        
        ids = self._metadata_by_ids.keys()
        self._time_max = max([self._metadata_by_ids[frame].time_id for frame in ids])

        cam2worlds = self.extract_cam2worlds(ids)
        cam2worlds, self.transform_matrix = camera_utils.auto_orient_and_center_poses(
            cam2worlds,
            method=self.config.orientation_method,
            center_method=self.config.center_method,
        ) 
        self.scale_factor = self.config.scale_factor   
        self.config.depth_unit_scale_factor *= self.scale_factor

        self._sam_img_predictor = get_image_predictor()
        self._cotracker_predictor = torch.hub.load("facebookresearch/co-tracker", "cotracker3_online").to("cuda")
        self._cotracker_vis = Visualizer(save_dir=get_cotracker_vis_dir(), pad_value=120, linewidth=3)
        self._raft_predictor = raft_large(pretrained=True, progress=False).to("cuda").eval()

    def _generate_dataparser_outputs(self, split="train"):
        split_ids = self._train_ids if split == "train" else self._val_ids
        time_ids = np.array([self._metadata_by_ids[frame].time_id for frame in split_ids])
        image_filenames, depth_filenames, cams = self.process_frames(split_ids, time_ids)
     
        metadata = {
            "depth_filenames": depth_filenames if len(depth_filenames) > 0 else None,
            "depth_unit_scale_factor": self.config.depth_unit_scale_factor, 
            "max_time_t": self._time_max
        }
        scene_box = None
        if split == "train":
            points3D, points_rgb, points_flag = self._extract_init_points(image_filenames, depth_filenames, cams)
            points3D = (
                torch.cat(
                    (
                        points3D,
                        torch.ones_like(points3D[..., :1]),
                    ),
                    -1,
                )
                @ self.transform_matrix.T
            )
            points3D *= self.scale_factor
            metadata["points3D_xyz"] = points3D
            metadata["points3D_rgb"] = points_rgb
            metadata["points3D_flag"] = points_flag
            aa, bb = list(points3D.min(dim=0).values), list(points3D.max(dim=0).values)
            scene_box = SceneBox(
                aabb=torch.tensor([aa, bb], dtype=torch.float32)
            )
        
        poses = torch.tensor(cams["camera_to_worlds"]).float()
        poses[:, 0:3, 1:3] *= -1
        poses = self.transform_matrix @ poses
        poses[:, :3, 3] *= self.scale_factor
        
        cameras = Cameras(
            fx=torch.tensor(cams["fx"], dtype=torch.float32),
            fy=torch.tensor(cams["fy"], dtype=torch.float32),
            cx=torch.tensor(cams["cx"], dtype=torch.float32),
            cy=torch.tensor(cams["cy"], dtype=torch.float32),
            height=torch.tensor(cams["height"], dtype=torch.int32) ,
            width=torch.tensor(cams["width"], dtype=torch.int32),
            times=torch.tensor(cams["times"], dtype=torch.float32),
            camera_to_worlds=poses[:, :3, :4],
            camera_type=CameraType.PERSPECTIVE,
            metadata={
                "camera_ids": torch.tensor(cams["camera_ids"], dtype=torch.int32).unsqueeze(-1),
            }
        )

        dataparser_outputs = DataparserOutputs(
            image_filenames=image_filenames,
            cameras=cameras,
            dataparser_transform=self.transform_matrix,
            scene_box=scene_box,
            metadata=metadata,
        )
        CONSOLE.print("Parsing finished")
        return dataparser_outputs
        
    def _extract_init_points(self, img_filenames: list[Path], depth_filenames: list[Path], cams: dict[str, list]) -> torch.Tensor:
        if not self.config.load_points_from_depth:
            points3D = np.load(self.data / "points.npy") 
            points3D = torch.from_numpy(points3D).to(torch.float32)
            points_rgb = (torch.rand((points3D.shape[0], 3)) * 255).to(torch.uint8)
            return points3D, points_rgb
        
        CONSOLE.print("Loading points from depth")
        downscale_factor = self.config.downscale_init_factor

        # video: list[np.ndarray] = []
        # pred_tracks, pred_visibility = None, None
        # is_first_step = True
        step = 2
        points_info: np.ndarray | None = None
        for frame_num in range(step, len(img_filenames), step):
            prev_rgb_img = _extract_downscaled_img(img_filenames[frame_num - step], downscale_factor)
            prev_depth_img = _extract_downscaled_depth(depth_filenames[frame_num - step], downscale_factor)
            prev_depth_img *= self.config.depth_unit_scale_factor / self.scale_factor
            prev_cam2world, prev_K = _get_cams_matrices(cams, frame_num - step, downscale_factor)
            # if points_info is None:
            #     points_info = map_depth_to_world(prev_depth_img, prev_rgb_img, prev_cam2world, prev_K)

            rgb_img = _extract_downscaled_img(img_filenames[frame_num], downscale_factor)
            depth_img = _extract_downscaled_depth(depth_filenames[frame_num], downscale_factor)
            depth_img *= self.config.depth_unit_scale_factor / self.scale_factor
            cam2world, K = _get_cams_matrices(cams, frame_num, downscale_factor)

            # img_size = (rgb_img.shape[0], rgb_img.shape[1])
            # mapped_points, points_info, mapped_depth = map_points_to_uv(points_info, cam2world, K, img_size)
            # current_points = map_depth_to_world(depth_img, rgb_img, cam2world, K).reshape(mapped_points.shape)

            # mapped_rgb, current_rgb = np.zeros_like(rgb_img), np.zeros_like(rgb_img)

            # valid_mask = (mapped_depth > 1e-5) & (depth_img > 1e-5)
            # unseen_regions = (mapped_depth < 1e-5) & (depth_img > 1e-5)
            # mapped_rgb[valid_mask] = mapped_points[valid_mask, 3:6]
            # mapped_rgb[unseen_regions] = current_points[unseen_regions, 3:6]
            # current_rgb[depth_img > 1e-5] = current_points[depth_img > 1e-5, 3:6]

            camera_flow, valid_mask = get_camera_flow(CameraInfo(prev_cam2world, prev_K, prev_depth_img),
                                                      CameraInfo(cam2world, K, depth_img)) 
            optical_flow = raft_optical_flow(self._raft_predictor, prev_rgb_img, rgb_img, device="cuda")
            motion_flow = optical_flow - camera_flow
            motion_flow[~valid_mask] = 0
            img_diff = get_flow_difference(motion_flow)
            rectangles = extract_difference_regions(img_diff, prev_rgb_img, rgb_img)
            masks = generate_masks(self._sam_img_predictor, rgb_img, rectangles)

            if self.config.init_visualization:
                vis_filename = f"{frame_num}"
                # visualize_flow(optical_flow, prev_rgb_img, rgb_img, valid_mask, f"{vis_filename}_raft_flow.png")
                # visualize_flow(camera_flow, prev_rgb_img, rgb_img, valid_mask, f"{vis_filename}_camera_flow.png")
                visualize_flow(motion_flow, prev_rgb_img, rgb_img, valid_mask, f"{vis_filename}_motion_flow.png")
                visualize_ssim_difference(prev_rgb_img, rgb_img, img_diff, rectangles, vis_filename)
                if len(masks) > 0:
                    save_masks(rgb_img, masks, vis_filename, input_boxes=rectangles, borders=True)
                

            # flow = cv2_optical_flow(mapped_rgb, current_rgb, 5, f"{frame_num}_flow.png")
            # img_diff = get_flow_difference(flow)
            # rectangles = extract_difference_regions(img_diff, mapped_rgb, current_rgb, f"{frame_num}")
            # masks = generate_masks(self._sam_img_predictor, rgb_img, rectangles, f"{frame_num}")
            # if len(masks) != len(rectangles):
            #     valid_new_points = mapped_points[mapped_depth > 1e-5].reshape(-1, 7)
            # else:
            #     new_points = get_new_points_from_sam(mapped_points, current_points, masks, rectangles)
            #     valid_new_points = new_points[depth_img > 1e-5].reshape(-1, 7)
            # points_info = np.concatenate([points_info, valid_new_points], axis=0)
            print(f"Finished extracting {frame_num}/{len(img_filenames)}")

            # print(f"Cotracker step {self._cotracker_predictor.step}, processing frame {frame_num}/{len(img_filenames)}")
            # if frame_num % self._cotracker_predictor.step == 0 and frame_num != 0:
            #     pred_tracks, pred_visibility = cotracker_optical_flow(
            #         self._cotracker_predictor, video[-self._cotracker_predictor.step * 2 :], is_first_step=is_first_step
            #     )
            #     is_first_step = False
            # video.append(_extract_downscaled_img(img_filenames[frame_num], downscale_factor))

        # pred_tracks, pred_visibility = cotracker_optical_flow(
        #     self._cotracker_predictor,
        #     video[-(frame_num % self._cotracker_predictor.step) - self._cotracker_predictor.step - 1 :],
        #     is_first_step=is_first_step,
        # )

        # # points_info[:, 6] = np.logical_and(points_info[:, 6].astype(bool), points_info[:, 7] > 5).astype(np.int32)
        # video = torch.tensor(np.stack(video), device="cuda").permute(
        #     0, 3, 1, 2
        # )[None]
        # self._cotracker_vis.visualize(
        #     video, pred_tracks, pred_visibility, query_frame=0
        # )
        points = torch.from_numpy(points_info).to(torch.float32)
        print(f"Number of points: {len(points)}")
        return points[:, :3], points[:, 3:6].to(torch.uint8), points[:, 6:7]
    
    def extract_cam2worlds(self, frame_names: List[str]) -> torch.Tensor:
        cam2worlds = []
        for frame in frame_names:
            cam_json = load_from_json(self.data / f"camera/{frame}.json")
            rotation = np.array(cam_json["orientation"])
            translation = np.array(cam_json["position"]).reshape(3, 1)
            if self.config.should_rotate_orientation:
                rotation = rotation.T
            c2w = np.concatenate([rotation, translation], 1)
            c2w = np.concatenate([c2w, np.array([[0, 0, 0, 1]])], 0)
            c2w[0:3, 1:3] *= -1
            cam2worlds.append(c2w)

        cam2worlds = np.stack(cam2worlds, axis=0)
        return torch.tensor(cam2worlds).float()

    def process_frames(self, frame_names: List[str], time_ids: np.ndarray) -> Tuple[List, List, List]:
        """Read cameras and filenames from the name list.

        Args:
            frame_names: list of file names.
            time_ids: time id of each frame.

        Returns:
            A list of camera, each entry is a dict of the camera.
        """
        image_filenames, depth_filenames = [], []
        cams: dict[str, list] = defaultdict(list)
        d = self.config.downscale_factor

        target_depth_dir = self.data / f"processed_depth/{d}x"
        for idx, frame in enumerate(frame_names):
            image_filenames.append(self.data / f"rgb/{d}x/{frame}.png")
            if self.config.load_points_from_depth:
                depth_filenames.append(target_depth_dir / f"{frame}.npy")

            cam_json = load_from_json(self.data / f"camera/{frame}.json")
            rotation = np.array(cam_json["orientation"])
            translation = np.array(cam_json["position"]).reshape(3, 1)
            if self.config.should_rotate_orientation:
                rotation = rotation.T
            c2w = np.concatenate([rotation, translation], 1)
            c2w = np.concatenate([c2w, np.array([[0, 0, 0, 1]])], 0)

            cams["camera_to_worlds"].append(c2w)
            cams["fx"].append(cam_json["focal_length"] / d)
            cams["fy"].append(cam_json["focal_length"] * cam_json["pixel_aspect_ratio"] / d)
            cams["cx"].append(cam_json["principal_point"][0] / d)
            cams["cy"].append(cam_json["principal_point"][1] / d)
            cams["height"].append(cam_json["image_size"][1] // d)
            cams["width"].append(cam_json["image_size"][0] // d)
            cams["times"].append(time_ids[idx] / self._time_max)
            cams["camera_ids"].append(self._metadata_by_ids[frame].camera_id)

        if not image_filenames[0].exists():
            CONSOLE.print(f"downscale factor {d}x not exist, converting")
            ori_h, ori_w = cv2.imread(str(self.data / f"rgb/1x/{frame_names[0]}.png")).shape[:2]
            (self.data / f"rgb/{d}x").mkdir(exist_ok=True)
            h, w = ori_h // d, ori_w // d
            for frame in frame_names:
                cv2.imwrite(
                    str(self.data / f"rgb/{d}x/{frame}.png"),
                    cv2.resize(cv2.imread(str(self.data / f"rgb/1x/{frame}.png")), (w, h)),
                )

        if self.config.load_points_from_depth:
            CONSOLE.print(f"Depth downscale factor {d}x not exist, converting")
            target_depth_dir.mkdir(exist_ok=True, parents=True)
            height, width = cams["height"][0], cams["width"][0]
            zero_depth = np.zeros((height, width))

            for idx, frame in enumerate(frame_names):
                target_depth_file = target_depth_dir / f"{frame}.npy"
                org_depth_file = self.data / f"depth/1x/{frame}.npy"
                
                if target_depth_file.exists():
                    continue

                if not org_depth_file.exists():
                    np.save(target_depth_file, zero_depth)
                    continue

                depth = np.load(org_depth_file).astype(np.float32)
                downscaled_depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
                np.save(target_depth_file, downscaled_depth)

        return image_filenames, depth_filenames, cams
