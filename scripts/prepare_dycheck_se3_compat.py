"""Create a non-destructive MOSAIC view of public SE3/DyCheck data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def _files(directory: Path) -> list[Path]:
    return sorted(
        path for path in directory.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )


def _link(source: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        return
    destination.symlink_to(source)


def prepare_scene(source: Path, destination: Path, downscale: int) -> dict:
    train_images = _files(source / "images")
    test_images = _files(source / "test_images")
    if not train_images or not test_images:
        raise FileNotFoundError(f"Missing train/test images in {source}")

    # The parser always resolves raw RGB/depth through the 1x source paths
    # before creating its project-specific downscaled copies.
    rgb_dir = destination / "rgb" / "1x"
    depth_dir = destination / "depth" / "1x"
    camera_dir = destination / "camera"
    covisible_1x_dir = destination / "covisible" / "1x" / "val"
    covisible_downscaled_dir = destination / "covisible" / f"{downscale}x" / "val"
    for directory in (
        rgb_dir,
        depth_dir,
        camera_dir,
        covisible_1x_dir,
        covisible_downscaled_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    for image_path in train_images + test_images:
        _link(image_path, rgb_dir / image_path.name)

    for depth_path in sorted((source / "sensor_depth").glob("*.npz")):
        destination_depth = depth_dir / f"{depth_path.stem}.npy"
        if destination_depth.exists():
            continue
        with np.load(depth_path) as depth_data:
            depth_key = "dep" if "dep" in depth_data.files else depth_data.files[0]
            np.save(destination_depth, depth_data[depth_key].astype(np.float32))
    for depth_path in sorted((source / "sensor_depth").glob("*.npy")):
        _link(depth_path, depth_dir / depth_path.name)

    train_ids = [path.stem for path in train_images]
    test_ids = [path.stem for path in test_images]
    all_ids = sorted(train_ids + test_ids)
    if len(all_ids) != len(set(all_ids)):
        raise ValueError(f"Duplicate frame IDs in {source}")

    first_camera = json.loads(
        (source / "cameras" / f"{train_ids[0]}.json").read_text(encoding="utf-8")
    )
    first_image = cv2.imread(str(train_images[0]))
    if first_image is None:
        raise FileNotFoundError(f"Cannot read {train_images[0]}")
    actual_height, actual_width = first_image.shape[:2]
    intrinsic_scale = actual_width / first_camera["image_size"][0]

    for camera_dir_name in ("cameras", "test_cameras"):
        for camera_path in sorted((source / camera_dir_name).glob("*.json")):
            camera_data = json.loads(camera_path.read_text(encoding="utf-8"))
            camera_data["focal_length"] *= intrinsic_scale
            camera_data["principal_point"] = [
                value * intrinsic_scale for value in camera_data["principal_point"]
            ]
            camera_data["image_size"] = [
                int(round(value * intrinsic_scale))
                for value in camera_data["image_size"]
            ]
            (camera_dir / camera_path.name).write_text(
                json.dumps(camera_data), encoding="utf-8"
            )

    metadata = {}
    for frame_id in all_ids:
        camera_id_text, time_id_text = frame_id.split("_", maxsplit=1)
        metadata[frame_id] = {
            "camera_id": int(camera_id_text),
            "time_id": int(time_id_text),
        }
    (destination / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (destination / "dataset.json").write_text(
        json.dumps(
            {
                "count": len(all_ids),
                "ids": all_ids,
                "num_exemplars": len(train_ids),
                "train_ids": train_ids,
                "val_ids": test_ids,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    for mask_path in _files(source / "test_covisible"):
        original_mask = covisible_1x_dir / mask_path.name
        _link(mask_path, original_mask)
        destination_mask = covisible_downscaled_dir / mask_path.name
        if destination_mask.exists() or downscale == 1:
            continue
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Cannot read covisibility mask: {mask_path}")
        height = mask.shape[0] // downscale
        width = mask.shape[1] // downscale
        resized = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(destination_mask), resized)

    return {
        "scene": source.name,
        "train_frames": len(train_ids),
        "test_frames": len(test_ids),
        "intrinsic_scale": intrinsic_scale,
        "destination": str(destination),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--downscale", type=int, default=2)
    parser.add_argument("--scenes", nargs="*", default=None)
    args = parser.parse_args()

    scenes = args.scenes or [
        path.name for path in sorted(args.source_root.iterdir()) if path.is_dir()
    ]
    summaries = []
    for scene in scenes:
        source = args.source_root / scene
        destination = args.output_root / scene
        summaries.append(prepare_scene(source, destination, args.downscale))
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
