import json
import argparse
from pathlib import Path

from collections import defaultdict

def main():
    parser = argparse.ArgumentParser(description="Extract dataset info from images.")
    parser.add_argument("--data", type=str, required=True, help="Path to the data directory.")
    parser.add_argument("--max_images", type=int, default=1000, help="Maximum number of images to process.")
    parser.add_argument("--every_nth", type=int, default=1, help="Process every nth image.")
    args = parser.parse_args()

    data = Path(args.data)
    image_dir = data / "rgb" / "1x"
    max_images = args.max_images
    every_nth = args.every_nth
    metadata_path = data / "metadata.json"
    dataset_info_path = data / "dataset.json"

    metadata: dict[str, dict] = {}
    dataset_info: dict[str, int | list] = {"ids": [], "train_ids": [], "val_ids": []}
    images_by_cam_id: dict[int, list] = defaultdict(list)
    for i, img_path in enumerate(sorted(image_dir.glob("*.png"))):
        if i >= max_images * every_nth:
            break
        if i % every_nth != 0:
            continue

        image_id = img_path.stem
        dataset_info["ids"].append(image_id)
        cam_id, frame_num = [int(part) for part in image_id.split("_")]
        metadata[image_id] = {
            "time_id": frame_num,
            "warp_id": frame_num,
            "appearance_id": frame_num,
            "camera_id": cam_id,
        }
        images_by_cam_id[cam_id].append(image_id)

    if len(images_by_cam_id.keys()) == 1:
        dataset_info["train_ids"] = dataset_info["ids"][::2]
        dataset_info["val_ids"] = dataset_info["ids"][1::2]
    else:
        val_ids = []
        for list_num, image_ids in enumerate(images_by_cam_id.values()):
            if list_num == 0:
                dataset_info["train_ids"] = image_ids
                continue
            val_ids.extend(image_ids)
        dataset_info["val_ids"] = val_ids

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)

    with open(dataset_info_path, "w") as f:
        json.dump(dataset_info, f, indent=4)

if __name__ == "__main__":
    main()
