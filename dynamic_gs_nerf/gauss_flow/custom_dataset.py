from pathlib import Path
from typing import Dict

import cv2
from nerfstudio.data.dataparsers.base_dataparser import DataparserOutputs
from nerfstudio.data.datasets.depth_dataset import DepthDataset
import numpy as np
import torch

class CustomDataset(DepthDataset):
    """Custom dataset for dynamic Gaussian splatting.

    Args:
        dataparser_outputs: description of where and how to read input images.
        scale_factor: The scaling factor for the dataparser outputs
    """

    def __init__(self, dataparser_outputs: DataparserOutputs, scale_factor: float = 1.0):
        super().__init__(dataparser_outputs, scale_factor)
        self.segmentation_filenames: list[str] | None = self.metadata.get("segmentation_filenames", None)

        # self.debug_dir = Path("/cluster/scratch/smorkva/data/nvidia/Balloon2") / "debug"
        # self.debug_dir.mkdir(parents=True, exist_ok=True)

    def get_metadata(self, data: Dict) -> Dict:
        """Get metadata for the dataset."""
        metadata = super().get_metadata(data)
        if self.segmentation_filenames is None:
            return metadata

        image_idx = data["image_idx"]
        filepath = self.segmentation_filenames[image_idx]
        segmentation_image = np.load(filepath).astype(np.float32)
        metadata["seg_image"] = torch.from_numpy(segmentation_image[:, :, np.newaxis])
        
        # image_filename = Path(self._dataparser_outputs.image_filenames[image_idx])
        # cv2.imwrite(self.debug_dir / f"{image_filename.stem}_image.png",
        #             cv2.imread(str(image_filename)))
        # cv2.imwrite(self.debug_dir / f"{image_filename.stem}_segmentation.png",
        #             (segmentation_image * 255).astype(np.uint8))
        return metadata