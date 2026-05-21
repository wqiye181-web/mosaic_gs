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

    def __init__(self, dataparser_outputs: DataparserOutputs, scale_factor: float = 1.0, cache_compressed_images: bool = False):
        super().__init__(dataparser_outputs, scale_factor, cache_compressed_images)
        self.segmentation_filenames: list[str] | None = self.metadata.get("segmentation_filenames", None)
        self.covisible_masks: list[str] | None = self.metadata.get("covisible_masks", None)

    def get_metadata(self, data: Dict) -> Dict:
        """Get metadata for the dataset."""
        metadata = super().get_metadata(data)

        image_idx = data["image_idx"]
        height = int(self._dataparser_outputs.cameras.height[image_idx])
        width = int(self._dataparser_outputs.cameras.width[image_idx])
        if self.segmentation_filenames is not None and image_idx < len(self.segmentation_filenames) \
            and self.segmentation_filenames[image_idx] is not None:
            filepath = self.segmentation_filenames[image_idx]
            segmentation_image = np.load(filepath).astype(np.float32)
            metadata["seg_image"] = torch.from_numpy(segmentation_image[:, :, np.newaxis])
            
        if self.covisible_masks is not None and image_idx < len(self.covisible_masks):
            filepath = self.covisible_masks[image_idx]
            covisible_mask = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            metadata["covisible_mask"] = torch.from_numpy(covisible_mask[:, :, np.newaxis])

        return metadata
