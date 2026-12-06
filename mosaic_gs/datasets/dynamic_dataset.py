from pathlib import Path
from typing import Dict

import cv2
from nerfstudio.data.dataparsers.base_dataparser import DataparserOutputs
from nerfstudio.data.datasets.base_dataset import InputDataset
from nerfstudio.data.utils.data_utils import get_depth_image_from_path
import numpy as np
import torch


class CustomDataset(InputDataset):
    """Custom dataset for dynamic Gaussian splatting.

    Args:
        dataparser_outputs: description of where and how to read input images.
        scale_factor: The scaling factor for the dataparser outputs
    """

    def __init__(self, dataparser_outputs: DataparserOutputs, scale_factor: float = 1.0, cache_compressed_images: bool = False):
        super().__init__(dataparser_outputs, scale_factor)
        self.depth_filenames = self.metadata.get("depth_filenames")
        self.depth_unit_scale_factor = self.metadata.get("depth_unit_scale_factor", 1.0)
        self.segmentation_filenames: list[str] | None = self.metadata.get("segmentation_filenames", None)
        self.covisible_masks: list[str] | None = self.metadata.get("covisible_masks", None)

    def get_metadata(self, data: Dict) -> Dict:
        """Get metadata for the dataset."""
        metadata = super().get_metadata(data)

        image_idx = data["image_idx"]
        height = int(self._dataparser_outputs.cameras.height[image_idx])
        width = int(self._dataparser_outputs.cameras.width[image_idx])
        if self.depth_filenames is not None:
            scale_factor = self.depth_unit_scale_factor * self._dataparser_outputs.dataparser_scale
            metadata["depth_image"] = get_depth_image_from_path(
                filepath=self.depth_filenames[image_idx],
                height=height,
                width=width,
                scale_factor=scale_factor,
            )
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
