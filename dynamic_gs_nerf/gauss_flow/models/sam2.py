import torch
from sam2.sam2_image_predictor import SAM2ImagePredictor

def get_image_predictor() -> SAM2ImagePredictor:
    return SAM2ImagePredictor.from_pretrained("facebook/sam2-hiera-large")
