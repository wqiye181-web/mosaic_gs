# Copied from: https://github.com/coltonstearns/dynamic-gaussian-marbles/blob/main/src/utils/utils.py


import torch
import math
import numpy as np
from typing import NamedTuple
import lpips
import torch.nn.functional as F
from typing import Optional


def compute_masked_psnr(
    img0: torch.tensor, img1: torch.tensor, mask: torch.tensor
) -> torch.tensor:
    """Compute PSNR between two images.

    Args:
        img0 (jnp.ndarray): An image of shape (H, W, 3) in float32.
        img1 (jnp.ndarray): An image of shape (H, W, 3) in float32.
        mask (Optional[jnp.ndarray]): An optional forground mask of shape (H,
            W, 1) in float32 {0, 1}. The metric is computed only on the pixels
            with mask == 1.

    Returns:
        jnp.ndarray: PSNR in dB of shape ().
    """
    if mask is None:
        mask = torch.ones_like(img0[..., :1]).bool()
    mse = (img0 - img1) ** 2
    return -10.0 / np.log(10.0) * torch.log(torch.mean(mse[mask.squeeze(-1)]))


def get_compute_lpips():
    """Get the LPIPS metric function.
    """
    model = lpips.LPIPS(net="alex", spatial=True)

    @torch.inference_mode()
    def compute_lpips(img0: torch.tensor, img1: torch.tensor, mask: torch.tensor) -> torch.tensor:
        """Compute LPIPS between two images.

        This function computes mean LPIPS over masked regions. The input images
        are also masked. The following previous works leverage this metric:

        [1] Neural Scene Flow Fields for Space-Time View Synthesis of Dynamic
        Scenes.
            Li et al., CVPR 2021.
            https://arxiv.org/abs/2011.13084

        [2] Transforming and Projecting Images into Class-conditional
        Generative Networks.
            Huh et al., CVPR 2020.
            https://arxiv.org/abs/2005.01703

        [3] Controlling Perceptual Factors in Neural Style Transfer.
            Gatys et al., CVPR 2017.
            https://arxiv.org/abs/1611.07865

        Args:
            img0 (jnp.ndarray): An image of shape (H, W, 3) in float32.
            img1 (jnp.ndarray): An image of shape (H, W, 3) in float32.
            mask (Optional[jnp.ndarray]): An optional forground mask of shape
                (H, W, 1) in float32 {0, 1}. The metric is computed only on the
                pixels with mask == 1.

        Returns:
            np.ndarray: LPIPS in range [0, 1] in shape ().
        """
        if mask is None:
            mask = torch.ones_like(img0[..., :1])
        img0 = lpips.im2tensor((img0 * mask).cpu().numpy(), factor=1 / 2)
        img1 = lpips.im2tensor((img1 * mask).cpu().numpy(), factor=1 / 2)
        out = model(img0, img1)
        return out[0, 0, :, :].cpu()[mask.squeeze(-1).cpu()].mean()

    return compute_lpips


def get_compute_lpips_diff():
    """Get the LPIPS metric function.
    """
    model = lpips.LPIPS(net="alex", spatial=True)
    model = model.cuda()

    @torch.inference_mode()
    def compute_lpips(img0: torch.tensor, img1: torch.tensor, mask: torch.tensor) -> torch.tensor:
        img0 = ((img0 * mask) / 0.5 - 1.0).unsqueeze(-1).permute(3, 2, 0, 1).float()
        img1 = ((img1 * mask) / 0.5 - 1.0).unsqueeze(-1).permute(3, 2, 0, 1).float()
        out = model(img0, img1)
        return out[0, 0, :, :][mask.squeeze(-1)].mean()

    return compute_lpips



import torch
import torch.nn.functional as F
from typing import Optional

def compute_ssim(
    img0: torch.Tensor,
    img1: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    max_val: float = 1.0,
    filter_size: int = 11,
    filter_sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
) -> torch.Tensor:
    if mask is None:
        mask = torch.ones_like(img0[..., :1])

    # Construct a 1D Gaussian blur filter.
    hw = filter_size // 2
    shift = (2 * hw - filter_size + 1) / 2
    f_i = ((torch.arange(filter_size) - hw + shift) / filter_sigma) ** 2
    filt = torch.exp(-0.5 * f_i)
    filt /= torch.sum(filt)
    filt = filt.to(img0.device)

    def convolve2d(z, m, f):
        rs = F.conv1d(z[:, :, 0:1].permute(0, 2, 1) * m.permute(0, 2, 1), f.view(1, 1, -1), padding=hw)
        gs = F.conv1d(z[:, :, 1:2].permute(0, 2, 1) * m.permute(0, 2, 1), f.view(1, 1, -1), padding=hw)
        bs = F.conv1d(z[:, :, 2:3].permute(0, 2, 1) * m.permute(0, 2, 1), f.view(1, 1, -1), padding=hw)
        m_ = F.conv1d(m.permute(0, 2, 1).float(), torch.ones_like(f).view(1, 1, -1), padding=hw).permute(0, 2, 1)
        z_ = torch.cat([rs, gs, bs], dim=1).permute(0, 2, 1)
        return torch.where(m_ != 0, z_ * torch.sum(f) / m_, 0), (m_ != 0).to(z.dtype)

    filt_fn1 = lambda z, m: convolve2d(z, m, filt)
    filt_fn2 = lambda z, m: convolve2d(z, m, filt.view(1, -1))

    # Vmap the blurs to the tensor size, and then compose them.
    def filt_fn(z, m):
        kernel_2d = filt.unsqueeze(0) * filt.unsqueeze(1)  # (K, K)
        # format image to (minibatch, in-channels, h, w), i.e. (3, 1, h, w)
        # format kernel to (out_channels, groups, k, k), i.e. (1, 1, k, k)
        img = F.conv2d(z.permute(2, 0, 1).unsqueeze(1), kernel_2d[None, None, :, :], padding=hw)
        mask = F.conv2d(m.permute(2, 0, 1).unsqueeze(1).float(), torch.ones_like(kernel_2d)[None, None, :, :], padding=hw)
        img = img * torch.sum(torch.ones_like(kernel_2d).sum()) / mask
        img[0, mask[0] == 0] = 0
        img[1, mask[0] == 0] = 0
        img[2, mask[0] == 0] = 0
        img = img.squeeze(1).permute(1, 2, 0)
        return img
        # return filt_fn1(*filt_fn2(z, m))

    mu0 = filt_fn(img0, mask)
    mu1 = filt_fn(img1, mask)
    mu00 = mu0 * mu0
    mu11 = mu1 * mu1
    mu01 = mu0 * mu1
    sigma00 = filt_fn(img0**2, mask) - mu00
    sigma11 = filt_fn(img1**2, mask) - mu11
    sigma01 = filt_fn(img0 * img1, mask) - mu01

    # Clip the variances and covariances to valid values.
    # Variance must be non-negative:
    sigma00 = torch.clip(sigma00, min=0)
    sigma11 = torch.clip(sigma11, min=0)
    sigma01 = torch.sign(sigma01) * torch.minimum(torch.sqrt(sigma00 * sigma11), torch.abs(sigma01))

    c1 = (k1 * max_val) ** 2
    c2 = (k2 * max_val) ** 2
    numer = (2 * mu01 + c1) * (2 * sigma01 + c2)
    denom = (mu00 + mu11 + c1) * (sigma00 + sigma11 + c2)
    ssim_map = numer / denom
    ssim = ssim_map.mean()

    return ssim
