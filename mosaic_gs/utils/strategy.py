import torch
import torch.nn.functional as F


def get_lapla_norm(img, kernel, pool_factor=2):
    img = img.permute(2, 0, 1)
    if pool_factor > 1:
        h, w = img.shape[1:]
        img = F.avg_pool2d(img, pool_factor)
        img = F.interpolate(
            img[None], (h, w), mode="bilinear", align_corners=True
        )[0]
    laplacian_kernel = (
        torch.tensor(
            [[0, 1, 0], [1, -4, 1], [0, 1, 0]], device="cuda", dtype=torch.float32
        )
        .unsqueeze(0)
        .unsqueeze(0)
    )
    laplacian_kernel = laplacian_kernel.repeat(1, img.shape[0], 1, 1)
    laplacian = F.conv2d(img[None], laplacian_kernel, padding="same")
    laplacian_norm = torch.linalg.vector_norm(laplacian, ord=1, dim=1, keepdim=True)
    laplacian_norm[..., :, 0] = 0
    laplacian_norm[..., :, -1] = 0
    laplacian_norm[..., 0, :] = 0
    laplacian_norm[..., -1, :] = 0
    return F.conv2d(laplacian_norm, kernel, padding="same")[0, 0].clamp(0, 1)
