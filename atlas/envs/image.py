"""Batched torch version of ``openpi_client.image_tools.resize_with_pad``."""

import torch
import torch.nn.functional as F


def resize_with_pad(images: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """uint8 [B, H, W, C] -> uint8 [B, height, width, C], aspect ratio kept, zero padded."""
    if images.shape[1] == height and images.shape[2] == width:
        return images
    h, w = images.shape[1:3]
    ratio = max(w / width, h / height)
    new_h, new_w = max(1, int(h / ratio)), max(1, int(w / ratio))
    x = images.permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False, antialias=True)
    x = x.round().clamp_(0, 255)
    pad_h, pad_w = height - new_h, width - new_w
    x = F.pad(x, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2), value=0)
    return x.permute(0, 2, 3, 1).to(torch.uint8)
