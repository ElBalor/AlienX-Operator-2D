"""Deterministic six-channel forensic feature construction.

The channels are research inputs, not proof that an image is manipulated.
All operations are fixed and use only the current image; no dataset-wide
statistics are estimated here.
"""

from __future__ import annotations

import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageChops


def jpeg_error_level(image: Image.Image, quality: int = 90) -> torch.Tensor:
    """Return grayscale JPEG recompression difference in [0, 1], shape 1xHxW."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, subsampling=0, optimize=False)
    buffer.seek(0)
    with Image.open(buffer) as recompressed:
        difference = ImageChops.difference(image, recompressed.convert("RGB")).convert("L")
        values = np.asarray(difference, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(values[None, ...])


def _rms_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    scale = x.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(eps)
    return (x / scale).clamp(-8.0, 8.0)


def _dct_energy(gray: torch.Tensor, block: int = 8) -> torch.Tensor:
    """Block-DCT non-DC energy map, expanded back to image resolution."""
    _, _, height, width = gray.shape
    pad_h, pad_w = (-height) % block, (-width) % block
    padded = F.pad(gray, (0, pad_w, 0, pad_h), mode="replicate")
    patches = padded.unfold(2, block, block).unfold(3, block, block)
    n = torch.arange(block, device=gray.device, dtype=gray.dtype)
    basis = torch.cos((torch.pi / block) * (n[:, None] + 0.5) * n[None, :])
    basis[0] *= (1.0 / block) ** 0.5
    basis[1:] *= (2.0 / block) ** 0.5
    coeff = torch.einsum("iu,bchwuv,jv->bchwij", basis, patches, basis)
    freq = torch.arange(block, device=gray.device)
    keep = (freq[:, None] + freq[None, :]) >= 2
    energy = coeff.square().masked_fill(~keep, 0.0).mean(dim=(-2, -1)).sqrt()
    energy = F.interpolate(energy, size=padded.shape[-2:], mode="nearest")
    return energy[..., :height, :width]


def forensic_features(rgb: torch.Tensor, ela: torch.Tensor) -> torch.Tensor:
    """Build [B,6,H,W] from RGB [B,3,H,W] and JPEG ELA [B,1,H,W].

    Channel order: high-pass magnitude, non-DC block-DCT energy, local
    luminance variance, R-G, B-G, JPEG recompression difference.
    """
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError(f"rgb must have shape [B,3,H,W], got {tuple(rgb.shape)}")
    if ela.shape != (rgb.shape[0], 1, rgb.shape[2], rgb.shape[3]):
        raise ValueError("ela must have shape [B,1,H,W] matching rgb")
    rgb = rgb.float().clamp(0.0, 1.0)
    ela = ela.to(device=rgb.device, dtype=rgb.dtype)
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    gray = 0.299 * r + 0.587 * g + 0.114 * b

    smooth = F.avg_pool2d(F.pad(gray, (1, 1, 1, 1), mode="reflect"), 3, stride=1)
    highpass = (gray - smooth).abs()
    dct = _dct_energy(gray)
    mean = F.avg_pool2d(F.pad(gray, (3, 3, 3, 3), mode="reflect"), 7, stride=1)
    second = F.avg_pool2d(F.pad(gray.square(), (3, 3, 3, 3), mode="reflect"), 7, stride=1)
    local_var = (second - mean.square()).clamp_min(0.0).sqrt()

    channels = torch.cat((
        _rms_normalize(highpass),
        _rms_normalize(dct),
        _rms_normalize(local_var),
        ((r - g) / 0.25).clamp(-4.0, 4.0),
        ((b - g) / 0.25).clamp(-4.0, 4.0),
        _rms_normalize(ela),
    ), dim=1)
    return channels
