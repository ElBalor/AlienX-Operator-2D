"""Space-time isotropic stencil primitives for The Oracle video branch.

This is the 3D generalisation of :class:`oracle.model.IsotropicMessageBlock`.
Nothing here is a convolution. The operator stays an isotropic stencil: each
node gathers a fixed, spherically-symmetric neighbourhood, the edge message is
gated by even angular harmonics of the direction to the neighbour, and a
Gaussian radial kernel sets the falloff. A 3D lattice is used because a video is
a lattice in (time, y, x) exactly as an image is a lattice in (y, x).

The neighbourhood uses the 18 stencil offsets with ``1 <= ||d||^2 <= 2``
(6 axis-aligned + 12 face-diagonal). Corner offsets at ``||d||^2 == 3`` are
excluded because they triple the neighbour count for little extra angular
resolution, and the per-clip attention cost is already the binding constraint.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

# Octahedral + face-diagonal offsets, i.e. every integer offset with squared
# length 1 or 2. Sorted for determinism so checkpoints reload reproducibly.
_OFFSETS_3D: tuple[tuple[int, int, int], ...] = tuple(sorted(
    (dt, dy, dx)
    for dt in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dx in (-1, 0, 1)
    if 1 <= dt * dt + dy * dy + dx * dx <= 2
))


def stencil_offsets_3d() -> tuple[tuple[int, int, int], ...]:
    """Expose the fixed neighbourhood so it can be recorded in run configs."""
    return _OFFSETS_3D


def grid3d(device: torch.device, frames: int, size: int, dilation: int = 1):
    """Build node coordinates and neighbour indices for a (T, S, S) lattice.

    Returns ``coords`` of shape ``[1, T*S*S, 3]`` holding normalised
    ``(time, x, y)`` in ``[-1, 1]``, and ``neighbors`` of shape
    ``[1, T*S*S, 18]`` holding flat node ids. Out-of-range neighbours are
    reflected back into the lattice, matching the image branch, so every node
    has a full neighbourhood and the stencil stays unbiased at the borders.
    """
    if frames < 1 or size < 2:
        raise ValueError("frames must be >= 1 and size must be >= 2")
    if dilation < 1:
        raise ValueError("dilation must be >= 1")

    ids = torch.arange(frames * size * size, device=device).view(1, 1, frames, size, size)
    pad = dilation
    # Replicate the volume and reflect indices so border nodes never fall off.
    padded = F.pad(ids.float(), (pad, pad, pad, pad, pad, pad), mode="replicate").long()[0, 0]

    gathered = torch.stack([
        padded[pad + dt * dilation: pad + dt * dilation + frames,
               pad + dy * dilation: pad + dy * dilation + size,
               pad + dx * dilation: pad + dx * dilation + size].reshape(-1)
        for dt, dy, dx in _OFFSETS_3D
    ], dim=-1).unsqueeze(0)

    axis = torch.linspace(-1.0, 1.0, size, device=device)
    time_axis = (torch.linspace(-1.0, 1.0, frames, device=device)
                 if frames > 1 else torch.zeros(1, device=device))
    tt, yy, xx = torch.meshgrid(time_axis, axis, axis, indexing="ij")
    coords = torch.stack((tt, xx, yy), dim=-1).reshape(1, -1, 3)
    return coords, gathered


def local_frame3d(field: torch.Tensor, coords: torch.Tensor, *, temperature: float = 0.2):
    """Estimate an isotropic local frame for every node of a 3D scalar field.

    ``field`` is ``[B, T, S, S]``. The primary axis is the gradient of the field
    when it is strong enough; otherwise the stencil falls back to the dominant
    eigenvector of the inertia tensor of the field's own mass distribution. That
    fallback is what keeps the operator well-defined on flat regions, mirroring
    ``oracle.model._local_frame``.

    Returns three orthonormal unit vectors ``e1, e2, e3`` of shape ``[B, N, 3]``.
    """
    if field.ndim != 4:
        raise ValueError(f"field must have shape [B,T,S,S], got {tuple(field.shape)}")
    batch, frames, size, _ = field.shape
    spacing = (2.0 / max(frames - 1, 1), 2.0 / max(size - 1, 1), 2.0 / max(size - 1, 1))
    gt, gy, gx = torch.gradient(field, spacing=spacing, dim=(1, 2, 3))
    grad = torch.stack((gt, gx, gy), dim=-1).reshape(batch, -1, 3)
    magnitude = grad.norm(dim=-1, keepdim=True)

    weights = torch.softmax(field.reshape(batch, -1) / temperature, dim=1)
    center = (weights.unsqueeze(-1) * coords).sum(dim=1)
    centered = coords - center[:, None, :]
    covariance = torch.einsum("bn,bni,bnj->bij", weights, centered, centered)
    _, vectors = torch.linalg.eigh(covariance)

    primary = vectors[:, :, -1]
    sign = torch.sign((primary * center).sum(dim=-1, keepdim=True))
    primary = primary * torch.where(sign == 0, torch.ones_like(sign), sign)
    primary = primary[:, None, :].expand(-1, field.shape[1] * size * size, -1)

    scale = magnitude.mean(dim=1, keepdim=True).clamp_min(1e-8)
    use_fallback = magnitude < 0.05 * scale
    direction = torch.where(use_fallback, primary, grad / magnitude.clamp_min(1e-8))
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    # Deterministic reference used only to complete an orthonormal triad.
    reference = torch.zeros_like(direction)
    weakest = direction.abs().argmin(dim=-1)
    reference.scatter_(-1, weakest[..., None], 1.0)
    e2 = torch.cross(direction, reference, dim=-1)
    e2 = e2 / e2.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    e3 = torch.cross(direction, e2, dim=-1)
    e3 = e3 / e3.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return direction, e2, e3


class IsotropicMessageBlock3D(nn.Module):
    """18-neighbour space-time stencil gated by even angular harmonics.

    The 3D angular signature uses the invariant pair
    ``(cos 2a, sin 2a, cos 4a, sin 4a)`` of the azimuth ``a`` in the local
    ``(e2, e3)`` plane plus ``cos``/``sin`` of the elevation angle from ``e1``.
    All terms are built from dot products of unit vectors, so the gate is
    rotation-covariant rather than tied to axis-aligned filters.
    """

    def __init__(self, width: int, sigma_kernel: float = 1.2):
        super().__init__()
        self.sigma_kernel = sigma_kernel
        self.edge = nn.Sequential(nn.Linear(2 * width + 6, width), nn.GELU(),
                                  nn.Linear(width, width))
        self.node = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(),
                                  nn.Linear(width, width))
        self.angular = nn.Linear(6, 1, bias=False)
        self.norm = nn.LayerNorm(width)
        self.res_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, h: torch.Tensor, coords: torch.Tensor, e1: torch.Tensor,
                e2: torch.Tensor, e3: torch.Tensor, neighbor_idx: torch.Tensor,
                sigma: torch.Tensor) -> torch.Tensor:
        batch, nodes, width = h.shape
        count = neighbor_idx.shape[-1]
        idx = neighbor_idx.expand(batch, -1, -1).reshape(batch, -1)

        h_j = torch.gather(h, 1, idx[..., None].expand(-1, -1, width))
        h_j = h_j.view(batch, nodes, count, width)
        c_j = torch.gather(coords, 1, idx[..., None].expand(-1, -1, 3))
        delta = c_j.view(batch, nodes, count, 3) - coords[:, :, None, :]

        # Project the offset into the local orthonormal triad.
        dt = (delta * e1[:, :, None, :]).sum(-1, keepdim=True)
        du = (delta * e2[:, :, None, :]).sum(-1, keepdim=True)
        dv = (delta * e3[:, :, None, :]).sum(-1, keepdim=True)
        mag = torch.sqrt(dt.square() + du.square() + dv.square() + 1e-8)
        mag = mag / sigma[:, :, None, None].clamp_min(1e-8)

        azimuth = torch.atan2(dv, du)
        cos_elev = dt / (mag * sigma[:, :, None, None].clamp_min(1e-8) + 1e-8)
        harmonics = torch.cat((
            torch.cos(2 * azimuth), torch.sin(2 * azimuth),
            torch.cos(4 * azimuth), torch.sin(4 * azimuth),
            cos_elev, torch.cos(4 * azimuth) * cos_elev,
        ), dim=-1)

        radial = torch.exp(-0.5 * (mag / self.sigma_kernel).square())
        weight = torch.sigmoid(self.angular(harmonics)) * radial

        h_i = h[:, :, None, :].expand(-1, -1, count, -1)
        edge = torch.cat((h_i, h_j, mag, dt, du, dv, harmonics[..., :2]), dim=-1)
        messages = self.edge(edge) * weight
        aggregate = messages.sum(dim=2) / weight.sum(dim=2).clamp_min(1e-8)
        update = self.node(torch.cat((h, aggregate), dim=-1))
        return h + self.res_scale * self.norm(update)
