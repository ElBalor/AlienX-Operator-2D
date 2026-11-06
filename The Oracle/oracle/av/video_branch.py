"""Space-time Oracle video branch: isotropic stencil over a (T, y, x) lattice.

The image branch reasons over one (y, x) lattice. A video is the same lattice
with a time axis, so the video branch is the 3D stencil in
:mod:`oracle.av.stencil3d` plus the existing complex QSA. There is no
convolution and no recurrent layer: temporal structure is carried by the
stencil's time-valued offsets and by the phase term in attention, which keeps
the operator built from the same isotropic primitives as the image model.

Inputs are the **same six forensic channels** the image branch consumes. The
dataset is expected to run ``oracle.features.forensic_features`` on each
sampled frame, so a frame means the same thing to both branches and the frozen
image checkpoint stays valid.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..model import ComplexQSA
from .stencil3d import IsotropicMessageBlock3D, grid3d, local_frame3d


class OracleVideoBranch(nn.Module):
    """Attend over a whole clip at once with an isotropic space-time stencil.

    Args:
        width: Channel width of the stencil stack. Divisible by ``heads``.
        blocks: Number of 3D stencil blocks before attention.
        grid_size: Spatial side of the lattice each frame is pooled to.
        max_frames: Upper bound on sampled frames, used to size time coords.
        heads: Attention heads for the complex QSA.
        dropout: Dropout inside QSA.
        frame_features: Optional width of per-frame image-branch embeddings.
            When supplied, the frozen image model's own reading of every frame
            is fused in with a pointwise linear map, so the temporal branch
            never has to rediscover what the image model already knows.
    """

    def __init__(self, width: int = 128, blocks: int = 2, grid_size: int = 8,
                 heads: int = 4, dropout: float = 0.1,
                 frame_features: int | None = 512, time_dilation: int = 1):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        if grid_size < 2:
            raise ValueError("grid_size must be at least 2")
        self.width = width
        self.grid_size = grid_size
        self.time_dilation = max(1, time_dilation)

        # Pointwise channel mixing only: no spatial kernels anywhere.
        self.node_input = nn.Sequential(nn.Linear(6 + 3, width), nn.GELU(), nn.LayerNorm(width))
        self.blocks = nn.ModuleList([IsotropicMessageBlock3D(width) for _ in range(blocks)])
        self.qsa = ComplexQSA(width, heads=heads, dropout=dropout)
        self.pool_query = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.pool_query, std=width ** -0.5)
        self.out_norm = nn.LayerNorm(width)

        self.frame_projection = (nn.Sequential(nn.LayerNorm(frame_features),
                                               nn.Linear(frame_features, width), nn.GELU())
                                 if frame_features else None)

    def forward(self, forensic: torch.Tensor,
                frame_embeddings: torch.Tensor | None = None):
        """Run the clip through the stencil.

        Args:
            forensic: ``[B, T, 6, H, W]`` per-frame forensic maps.
            frame_embeddings: optional ``[B, T, D]`` frozen image-branch
                penultimate features for the same frames.

        Returns:
            ``(embedding, tokens)`` with shapes ``[B, width]`` and
            ``[B, T*S*S, width]``. The tokens are what the fusion stage
            cross-attends over, so audio can look at specific frames.
        """
        if forensic.ndim != 5 or forensic.shape[2] != 6:
            raise ValueError(f"forensic must be [B,T,6,H,W], got {tuple(forensic.shape)}")
        batch, frames = forensic.shape[0], forensic.shape[1]
        size = self.grid_size

        grid = F.adaptive_avg_pool2d(
            forensic.float().reshape(batch * frames, 6, *forensic.shape[-2:]),
            (size, size),
        ).reshape(batch, frames, 6, size, size)

        coords, neighbors = grid3d(grid.device, frames, size, self.time_dilation)
        coords = coords.expand(batch, -1, -1)

        # The stencil's frame field is the primary forensic channel, matching the
        # image branch, which keys its local frame off the high-pass magnitude.
        field = grid[:, :, 0]
        e1, e2, e3 = local_frame3d(field, coords)

        idx = neighbors.expand(batch, -1, -1).reshape(batch, -1)
        points = torch.gather(coords, 1, idx[..., None].expand(-1, -1, 3))
        points = points.view(batch, size * size * frames, -1, 3)
        sigma = (points - coords[:, :, None, :]).norm(dim=-1).mean(dim=-1).clamp_min(1e-6)

        tokens = grid.reshape(batch, frames, 6, size * size).permute(0, 1, 3, 2)
        tokens = tokens.reshape(batch, frames * size * size, 6)
        h = self.node_input(torch.cat((tokens, coords), dim=-1))

        for block in self.blocks:
            h = block(h, coords, e1, e2, e3, neighbors, sigma)

        # Phase for complex attention is the azimuth of the local frame, the
        # same construction the image branch uses on its 2D frame.
        azimuth = torch.atan2(e3[..., 1], e2[..., 1])
        h = self.qsa(h, azimuth)

        weights = torch.softmax((h * self.pool_query).sum(-1) / math.sqrt(h.shape[-1]), dim=-1)
        pooled = (h * weights[..., None]).sum(dim=1)

        if self.frame_projection is not None and frame_embeddings is not None:
            pooled = pooled + self.frame_projection(frame_embeddings).mean(dim=1)

        return self.out_norm(pooled), h
