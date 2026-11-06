"""Oracle audio branch: the 2D isotropic stencil over a time-frequency lattice.

A spectrogram is a lattice in (time, frequency) exactly as an image is a lattice
in (y, x). So audio reuses the *original* image primitives — the 24-neighbour
``IsotropicMessageBlock``, the gradient local frame, and ``ComplexQSA`` — rather
than introducing a convolutional spectrogram encoder. The only new part is how
the input channels are built (:mod:`oracle.av.audio_features`).

This keeps one geometry story across all three modalities: a field on a lattice,
an isotropic stencil, harmonic gating, phase-coupled attention.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..model import ComplexQSA, IsotropicMessageBlock, _grid, _local_frame


class OracleAudioBranch(nn.Module):
    """Isotropic stencil over a pooled time-frequency field.

    Args:
        in_channels: Number of audio evidence channels produced by
            ``oracle.av.audio_features.audio_evidence``.
        width: Stencil channel width.
        blocks: Number of 2D stencil blocks.
        freq_bins / time_bins: Lattice size the spectrogram is pooled to. The
            24-neighbour stencil needs at least 8 on the smaller axis.
        heads / dropout: Complex QSA configuration.
    """

    def __init__(self, in_channels: int = 5, width: int = 128, blocks: int = 3,
                 freq_bins: int = 16, time_bins: int = 24, heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        if min(freq_bins, time_bins) < 8:
            raise ValueError("both lattice axes must be >= 8 for reflected stencils")
        self.width = width
        self.freq_bins, self.time_bins = freq_bins, time_bins

        # Pointwise linear on per-node channel vectors; no spatial kernels.
        # Two extra inputs are the node's (x, y) coordinates on the lattice.
        self.node_input = nn.Sequential(nn.Linear(in_channels + 2, width),
                                        nn.GELU(), nn.LayerNorm(width))
        self.blocks = nn.ModuleList([IsotropicMessageBlock(width) for _ in range(blocks)])
        self.qsa = ComplexQSA(width, heads=heads, dropout=dropout)
        self.pool_query = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.pool_query, std=width ** -0.5)
        self.out_norm = nn.LayerNorm(width)

    def forward(self, evidence: torch.Tensor):
        """Run one spectrogram through the stencil.

        Args:
            evidence: ``[B, C, F, T]`` audio evidence field.

        Returns:
            ``(embedding, tokens)`` — ``[B, width]`` and
            ``[B, F*T_bins, width]``. Tokens let the fusion stage attend over
            specific time-frequency regions instead of one pooled vector.
        """
        if evidence.ndim != 4:
            raise ValueError(f"evidence must be [B,C,F,T], got {tuple(evidence.shape)}")
        batch = evidence.shape[0]
        fy, tx = self.freq_bins, self.time_bins

        grid = F.adaptive_avg_pool2d(evidence.float(), (fy, tx))
        coords, neighbors = _grid(grid.device, fy, max(1, min(fy, tx) // 16)) \
            if fy == tx else _rect_grid(grid.device, fy, tx, max(1, min(fy, tx) // 16))
        coords = coords.expand(batch, -1, -1)

        # Local frame follows the strongest low-frequency evidence, i.e. the
        # first channel (log-mel), mirroring the image branch's use of high-pass
        # magnitude as its frame field.
        field = grid[:, 0]
        e1, e2 = _local_frame(field, coords)

        idx = neighbors.expand(batch, -1, -1).reshape(batch, -1)
        points = torch.gather(coords, 1, idx[..., None].expand(-1, -1, 2))
        points = points.view(batch, fy * tx, -1, 2)
        sigma = (points - coords[:, :, None, :]).norm(dim=-1).mean(dim=-1).clamp_min(1e-6)
        depth = torch.zeros((batch, fy * tx), device=grid.device, dtype=grid.dtype)

        nodes = grid.flatten(2).transpose(1, 2)
        h = self.node_input(torch.cat((nodes, coords), dim=-1))
        for block in self.blocks:
            h = block(h, coords, e1, e2, neighbors, sigma, depth)

        phase = torch.atan2(e1[..., 1], e1[..., 0])
        h = self.qsa(h, phase)

        weights = torch.softmax((h * self.pool_query).sum(-1) / math.sqrt(h.shape[-1]), dim=-1)
        pooled = (h * weights[..., None]).sum(dim=1)
        return self.out_norm(pooled), h


def _rect_grid(device: torch.device, height: int, width: int, dilation: int):
    """Same construction as ``oracle.model._grid`` for a non-square lattice.

    ``oracle.model._grid`` assumes a square image. A spectrogram is
    (freq_bins x time_bins) and is usually not square, so this repeats the
    reflected-neighbour construction with independent axis lengths.
    """
    offsets = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)
               if (dy or dx) and dy * dy + dx * dx <= 8]
    ids = torch.arange(height * width, device=device).view(1, 1, height, width)
    pad = 2 * dilation
    padded = F.pad(ids.float(), (pad, pad, pad, pad), mode="reflect").long()[0, 0]
    neighbors = torch.stack([
        padded[pad + dy * dilation: pad + dy * dilation + height,
               pad + dx * dilation: pad + dx * dilation + width].reshape(-1)
        for dy, dx in offsets
    ], dim=-1).unsqueeze(0)

    axis_y = torch.linspace(-1.0, 1.0, height, device=device)
    axis_x = torch.linspace(-1.0, 1.0, width, device=device)
    yy, xx = torch.meshgrid(axis_y, axis_x, indexing="ij")
    coords = torch.stack((xx, yy), dim=-1).reshape(1, height * width, 2)
    return coords, neighbors
