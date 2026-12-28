"""The three stencil branches: image, video, audio.



All three are the same operator over a different lattice, and all three take

their local frame from the **physical field** of the modality:



* image / video  luminance, ``0.299 R + 0.587 G + 0.114 B``. The scene defines

  the directions; the six forensic channels ride along as transported slots,

  exactly as ``grad psi_r, grad psi_i`` ride along a ``|psi|^2`` frame in the

  Gross-Pitaevskii operator. Building the frame from a derived residual (a

  high-pass map) would fall back to the global inertia vector on every flat

  region and quietly turn the angular gate into a fixed filter.

* audio  the log-mel field itself, which *is* the physical acoustic field.



After the stencil stack and phase attention, each branch runs the thermal delta

scan along a field-aligned sweep and pools to an embedding.

"""



from __future__ import annotations



import math



import torch

import torch.nn.functional as F

from torch import nn



from .stencil import (ComplexQSA, IsotropicMessageBlock, IsotropicMessageBlock3D,

                      ThermalDeltaScan, gated_attention_pool, grid2d, grid3d,

                      local_frame2d, local_frame3d, smooth_direction,
                      sweep_weights)



# Constant physical depth z = alpha * ln(R_phys / sigma_0), the design choice that

# makes absolute scale invisible to the operator (AlienX 2D paper, section 7.1).

_DEPTH = 0.5 * math.log(0.25 / 0.1)





def _luminance(rgb: torch.Tensor) -> torch.Tensor:

    return 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]





def _frame_position(coords: torch.Tensor, axes) -> torch.Tensor:

    """Node position expressed in its own frame.



    Absolute ``(x, y)`` in the node features would break rotation equivariance:

    a 90-degree turn sends ``(x, y)`` to ``(-y, x)``, which is a different input

    at every node. Projecting onto the local frame instead gives a coordinate

    that rotates with the field and therefore does not change - the same reason

    the edge offsets are projected rather than fed raw.

    """

    return torch.stack([(coords * axis).sum(dim=-1) for axis in axes], dim=-1)





def _sigma(coords: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:

    """Mean distance to the stencil neighbours, per node."""

    batch, nodes = coords.shape[0], coords.shape[1]

    idx = neighbors.expand(batch, -1, -1).reshape(batch, -1)

    points = torch.gather(coords, 1, idx[..., None].expand(-1, -1, coords.shape[-1]))

    points = points.view(batch, nodes, -1, coords.shape[-1])

    return (points - coords[:, :, None, :]).norm(dim=-1).mean(dim=-1).clamp_min(1e-6)





class OracleImageBranch(nn.Module):

    """24-neighbour stencil over one (y, x) lattice."""



    def __init__(self, width: int = 128, blocks: int = 3, grid_size: int = 24,

                 heads: int = 4, dropout: float = 0.1, delta_dim: int = 64,

                 rgb_channels: int = 3, forensic_channels: int = 6):

        super().__init__()

        if width % heads:

            raise ValueError("width must be divisible by heads")

        if grid_size < 3:

            raise ValueError("grid_size must be at least 3")

        self.width = width

        self.grid_size = grid_size

        channels = rgb_channels + forensic_channels

        self.node_input = nn.Sequential(nn.Linear(channels + 3, width),

                                        nn.GELU(), nn.LayerNorm(width))

        self.blocks = nn.ModuleList([IsotropicMessageBlock(width) for _ in range(blocks)])

        self.qsa = ComplexQSA(width, heads=heads, dropout=dropout)

        self.delta = (ThermalDeltaScan(width, delta_dim=delta_dim)

                      if delta_dim > 0 else None)

        self.pool_query = nn.Parameter(torch.empty(width))

        nn.init.normal_(self.pool_query, std=width ** -0.5)

        self.out_norm = nn.LayerNorm(width)



    def _encode(self, rgb: torch.Tensor, forensic: torch.Tensor):

        if rgb.ndim != 4 or forensic.ndim != 4:

            raise ValueError("expected rgb [B,3,H,W] and forensic [B,6,H,W]")

        batch = rgb.shape[0]

        size = self.grid_size

        rgb_grid = F.adaptive_avg_pool2d(rgb.float(), (size, size))

        forensic_grid = F.adaptive_avg_pool2d(forensic.float(), (size, size))



        coords, neighbors = grid2d(rgb.device, size, size, max(1, size // 16))

        coords = coords.expand(batch, -1, -1)



        e1, e2 = local_frame2d(_luminance(rgb_grid), coords)

        sigma = _sigma(coords, neighbors)

        nodes = torch.cat((rgb_grid, forensic_grid), dim=1).flatten(2).transpose(1, 2)

        depth = torch.full((batch, size * size, 1), _DEPTH,

                           device=rgb.device, dtype=nodes.dtype)

        h = self.node_input(torch.cat((nodes, _frame_position(coords, (e1, e2)), depth),

                                      dim=-1))



        energy = None

        for block in self.blocks:

            h, energy = block(h, coords, e1, e2, neighbors, sigma, depth.squeeze(-1),

                              return_energy=True)



        phase = torch.atan2(e1[..., 1], e1[..., 0])

        h = self.qsa(h, phase)

        if self.delta is not None:

            sweep = smooth_direction(e1, neighbors)
            h = self.delta(h, sweep_weights(coords, sweep, 1, self.delta.levels), energy)

        return h, coords, e1



    def forward(self, rgb: torch.Tensor, forensic: torch.Tensor) -> torch.Tensor:

        h, _, _ = self._encode(rgb, forensic)

        return self.out_norm(gated_attention_pool(h, self.pool_query))



    # Compatibility with the audiovisual model, which scores frames one by one.

    forward_penultimate = forward



    def classify_embedding(self, embedding: torch.Tensor) -> torch.Tensor:

        raise NotImplementedError("classification lives in OracleMultimodal")





class OracleVideoBranch(nn.Module):

    """18-neighbour space-time stencil over a (T, y, x) lattice."""



    def __init__(self, width: int = 128, blocks: int = 2, grid_size: int = 8,

                 heads: int = 4, dropout: float = 0.1, delta_dim: int = 64,

                 time_dilation: int = 1):

        super().__init__()

        if width % heads:

            raise ValueError("width must be divisible by heads")

        if grid_size < 3:

            raise ValueError("grid_size must be at least 3")

        self.width = width

        self.grid_size = grid_size

        self.time_dilation = max(1, time_dilation)

        self.node_input = nn.Sequential(nn.Linear(9 + 3 + 1, width), nn.GELU(),

                                        nn.LayerNorm(width))

        self.blocks = nn.ModuleList([IsotropicMessageBlock3D(width) for _ in range(blocks)])

        self.qsa = ComplexQSA(width, heads=heads, dropout=dropout)

        self.delta = (ThermalDeltaScan(width, delta_dim=delta_dim)

                      if delta_dim > 0 else None)

        self.pool_query = nn.Parameter(torch.empty(width))

        nn.init.normal_(self.pool_query, std=width ** -0.5)

        self.out_norm = nn.LayerNorm(width)



    def _encode(self, rgb: torch.Tensor, forensic: torch.Tensor):

        if rgb.ndim != 5 or rgb.shape[2] != 3:

            raise ValueError(f"rgb must be [B,T,3,H,W], got {tuple(rgb.shape)}")

        if forensic.shape[:2] != rgb.shape[:2]:

            raise ValueError("forensic must match rgb in batch and frames")

        batch, frames = rgb.shape[0], rgb.shape[1]

        size = self.grid_size



        rgb_grid = F.adaptive_avg_pool2d(

            rgb.float().reshape(batch * frames, 3, *rgb.shape[-2:]), (size, size)

        ).reshape(batch, frames, 3, size, size)

        forensic_grid = F.adaptive_avg_pool2d(

            forensic.float().reshape(batch * frames, 6, *forensic.shape[-2:]), (size, size)

        ).reshape(batch, frames, 6, size, size)



        coords, neighbors = grid3d(rgb.device, frames, size,

                                   dilation=max(1, size // 16),

                                   time_dilation=self.time_dilation)

        coords = coords.expand(batch, -1, -1)



        e1, e2, e3 = local_frame3d(rgb_grid[:, :, 0] * 0.299 + rgb_grid[:, :, 1] * 0.587

                                   + rgb_grid[:, :, 2] * 0.114, coords)

        sigma = _sigma(coords, neighbors)



        nodes = torch.cat((rgb_grid, forensic_grid), dim=2)

        nodes = nodes.reshape(batch, frames, 9, size * size).permute(0, 1, 3, 2)

        nodes = nodes.reshape(batch, frames * size * size, 9)

        depth = torch.full((batch, frames * size * size, 1), _DEPTH,

                           device=rgb.device, dtype=nodes.dtype)

        h = self.node_input(torch.cat((nodes, _frame_position(coords, (e1, e2, e3)),

                                       depth), dim=-1))



        energy = None

        for block in self.blocks:

            h, energy = block(h, coords, e1, e2, e3, neighbors, sigma,

                              return_energy=True)



        phase = torch.atan2(e3[..., 1], e2[..., 1])

        h = self.qsa(h, phase)

        if self.delta is not None:

            sweep = smooth_direction(e1, neighbors)
            h = self.delta(h, sweep_weights(coords, sweep, frames, self.delta.levels), energy)

        return h, batch, frames, size



    def forward_sequence(self, rgb: torch.Tensor, forensic: torch.Tensor):

        """Per-frame pooled sequence ``[B,T,width]`` plus node tokens."""

        h, batch, frames, size = self._encode(rgb, forensic)

        return self.out_norm(h.view(batch, frames, size * size, self.width).mean(dim=2)), h



    def forward(self, rgb: torch.Tensor, forensic: torch.Tensor):

        """Whole-clip embedding ``[B,width]`` plus node tokens."""

        h, batch, frames, size = self._encode(rgb, forensic)

        return self.out_norm(gated_attention_pool(h, self.pool_query)), h





class OracleAudioBranch(nn.Module):

    """24-neighbour stencil over a (frequency, time) spectrogram lattice."""



    def __init__(self, in_channels: int = 5, width: int = 128, blocks: int = 3,

                 freq_bins: int = 16, time_bins: int = 32, heads: int = 4,

                 dropout: float = 0.1, delta_dim: int = 64):

        super().__init__()

        if width % heads:

            raise ValueError("width must be divisible by heads")

        if min(freq_bins, time_bins) < 3:

            raise ValueError("both lattice axes must be at least 3")

        self.width = width

        self.freq_bins, self.time_bins = freq_bins, time_bins

        self.node_input = nn.Sequential(nn.Linear(in_channels + 3, width),

                                        nn.GELU(), nn.LayerNorm(width))

        self.blocks = nn.ModuleList([IsotropicMessageBlock(width) for _ in range(blocks)])

        self.qsa = ComplexQSA(width, heads=heads, dropout=dropout)

        self.delta = (ThermalDeltaScan(width, delta_dim=delta_dim)

                      if delta_dim > 0 else None)

        self.pool_query = nn.Parameter(torch.empty(width))

        nn.init.normal_(self.pool_query, std=width ** -0.5)

        self.out_norm = nn.LayerNorm(width)



    def _encode(self, evidence: torch.Tensor):

        if evidence.ndim != 4:

            raise ValueError(f"evidence must be [B,C,F,T], got {tuple(evidence.shape)}")

        batch = evidence.shape[0]

        fy, tx = self.freq_bins, self.time_bins



        grid = F.adaptive_avg_pool2d(evidence.float(), (fy, tx))

        coords, neighbors = grid2d(grid.device, fy, tx, max(1, min(fy, tx) // 16))

        coords = coords.expand(batch, -1, -1)



        e1, e2 = local_frame2d(grid[:, 0], coords)

        sigma = _sigma(coords, neighbors)

        depth = torch.full((batch, fy * tx, 1), _DEPTH,

                           device=grid.device, dtype=grid.dtype)

        nodes = grid.flatten(2).transpose(1, 2)

        h = self.node_input(torch.cat((nodes, _frame_position(coords, (e1, e2)), depth),

                                      dim=-1))



        energy = None

        for block in self.blocks:

            h, energy = block(h, coords, e1, e2, neighbors, sigma, depth.squeeze(-1),

                              return_energy=True)



        phase = torch.atan2(e1[..., 1], e1[..., 0])

        h = self.qsa(h, phase)

        if self.delta is not None:

            sweep = smooth_direction(e1, neighbors)
            h = self.delta(h, sweep_weights(coords, sweep, 1, self.delta.levels), energy)

        return h, batch, fy, tx



    def forward_sequence(self, evidence: torch.Tensor):

        """Pool the frequency axis per time bin: ``[B,T_bins,width]``."""

        h, batch, fy, tx = self._encode(evidence)

        return self.out_norm(h.view(batch, fy, tx, self.width).mean(dim=1)), h



    def forward(self, evidence: torch.Tensor):

        h, batch, fy, tx = self._encode(evidence)

        return self.out_norm(gated_attention_pool(h, self.pool_query)), h

