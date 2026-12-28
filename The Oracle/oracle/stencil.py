"""Isotropic stencil primitives for The Oracle.

One geometry story for every modality. A modality is a *field sampled on a
lattice* — (y, x) for an image, (time, y, x) for a video, (frequency, time) for
audio — and the operator is always the same:

1. Each node gathers a fixed spherically-symmetric neighbourhood
   (24 offsets at ``||d||^2 <= 8`` in 2D, 18 at ``1 <= ||d||^2 <= 2`` in 3D).
2. A local orthonormal frame ``(e1, e2[, e3])`` is built at every node from the
   gradient of the *physical* field, with a deterministic inertia-tensor fallback
   where the gradient vanishes.
3. Every offset is projected into that frame, so the geometry the network sees
   is relative to the node and cancels under a global rotation.
4. The message is gated by even angular harmonics of the direction to the
   neighbour (``cos 2a, sin 2a, cos 4a, sin 4a``) and a Gaussian radial taper,
   then aggregated as a weighted mean.

There is no convolution anywhere: the operator never multiplies a kernel over a
fixed pixel window. It is defined by ``||x_j - x_i|| / sigma_i``, so the same
operator applies at any resolution, rotation or sampling — which is what "the
grid cannot collapse" means.

Two mixers sit on top of the stencil stack:

* :class:`ComplexQSA` — attention whose score depends on the *phase difference*
  between node frames, ``Re*cos(dphi) + Im*sin(dphi)``. Two nodes with similar
  features but opposite frame orientations do not attract.
* :class:`ThermalDeltaScan` — a gated delta-rule scan whose decay is driven by
  each node's thermal state, i.e. the leaky integral of its own message energy.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

# --------------------------------------------------------------------- lattices


def iso_offsets_2d() -> list[tuple[int, int]]:
    """The 24 integer offsets inside a disc of radius ``sqrt(8)``."""
    return [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)
            if (dy or dx) and dy * dy + dx * dx <= 8]


def iso_offsets_3d() -> tuple[tuple[int, int, int], ...]:
    """The 18 integer offsets with squared length 1 or 2 (space-time)."""
    return tuple(sorted(
        (dt, dy, dx)
        for dt in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if 1 <= dt * dt + dy * dy + dx * dx <= 2
    ))


ISO_2D = iso_offsets_2d()
ISO_3D = iso_offsets_3d()


def grid2d(device: torch.device, height: int, width: int, dilation: int = 1):
    """Node coordinates and reflected neighbour ids for a 2D lattice.

    Returns ``coords`` ``[1, H*W, 2]`` in ``[-1, 1]`` ordered (x, y) and
    ``neighbors`` ``[1, H*W, 24]``. Reflection keeps every border node at a full
    neighbourhood, so the stencil is unbiased at the edges.
    """
    if height < 3 or width < 3:
        raise ValueError("2D lattice axes must be at least 3")
    if dilation < 1:
        raise ValueError("dilation must be >= 1")
    pad = 2 * dilation
    ids = torch.arange(height * width, device=device).view(1, 1, height, width)
    padded = F.pad(ids.float(), (pad, pad, pad, pad), mode="reflect").long()[0, 0]
    neighbors = torch.stack([
        padded[pad + dy * dilation: pad + dy * dilation + height,
               pad + dx * dilation: pad + dx * dilation + width].reshape(-1)
        for dy, dx in ISO_2D
    ], dim=-1).unsqueeze(0)

    axis_y = torch.linspace(-1.0, 1.0, height, device=device)
    axis_x = torch.linspace(-1.0, 1.0, width, device=device)
    yy, xx = torch.meshgrid(axis_y, axis_x, indexing="ij")
    coords = torch.stack((xx, yy), dim=-1).reshape(1, height * width, 2)
    return coords, neighbors


def grid3d(device: torch.device, frames: int, size: int, dilation: int = 1,
           time_dilation: int | None = None):
    """Node coordinates and reflected neighbours for a ``(T, S, S)`` lattice.

    Time and space share one ``[-1, 1]`` box: one frame is one stencil step,
    because the clip sampler already takes a fixed number of frames per clip, so
    frame rate has been normalised away before the operator sees anything.
    ``time_dilation`` still lets the temporal support be set independently.
    """
    if frames < 1 or size < 3:
        raise ValueError("frames must be >= 1 and size must be >= 3")
    if dilation < 1:
        raise ValueError("dilation must be >= 1")
    if time_dilation is None:
        time_dilation = dilation

    ids = torch.arange(frames * size * size, device=device).view(1, 1, frames, size, size)
    pad_t, pad = 1 + 2 * max(time_dilation, dilation), 2 * dilation
    padded = F.pad(ids.float(), (pad, pad, pad, pad, pad_t, pad_t),
                   mode="replicate").long()[0, 0]

    gathered = torch.stack([
        padded[pad_t + dt * time_dilation: pad_t + dt * time_dilation + frames,
               pad + dy * dilation: pad + dy * dilation + size,
               pad + dx * dilation: pad + dx * dilation + size].reshape(-1)
        for dt, dy, dx in ISO_3D
    ], dim=-1).unsqueeze(0)

    axis = torch.linspace(-1.0, 1.0, size, device=device)
    time_axis = (torch.linspace(-1.0, 1.0, frames, device=device)
                 if frames > 1 else torch.zeros(1, device=device))
    tt, yy, xx = torch.meshgrid(time_axis, axis, axis, indexing="ij")
    coords = torch.stack((tt, xx, yy), dim=-1).reshape(1, -1, 3)
    return coords, gathered


# ---------------------------------------------------------------- local frames


def local_frame2d(field: torch.Tensor, coords: torch.Tensor,
                  temperature: float = 0.2, threshold: float = 0.05):
    """Per-node orthonormal frame of a 2D scalar field.

    ``e1`` is the normalised field gradient where the gradient is strong; where
    it is not, the frame falls back to the dominant eigenvector of the field's
    own inertia tensor, with the eigenvector sign anchored to the field's
    weighted centroid so the frame is a deterministic function of the data.

    Returns ``(e1, e2)`` of shape ``[B, N, 2]``.
    """
    if field.ndim != 3:
        raise ValueError(f"field must be [B,H,W], got {tuple(field.shape)}")
    batch, height, width = field.shape
    spacing = (2.0 / max(height - 1, 1), 2.0 / max(width - 1, 1))
    gy, gx = torch.gradient(field, spacing=spacing, dim=(-2, -1))
    grad = torch.stack((gx, gy), dim=-1).reshape(batch, -1, 2)
    magnitude = grad.norm(dim=-1, keepdim=True)

    weights = torch.softmax(field.flatten(1) / temperature, dim=1)
    center = (weights.unsqueeze(-1) * coords).sum(dim=1)
    centered = coords - center[:, None, :]
    covariance = torch.einsum("bn,bni,bnj->bij", weights, centered, centered)
    _, vectors = torch.linalg.eigh(covariance)
    fallback = vectors[:, :, -1]
    sign = torch.sign((fallback * center).sum(dim=-1, keepdim=True))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    fallback = (fallback * sign)[:, None, :].expand(-1, field.shape[1] * field.shape[2], -1)

    scale = magnitude.mean(dim=1, keepdim=True).clamp_min(1e-8)
    use_fallback = magnitude < threshold * scale
    direction = torch.where(use_fallback, fallback, grad / magnitude.clamp_min(1e-8))
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    perpendicular = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
    return direction, perpendicular


def local_frame3d(field: torch.Tensor, coords: torch.Tensor,
                  temperature: float = 0.2, threshold: float = 0.05):
    """Per-node orthonormal triad of a ``[B,T,S,S]`` field.

    Returns ``(e1, e2, e3)`` of shape ``[B, N, 3]`` with ``e1`` the field
    direction (gradient, or inertia-tensor fallback) and ``(e2, e3)`` an
    orthonormal completion built from the axes ``e1`` leans on least.
    """
    if field.ndim != 4:
        raise ValueError(f"field must be [B,T,S,S], got {tuple(field.shape)}")
    batch, frames, size, _ = field.shape
    spacing = (2.0 / max(frames - 1, 1), 2.0 / max(size - 1, 1), 2.0 / max(size - 1, 1))
    if frames > 1:
        gt, gy, gx = torch.gradient(field, spacing=spacing, dim=(1, 2, 3))
    else:
        # A single frame has no temporal neighbour: the temporal component of the
        # frame direction is exactly zero, not an error.
        gy, gx = torch.gradient(field, spacing=spacing[1:], dim=(2, 3))
        gt = torch.zeros_like(field)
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
    primary = primary[:, None, :].expand(-1, frames * size * size, -1)

    scale = magnitude.mean(dim=1, keepdim=True).clamp_min(1e-8)
    use_fallback = magnitude < threshold * scale
    direction = torch.where(use_fallback, primary, grad / magnitude.clamp_min(1e-8))
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    reference = torch.zeros_like(direction)
    weakest = direction.abs().argmin(dim=-1)
    reference.scatter_(-1, weakest[..., None], 1.0)
    e2 = torch.cross(direction, reference, dim=-1)
    e2 = e2 / e2.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    e3 = torch.cross(direction, e2, dim=-1)
    e3 = e3 / e3.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return direction, e2, e3


def smooth_direction(direction: torch.Tensor, neighbors: torch.Tensor,
                     stencil_weight: float = 1.0) -> torch.Tensor:
    """Average a per-node direction over the stencil neighbourhood.

    A raw gradient direction is noise-dominated wherever the field is nearly
    flat, so a sub-pixel resampling of the input can rotate it arbitrarily. That
    barely matters for the message offsets, because they only enter as distances
    and harmonics, but it matters for anything that depends on *where* a node
    sits along the field. Averaging over the neighbourhood gives the direction
    of the local field patch rather than of a single noisy derivative.
    """
    batch, nodes, dim = direction.shape
    idx = neighbors.expand(batch, -1, -1).reshape(batch, -1)
    gathered = torch.gather(direction, 1, idx[..., None].expand(-1, -1, dim))
    gathered = gathered.view(batch, nodes, -1, dim)
    mean = gathered.mean(dim=2) + stencil_weight * direction
    return F.normalize(mean, dim=-1)


def sweep_weights(coords: torch.Tensor, e1: torch.Tensor, frames: int,
                  levels: int) -> torch.Tensor:
    """Soft assignment of every node to the wavefronts of the scan.

    The wavefront coordinate is the projection ``s_i = x_i . e1_i``. Under a
    rotation the coordinates and the frame rotate together, so ``s`` is unchanged
    by construction and the sweep travels along the field, not across the raster.

    The assignment is *soft* (a Gaussian kernel over shell centres) on purpose.
    A hard one-hot or an argsort is piecewise constant in ``s``: a node crossing
    a shell boundary under an arbitrarily small resampling perturbation produces
    a jump that the delta-rule state then amplifies. A smooth kernel makes the
    whole scan a continuous function of the geometry, which is what keeps the
    measured rotation error at the resampling floor instead of above it.

    Returns ``[B, N, frames*levels]`` weights that sum to one over the groups.
    """
    projection = (coords * e1).sum(dim=-1)
    # |projection| <= sqrt(2) on a square lattice; 1.6 is a safe half-width.
    span = 3.2
    centres = torch.linspace(-span / 2, span / 2, levels, device=coords.device,
                             dtype=projection.dtype)
    width = max(span / levels, 1e-3)
    logits = -((projection[..., None] - centres).square()) / (2.0 * width * width)
    weights = torch.softmax(logits, dim=-1)                    # [B,N,levels]
    if frames == 1:
        return weights

    batch, nodes, _ = weights.shape
    per_frame = nodes // frames
    frame_index = torch.arange(frames, device=coords.device).repeat_interleave(per_frame)
    full = weights.new_zeros(batch, nodes, frames * levels)
    offsets = (frame_index[None, :] * levels)[..., None] + torch.arange(
        levels, device=coords.device)[None, None, :]
    full.scatter_(2, offsets.expand(batch, -1, -1), weights)
    return full


# ----------------------------------------------------------------- stencil MLP


class IsotropicMessageBlock(nn.Module):
    """24-neighbour radial messages gated by even angular harmonics (2D)."""

    def __init__(self, width: int, sigma_kernel: float = 1.2):
        super().__init__()
        self.sigma_kernel = sigma_kernel
        self.edge = nn.Sequential(nn.Linear(2 * width + 4, width), nn.GELU(),
                                  nn.Linear(width, width))
        self.node = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(),
                                  nn.Linear(width, width))
        self.angular = nn.Linear(4, 1, bias=False)
        self.norm = nn.LayerNorm(width)
        self.res_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, h, coords, e1, e2, neighbor_idx, sigma, depth,
                return_energy: bool = False):
        batch, nodes, width = h.shape
        count = neighbor_idx.shape[-1]
        idx = neighbor_idx.expand(batch, -1, -1).reshape(batch, -1)
        h_j = torch.gather(h, 1, idx[..., None].expand(-1, -1, width))
        h_j = h_j.view(batch, nodes, count, width)
        c_j = torch.gather(coords, 1, idx[..., None].expand(-1, -1, 2))
        c_j = c_j.view(batch, nodes, count, 2)
        delta = c_j - coords[:, :, None, :]
        dx = (delta * e1[:, :, None, :]).sum(-1, keepdim=True)
        dy = (delta * e2[:, :, None, :]).sum(-1, keepdim=True)
        mag = torch.sqrt(dx.square() + dy.square() + 1e-8) / sigma[:, :, None, None].clamp_min(1e-8)
        phase = torch.atan2(dy, dx)
        harmonics = torch.cat((torch.cos(2 * phase), torch.sin(2 * phase),
                               torch.cos(4 * phase), torch.sin(4 * phase)), dim=-1)
        radial = torch.exp(-0.5 * (mag / self.sigma_kernel).square())
        weight = torch.sigmoid(self.angular(harmonics)) * radial
        h_i = h[:, :, None, :].expand(-1, -1, count, -1)
        depth_i = depth[:, :, None, None].expand(-1, -1, count, -1)
        edge = torch.cat((h_i, h_j, mag, torch.cos(phase), torch.sin(phase), depth_i), dim=-1)
        messages = self.edge(edge) * weight
        aggregate = messages.sum(dim=2) / weight.sum(dim=2).clamp_min(1e-8)
        update = self.node(torch.cat((h, aggregate), dim=-1))
        out = h + self.res_scale * self.norm(update)
        if return_energy:
            return out, aggregate.square().mean(dim=-1)
        return out


class IsotropicMessageBlock3D(nn.Module):
    """18-neighbour space-time stencil gated by even angular harmonics."""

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

    def forward(self, h, coords, e1, e2, e3, neighbor_idx, sigma,
                return_energy: bool = False):
        batch, nodes, width = h.shape
        count = neighbor_idx.shape[-1]
        idx = neighbor_idx.expand(batch, -1, -1).reshape(batch, -1)

        h_j = torch.gather(h, 1, idx[..., None].expand(-1, -1, width))
        h_j = h_j.view(batch, nodes, count, width)
        c_j = torch.gather(coords, 1, idx[..., None].expand(-1, -1, 3))
        delta = c_j.view(batch, nodes, count, 3) - coords[:, :, None, :]

        dt = (delta * e1[:, :, None, :]).sum(-1, keepdim=True)
        du = (delta * e2[:, :, None, :]).sum(-1, keepdim=True)
        dv = (delta * e3[:, :, None, :]).sum(-1, keepdim=True)
        raw = torch.sqrt(dt.square() + du.square() + dv.square() + 1e-8)
        scale = sigma[:, :, None, None].clamp_min(1e-8)
        mag = raw / scale

        azimuth = torch.atan2(dv, du)
        cos_elev = dt / raw.clamp_min(1e-8)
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
        out = h + self.res_scale * self.norm(update)
        if return_energy:
            return out, aggregate.square().mean(dim=-1)
        return out


# ------------------------------------------------------------------- attention


class ComplexQSA(nn.Module):
    """Complex-valued relational attention with a geometric phase term.

    ``score = Re(q k*) cos(dphi) + Im(q k*) sin(dphi)`` where ``dphi`` is the
    difference of node-frame azimuths. A node whose frame points the same way as
    another's is allowed to attend; a node facing across it is suppressed.
    """

    def __init__(self, width: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.width, self.heads, self.head_dim = width, heads, width // heads
        # Q/K/V projections. These stay as plain nn.Linear (Xavier default
        # init) because the rotation-invariance claim (tests) is sensitive to
        # their scale; the pip-installed qsa package is used for the LogBorn
        # readout (heads.py) and spectral clamping (train.py) instead.
        self.qr, self.qi = nn.Linear(width, width), nn.Linear(width, width)
        self.kr, self.ki = nn.Linear(width, width), nn.Linear(width, width)
        self.vr, self.vi = nn.Linear(width, width), nn.Linear(width, width)
        self.merge = nn.Linear(2 * width, width)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        batch, nodes, _ = x.shape
        shape = (batch, nodes, self.heads, self.head_dim)
        qr, qi = self.qr(x).view(shape).transpose(1, 2), self.qi(x).view(shape).transpose(1, 2)
        kr, ki = self.kr(x).view(shape).transpose(1, 2), self.ki(x).view(shape).transpose(1, 2)
        vr, vi = self.vr(x).view(shape).transpose(1, 2), self.vi(x).view(shape).transpose(1, 2)
        scale = self.head_dim ** -0.5
        real = (qr @ kr.transpose(-2, -1) + qi @ ki.transpose(-2, -1)) * scale
        imag = (qi @ kr.transpose(-2, -1) - qr @ ki.transpose(-2, -1)) * scale
        delta = phase[:, :, None] - phase[:, None, :]
        score = real * torch.cos(delta[:, None]) + imag * torch.sin(delta[:, None])
        attn = self.dropout(torch.softmax(score.float(), dim=-1).to(score.dtype))
        out_r, out_i = attn @ vr, attn @ vi
        out_r = out_r.transpose(1, 2).reshape(batch, nodes, self.width)
        out_i = out_i.transpose(1, 2).reshape(batch, nodes, self.width)
        return self.norm(x + self.merge(torch.cat((out_r, out_i), dim=-1)))


# ------------------------------------------------------------- thermal delta


class ThermalDeltaScan(nn.Module):
    """Gated delta-rule scan whose decay is driven by each node's heat.

    A delta-rule write is only valid while the stored key still predicts the
    incoming value. Heat is how fast the node's local field is changing, which
    is exactly how fast that key decorrelates:

        T_k = rho * T_{k-1} + (1 - rho) * ||message_k||^2   (along the sweep)
        gamma = sigmoid(W T_k + b)                          (per channel)
        S_k = gamma * S_{k-1}
        S_k = S_k + beta * (v_k - S_k k_k) k_k^T
        y_k = S_k q_k

    A hot node forgets fast because its memory is already stale; a cold node
    keeps it. The sweep order comes from :func:`sweep_order`, so the scan travels
    along the field instead of across the raster.
    """

    def __init__(self, width: int, delta_dim: int = 64, rho: float = 0.85,
                 levels: int = 16):
        super().__init__()
        if not 0.0 < rho < 1.0:
            raise ValueError("rho must be in (0, 1)")
        if levels < 2:
            raise ValueError("levels must be at least 2")
        self.delta_dim = delta_dim
        self.rho = rho
        self.levels = levels
        self.key = nn.Linear(width, delta_dim, bias=False)
        self.query = nn.Linear(width, delta_dim, bias=False)
        self.value = nn.Linear(width, delta_dim, bias=False)
        self.beta = nn.Linear(width, delta_dim)
        self.heat_gate = nn.Linear(1, delta_dim)
        self.out = nn.Linear(delta_dim, width)
        self.norm = nn.LayerNorm(width)
        # Same residual convention as the stencil blocks: start quiet, let the
        # optimizer open the branch. A delta-rule state has real gain, and an
        # unscaled random state would multiply any resampling noise by that gain
        # before it reaches the read-out.
        self.res_scale = nn.Parameter(torch.tensor(0.05))
        nn.init.zeros_(self.heat_gate.weight)
        nn.init.zeros_(self.heat_gate.bias)
        # Start with small writes. A delta rule with open writes is a high-gain
        # recurrence, and the sweep path itself is a function of the field
        # direction, so an open random state turns a sub-pixel change of that
        # direction into a large change of the output. Starting quiet keeps the
        # early operator close to its geometry; training opens it as the data
        # asks for memory.
        nn.init.constant_(self.beta.bias, -2.0)

    def forward(self, tokens: torch.Tensor, weights: torch.Tensor,
                energy: torch.Tensor | None = None) -> torch.Tensor:
        """Scan the wavefronts of ``tokens`` and add the result back per node."""
        batch, nodes, width = tokens.shape
        groups = weights.shape[-1]

        count = weights.sum(dim=1).clamp_min(1e-6)              # [B,G]
        h = torch.bmm(weights.transpose(1, 2), tokens) / count[..., None]
        if energy is None:
            heat = tokens.new_zeros(batch, groups)
        else:
            heat = (weights * energy[..., None]).sum(dim=1) / count

        # Leaky integral of the message energy along the sweep.
        scalar = tokens.new_zeros(batch)
        temperatures = []
        for step in range(groups):
            scalar = self.rho * scalar + (1.0 - self.rho) * heat[:, step]
            temperatures.append(scalar)
        temperature = torch.stack(temperatures, dim=1)          # [B,G]

        k = F.normalize(self.key(h), dim=-1)
        q = F.normalize(self.query(h), dim=-1)
        v = self.value(h)
        beta = torch.sigmoid(self.beta(h))
        gamma = torch.sigmoid(self.heat_gate(temperature[..., None]))

        state = tokens.new_zeros(batch, self.delta_dim, self.delta_dim)
        outputs = []
        for step in range(groups):
            k_t, q_t, v_t = k[:, step], q[:, step], v[:, step]
            state = state * gamma[:, step].unsqueeze(1)
            predicted = (state * k_t.unsqueeze(1)).sum(dim=1)
            error = v_t - predicted
            state = state + beta[:, step].unsqueeze(1) * error.unsqueeze(1) * k_t.unsqueeze(-1)
            outputs.append((state * q_t.unsqueeze(1)).sum(dim=1))
        scanned = self.out(torch.stack(outputs, dim=1))          # [B,G,width]
        return self.norm(tokens + self.res_scale * torch.bmm(weights, scanned))


def gated_attention_pool(h: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """Learned-query attention pooling over nodes."""
    weights = torch.softmax((h * query).sum(dim=-1) / math.sqrt(h.shape[-1]), dim=-1)
    return (h * weights[..., None]).sum(dim=1)
