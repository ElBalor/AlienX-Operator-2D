"""Image-level Oracle: forensic stack -> SO(2) ISN -> complex QSA -> pooling.

This implementation follows the Oracle proposal and AlienX/ISN principles
without importing or modifying the Darcy-specific S02 code. It is a research
prototype; its invariance properties must be measured, not assumed.
"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from .features import forensic_features


def _grid(device: torch.device, size: int, dilation: int):
    offsets = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)
               if (dy or dx) and dy * dy + dx * dx <= 8]
    ids = torch.arange(size * size, device=device).view(1, 1, size, size)
    pad = 2 * dilation
    padded = F.pad(ids.float(), (pad, pad, pad, pad), mode="reflect").long()[0, 0]
    neighbors = torch.stack([
        padded[pad + dy * dilation:pad + dy * dilation + size,
               pad + dx * dilation:pad + dx * dilation + size].reshape(-1)
        for dy, dx in offsets
    ], dim=-1).unsqueeze(0)
    axis = torch.linspace(-1.0, 1.0, size, device=device)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    coords = torch.stack((xx, yy), dim=-1).reshape(1, size * size, 2)
    return coords, neighbors


def _local_frame(field: torch.Tensor, coords: torch.Tensor):
    """Build a gradient frame with a deterministic global inertia fallback."""
    batch, height, width = field.shape
    spacing = (2.0 / max(height - 1, 1), 2.0 / max(width - 1, 1))
    gy, gx = torch.gradient(field, spacing=spacing, dim=(-2, -1))
    grad = torch.stack((gx, gy), dim=-1).reshape(batch, -1, 2)
    magnitude = grad.norm(dim=-1, keepdim=True)

    weights = torch.softmax(field.flatten(1) / 0.2, dim=1)
    center = (weights.unsqueeze(-1) * coords).sum(dim=1)
    centered = coords - center[:, None, :]
    covariance = torch.einsum("bn,bni,bnj->bij", weights, centered, centered)
    _, vectors = torch.linalg.eigh(covariance)
    fallback = vectors[:, :, -1]
    sign = torch.sign((fallback * center).sum(dim=-1, keepdim=True))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    fallback = fallback * sign
    fallback = fallback[:, None, :].expand(-1, height * width, -1)

    scale = magnitude.mean(dim=1, keepdim=True).clamp_min(1e-8)
    use_fallback = magnitude < 0.05 * scale
    direction = torch.where(use_fallback, fallback, grad / magnitude.clamp_min(1e-8))
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    perpendicular = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
    return direction, perpendicular


class IsotropicMessageBlock(nn.Module):
    """24-neighbor radial messages gated by even angular harmonics."""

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

    def forward(self, h, coords, e1, e2, neighbor_idx, sigma, depth):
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
        return h + self.res_scale * self.norm(update)


class ComplexQSA(nn.Module):
    """Complex-valued relational attention with a geometric phase term."""

    def __init__(self, width: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.width, self.heads, self.head_dim = width, heads, width // heads
        self.qr, self.qi = nn.Linear(width, width), nn.Linear(width, width)
        self.kr, self.ki = nn.Linear(width, width), nn.Linear(width, width)
        self.vr, self.vi = nn.Linear(width, width), nn.Linear(width, width)
        self.merge = nn.Linear(2 * width, width)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(width)

    def forward(self, x, phase):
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


class OracleDetector(nn.Module):
    """Six forensic channels, ISN-style spatial reasoning, QSA and pooling."""

    def __init__(self, width: int = 128, blocks: int = 3, grid_size: int = 24,
                 qsa_heads: int = 4, dropout: float = 0.1,
                 input_mode: str = "forensic", spatial_encoder: str = "isn",
                 attention: str = "complex", pooling: str = "attention"):
        super().__init__()
        if grid_size < 8:
            raise ValueError("grid_size must be at least 8 for reflected neighborhoods")
        if width % qsa_heads:
            raise ValueError("width must be divisible by qsa_heads")
        if input_mode not in {"forensic", "rgb"}:
            raise ValueError("input_mode must be forensic or rgb")
        if spatial_encoder not in {"isn", "none"}:
            raise ValueError("spatial_encoder must be isn or none")
        if attention not in {"complex", "real", "none"}:
            raise ValueError("attention must be complex, real, or none")
        if pooling not in {"attention", "mean"}:
            raise ValueError("pooling must be attention or mean")
        self.grid_size = grid_size
        self.input_mode = input_mode
        self.spatial_encoder = spatial_encoder
        self.attention_kind = attention
        self.pooling_kind = pooling
        input_channels = 6 if input_mode == "forensic" else 3
        self.input = nn.Sequential(nn.Linear(input_channels + 3, width), nn.GELU(), nn.LayerNorm(width))
        self.blocks = nn.ModuleList([IsotropicMessageBlock(width) for _ in range(blocks)])
        self.qsa = ComplexQSA(width, qsa_heads, dropout) if attention == "complex" else None
        self.real_attention = (nn.MultiheadAttention(width, qsa_heads, dropout=dropout,
                                                     batch_first=True)
                               if attention == "real" else None)
        self.real_attention_norm = nn.LayerNorm(width) if attention == "real" else None
        self.pool_query = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.pool_query, std=width ** -0.5)
        self.classifier = nn.Sequential(nn.LayerNorm(width), nn.Dropout(dropout),
                                        nn.Linear(width, 2))

    def forward(self, features: torch.Tensor):
        input_channels = 6 if self.input_mode == "forensic" else 3
        if features.ndim != 4 or features.shape[1] != input_channels:
            raise ValueError(f"features must have shape [B,{input_channels},H,W]")
        batch = features.shape[0]
        size = self.grid_size
        grid = F.adaptive_avg_pool2d(features.float(), (size, size))
        coords, neighbors = _grid(grid.device, size, max(1, size // 16))
        coords = coords.expand(batch, -1, -1)
        if self.input_mode == "forensic":
            field = grid[:, 0]
        else:
            field = 0.299 * grid[:, 0] + 0.587 * grid[:, 1] + 0.114 * grid[:, 2]
        e1, e2 = _local_frame(field, coords)
        distance_idx = neighbors.expand(batch, -1, -1).reshape(batch, -1)
        points = torch.gather(coords, 1, distance_idx[..., None].expand(-1, -1, 2))
        points = points.view(batch, size * size, -1, 2)
        sigma = (points - coords[:, :, None, :]).norm(dim=-1).mean(dim=-1).clamp_min(1e-6)
        depth_value = 0.5 * math.log(0.25 / 0.1)
        depth = torch.full_like(field.flatten(1), depth_value)

        token_inputs = torch.cat((grid.flatten(2).transpose(1, 2), coords,
                                  depth[..., None]), dim=-1)
        h = self.input(token_inputs)
        if self.spatial_encoder == "isn":
            for block in self.blocks:
                h = block(h, coords, e1, e2, neighbors, sigma, depth)
        phase = torch.atan2(e1[..., 1], e1[..., 0])
        if self.attention_kind == "complex":
            h = self.qsa(h, phase)
        elif self.attention_kind == "real":
            h = self.real_attention_norm(h + self.real_attention(h, h, h, need_weights=False)[0])
        if self.pooling_kind == "attention":
            weights = torch.softmax((h * self.pool_query).sum(dim=-1) / math.sqrt(h.shape[-1]), dim=-1)
            pooled = torch.sum(h * weights[..., None], dim=1)
        else:
            pooled = h.mean(dim=1)
        return self.classifier(pooled)

    def forward_rgb(self, rgb: torch.Tensor, ela: torch.Tensor):
        return self.forward(forensic_features(rgb, ela))
