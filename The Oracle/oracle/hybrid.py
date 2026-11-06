"""Hybrid multi-scale RGB + forensic + geometry-aware Oracle image model."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .model import ComplexQSA, IsotropicMessageBlock, _grid, _local_frame


class OracleHybridDetector(nn.Module):
    """Preserve RGB detail, learn forensic features, then fuse with ISN/QSA.

    Input is [B,9,H,W]: RGB in [0,1], followed by six Oracle forensic maps.
    The ResNet branch is multi-scale and ImageNet-initialized by default. The
    forensic branch learns before spatial reduction and sends its 14x14 tokens
    through geometry-aware message passing and relational attention.
    """

    def __init__(self, width: int = 128, blocks: int = 3, grid_size: int = 14,
                 attention: str = "complex", pretrained: bool = True,
                 dropout: float = 0.25):
        super().__init__()
        if width % 4:
            raise ValueError("width must be divisible by four attention heads")
        if grid_size < 8:
            raise ValueError("grid_size must be at least 8")
        if attention not in {"complex", "real", "none"}:
            raise ValueError("attention must be complex, real, or none")
        try:
            backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        except Exception as exc:
            if pretrained:
                raise RuntimeError(
                    "Could not load pretrained ResNet-18 weights. Check network access, "
                    "or explicitly disable pretrained weights for a smoke test."
                ) from exc
            raise
        self.rgb_stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.rgb_pool = backbone.maxpool
        self.rgb_layer1 = backbone.layer1
        self.rgb_layer2 = backbone.layer2
        self.rgb_layer3 = backbone.layer3
        self.rgb_layer4 = backbone.layer4
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def conv_block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False),
                                 nn.BatchNorm2d(cout), nn.GELU())

        # Learn local evidence before reducing to the graph resolution.
        self.forensic_stem = nn.Sequential(
            conv_block(6, 32), conv_block(32, 64),
            conv_block(64, width), conv_block(width, width),
        )
        self.grid_size = grid_size
        self.isn_input = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.LayerNorm(width))
        self.isn_blocks = nn.ModuleList([IsotropicMessageBlock(width) for _ in range(blocks)])
        self.attention_kind = attention
        self.qsa = ComplexQSA(width, heads=4, dropout=dropout) if attention == "complex" else None
        self.real_attention = (nn.MultiheadAttention(width, 4, dropout=dropout, batch_first=True)
                               if attention == "real" else None)
        self.real_attention_norm = nn.LayerNorm(width) if attention == "real" else None
        self.pool_query = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.pool_query, std=width ** -0.5)
        self.fusion = nn.Sequential(
            nn.LayerNorm(64 + 128 + 256 + 512 + width),
            nn.Linear(64 + 128 + 256 + 512 + width, 512), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(512, 2),
        )

    def parameter_groups(self, head_lr: float, backbone_lr: float) -> list[dict]:
        """Use a smaller step for pretrained weights than newly initialized layers."""
        backbone_modules = (self.rgb_stem, self.rgb_layer1, self.rgb_layer2,
                            self.rgb_layer3, self.rgb_layer4)
        backbone_ids = {id(parameter) for module in backbone_modules
                        for parameter in module.parameters()}
        head_parameters = [parameter for parameter in self.parameters()
                           if id(parameter) not in backbone_ids]
        backbone_parameters = [parameter for module in backbone_modules
                               for parameter in module.parameters()]
        return [{"params": head_parameters, "lr": head_lr},
                {"params": backbone_parameters, "lr": backbone_lr}]

    def forward_penultimate(self, x: torch.Tensor) -> torch.Tensor:
        """Return the fused 512-d representation that feeds the real/fake linear."""
        return self.fusion[:-1](self._embed(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fusion(self._embed(x))

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 9:
            raise ValueError(f"hybrid input must have shape [B,9,H,W], got {tuple(x.shape)}")
        rgb, forensic = x[:, :3].float(), x[:, 3:].float()
        rgb = (rgb - self.rgb_mean) / self.rgb_std

        # ImageNet-pretrained visual pyramid retains learned evidence at four scales.
        z = self.rgb_stem(rgb)
        z = self.rgb_pool(z)
        f1 = self.rgb_layer1(z)
        f2 = self.rgb_layer2(f1)
        f3 = self.rgb_layer3(f2)
        f4 = self.rgb_layer4(f3)
        rgb_features = [F.adaptive_avg_pool2d(f, 1).flatten(1) for f in (f1, f2, f3, f4)]

        # Forensic maps are learned at image resolution before graph pooling.
        f = self.forensic_stem(forensic)
        f = F.adaptive_avg_pool2d(f, (self.grid_size, self.grid_size))
        batch, channels, size, _ = f.shape
        coords, neighbors = _grid(f.device, size, max(1, size // 16))
        coords = coords.expand(batch, -1, -1)
        nodes = self.isn_input(f.flatten(2).transpose(1, 2))

        # Use RGB luminance, not the high-pass response, to estimate the local frame.
        luminance = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
        frame_field = F.adaptive_avg_pool2d(luminance[:, None], (size, size))[:, 0]
        e1, e2 = _local_frame(frame_field, coords)
        idx = neighbors.expand(batch, -1, -1).reshape(batch, -1)
        points = torch.gather(coords, 1, idx[..., None].expand(-1, -1, 2))
        points = points.view(batch, size * size, -1, 2)
        sigma = (points - coords[:, :, None, :]).norm(dim=-1).mean(dim=-1).clamp_min(1e-6)
        depth = torch.zeros((batch, size * size), device=f.device, dtype=f.dtype)
        for block in self.isn_blocks:
            nodes = block(nodes, coords, e1, e2, neighbors, sigma, depth)
        phase = torch.atan2(e1[..., 1], e1[..., 0])
        if self.attention_kind == "complex":
            nodes = self.qsa(nodes, phase)
        elif self.attention_kind == "real":
            nodes = self.real_attention_norm(
                nodes + self.real_attention(nodes, nodes, nodes, need_weights=False)[0]
            )
        weights = torch.softmax((nodes * self.pool_query).sum(-1) / math.sqrt(nodes.shape[-1]), dim=-1)
        geometry_features = (nodes * weights[..., None]).sum(dim=1)
        return torch.cat((*rgb_features, geometry_features), dim=-1)
