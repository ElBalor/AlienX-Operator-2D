"""Sequence and decision heads for The Oracle.

Four read-outs sit on top of the stencil branches:

* :class:`SelectiveSSM` — a selective state-space scan over the per-frame
  sequence. Linear in clip length, diagonal contraction, no convolution.
* :class:`AutoregressiveHead` — predicts the next state and keeps the residual
  ``E_t`` as a local consistency energy.
* :class:`HeatSensor` — reads ``E_t`` as heat, integrates it onto a leaky
  membrane and fires soft spikes. The spike rate is the "physics was violated
  here" score.
* :class:`OracleFusion` — cross-modal attention plus separate fused / video /
  audio heads, so one answer never erases the other two.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

try:
    from qsa import LogBornHead as _QSALogBornHead
    from qsa import ComplexLinear as _QSAComplexLinear
except Exception:  # pragma: no cover - qsa is a declared dependency
    _QSALogBornHead = None
    _QSAComplexLinear = None


class SelectiveSSM(nn.Module):
    """Selective diagonal state-space scan over ``[B, L, width]``.

    ``h_t = exp(dt_t A) h_{t-1} + dt_t B_t x_t``, ``y_t = C_t h_t + D x_t``,
    with ``A`` a fixed negative diagonal so the recurrence contracts.
    """

    def __init__(self, width: int, state_dim: int = 16, expand: int = 2,
                 dt_rank: int | None = None, dropout: float = 0.0):
        super().__init__()
        if width < 1 or state_dim < 1 or expand < 1:
            raise ValueError("width, state_dim and expand must be positive")
        self.width = width
        self.state_dim = state_dim
        self.inner = expand * width
        self.dt_rank = dt_rank or max(1, math.ceil(width / 16))

        self.in_proj = nn.Linear(width, 2 * self.inner)
        self.dt_in = nn.Linear(width, self.dt_rank)
        self.dt_proj = nn.Linear(self.dt_rank, self.inner)
        self.x_proj = nn.Linear(self.inner, self.dt_rank + 2 * state_dim)
        a_init = torch.arange(1, state_dim + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(a_init).unsqueeze(0).repeat(self.inner, 1))
        self.D = nn.Parameter(torch.ones(self.inner))
        dt = torch.exp(torch.rand(self.inner) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        self.dt_bias = nn.Parameter(torch.log(torch.expm1(dt)))
        self.out_proj = nn.Linear(self.inner, width)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(width)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        if sequence.ndim != 3 or sequence.shape[-1] != self.width:
            raise ValueError(f"sequence must be [B,L,{self.width}], got {tuple(sequence.shape)}")
        batch, length, _ = sequence.shape

        x_in, z = self.in_proj(sequence).chunk(2, dim=-1)
        x_dbl = self.x_proj(x_in)
        dt = F.softplus(self.dt_proj(x_dbl[..., :self.dt_rank]) + self.dt_bias)
        Bm = x_dbl[..., self.dt_rank:self.dt_rank + self.state_dim]
        Cm = x_dbl[..., self.dt_rank + self.state_dim:]

        A = -torch.exp(self.A_log)
        state = sequence.new_zeros(batch, self.inner, self.state_dim)
        outputs = []
        for t in range(length):
            dt_t = dt[:, t]
            dA = torch.exp(dt_t.unsqueeze(-1) * A.unsqueeze(0))
            dB = dt_t.unsqueeze(-1) * Bm[:, t].unsqueeze(1)
            state = dA * state + dB * x_in[:, t].unsqueeze(-1)
            y = (state * Cm[:, t].unsqueeze(1)).sum(dim=-1)
            outputs.append(y + self.D * x_in[:, t])

        y = torch.stack(outputs, dim=1) * F.silu(z)
        return self.norm(sequence + self.dropout(self.out_proj(y)))


class AutoregressiveHead(nn.Module):
    """Predict the next sequence state; expose the residual as local energy."""

    def __init__(self, width: int, classes: int = 2, hidden: int | None = None,
                 dropout: float = 0.0):
        super().__init__()
        hidden = hidden or width
        self.width = width
        self.predictor = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, width),
        )
        self.step_head = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, hidden), nn.GELU(),
            nn.Linear(hidden, classes),
        )

    def forward(self, sequence: torch.Tensor) -> dict:
        if sequence.ndim != 3:
            raise ValueError(f"sequence must be [B,L,width], got {tuple(sequence.shape)}")
        batch, length, _ = sequence.shape
        if length >= 2:
            prediction = self.predictor(sequence[:, :-1])
            target = sequence[:, 1:]
            residual = (prediction - target).pow(2).mean(dim=-1)
        else:
            prediction = sequence.new_zeros(batch, 0, self.width)
            target = sequence.new_zeros(batch, 0, self.width)
            residual = sequence.new_zeros(batch, 1)
        return {"prediction": prediction, "target": target,
                "residual": residual, "logits": self.step_head(sequence)}


class HeatSensor(nn.Module):
    """Leaky integrate-and-fire sensor over the autoregressive residual.

    ``H_t = softplus(E_t - mean(E))``, ``V_t = decay * V_{t-1} + H_t``,
    ``s_t = sigmoid((V_t - threshold) / temperature)``. Returns the spike rate,
    mean heat and peak heat.
    """

    FEATURE_DIM = 3

    def __init__(self, decay: float = 0.85, threshold: float = 0.5,
                 temperature: float = 0.1, detrend: bool = True):
        super().__init__()
        if not 0.0 < decay < 1.0:
            raise ValueError("decay must be in (0, 1)")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        self.decay, self.threshold, self.temperature, self.detrend = (
            decay, threshold, temperature, detrend)

    def forward(self, residual: torch.Tensor) -> dict:
        if residual.ndim != 2:
            raise ValueError(f"residual must be [B,L], got {tuple(residual.shape)}")
        heat = residual - residual.mean(dim=1, keepdim=True) if self.detrend else residual
        heat = F.softplus(heat)

        state = residual.new_zeros(residual.shape[0])
        membrane = []
        for t in range(residual.shape[1]):
            state = self.decay * state + heat[:, t]
            membrane.append(state)
        membrane = torch.stack(membrane, dim=1)
        spikes = torch.sigmoid((membrane - self.threshold) / self.temperature)

        features = torch.stack((spikes.mean(dim=1), heat.mean(dim=1),
                                heat.max(dim=1).values), dim=-1)
        return {"heat": heat, "membrane": membrane, "spikes": spikes,
                "features": features, "spike_rate": features[:, 0]}


class LogBornReadout(nn.Module):
    """Born-rule classifier: ``logits = W log(|z|^2 + eps)`` from a real state.

    The real/imaginary projections come from the pip-installed ``qsa`` package
    (``ComplexLinear``); the readout itself is ``qsa.LogBornHead``.
    """

    def __init__(self, in_features: int, classes: int = 2,
                 hidden: int | None = None, clamp: float = 50.0, eps: float = 1e-5):
        super().__init__()
        self.complex = _QSAComplexLinear(in_features, in_features)
        self.head = _QSALogBornHead(in_features, classes, clamp=clamp, eps=eps)
        self.clamp, self.eps = clamp, eps

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        _zero = torch.zeros_like(features)
        real, imag = self.complex(features, _zero)
        return self.head(real, imag)


class OracleFusion(nn.Module):
    """Cross-modal attention with three separate decisions.

    The product needs three answers — is the video fake, is the audio fake, is
    the pair jointly fake — so the heads are never collapsed into one logit.
    Absent modalities are replaced by learned null tokens, not zeros, so "no
    audio track" never looks like "silent but real".
    """

    def __init__(self, video_width: int = 128, audio_width: int = 128,
                 width: int = 256, heads: int = 4, dropout: float = 0.2,
                 hidden: int = 256, video_heat_dim: int = 0,
                 audio_heat_dim: int = 0, readout: str = "logborn",
                 num_classes: int = 5):
        super().__init__()
        self.num_classes = num_classes
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.width = width
        self.video_heat_dim = video_heat_dim
        self.audio_heat_dim = audio_heat_dim

        self.video_projection = nn.Sequential(nn.LayerNorm(video_width),
                                              nn.Linear(video_width, width), nn.GELU())
        self.audio_projection = nn.Sequential(nn.LayerNorm(audio_width),
                                              nn.Linear(audio_width, width), nn.GELU())
        self.null_video = nn.Parameter(torch.zeros(width))
        self.null_audio = nn.Parameter(torch.zeros(width))
        self.video_to_audio = nn.MultiheadAttention(width, heads, dropout=dropout,
                                                    batch_first=True)
        self.audio_to_video = nn.MultiheadAttention(width, heads, dropout=dropout,
                                                    batch_first=True)
        self.cross_norm_v = nn.LayerNorm(width)
        self.cross_norm_a = nn.LayerNorm(width)
        self.fused_gate = nn.Parameter(torch.zeros(2 * width))

        def readout_head(in_features: int) -> nn.Module:
            if readout == "logborn":
                return LogBornReadout(in_features, num_classes, hidden=hidden)
            if readout == "linear":
                return nn.Sequential(nn.LayerNorm(in_features), nn.Dropout(dropout),
                                     nn.Linear(in_features, hidden), nn.GELU(),
                                     nn.Dropout(dropout), nn.Linear(hidden, num_classes))
            raise ValueError("readout must be 'logborn' or 'linear'")

        self.fused_head = readout_head(2 * width + video_heat_dim + audio_heat_dim)
        self.video_head = readout_head(width + video_heat_dim)
        self.audio_head = readout_head(width + audio_heat_dim)

    def forward(self, video_sequence: torch.Tensor, audio_sequence: torch.Tensor,
                video_mask: torch.Tensor | None = None,
                audio_mask: torch.Tensor | None = None,
                video_heat: torch.Tensor | None = None,
                audio_heat: torch.Tensor | None = None) -> dict:
        batch, device = video_sequence.shape[0], video_sequence.device
        video_mask = (torch.ones(batch, dtype=torch.bool, device=device)
                      if video_mask is None else video_mask.bool())
        audio_mask = (torch.ones(batch, dtype=torch.bool, device=device)
                      if audio_mask is None else audio_mask.bool())

        v = self.video_projection(video_sequence)
        a = self.audio_projection(audio_sequence)
        v = torch.where(video_mask[:, None, None], v, self.null_video.expand_as(v))
        a = torch.where(audio_mask[:, None, None], a, self.null_audio.expand_as(a))

        v_pad = ~video_mask[:, None].expand(batch, v.shape[1])
        a_pad = ~audio_mask[:, None].expand(batch, a.shape[1])

        cross_audio, _ = self.video_to_audio(a, v, v, key_padding_mask=v_pad,
                                             need_weights=False)
        cross_video, _ = self.audio_to_video(v, a, a, key_padding_mask=a_pad,
                                             need_weights=False)
        v_embed = self.cross_norm_v(v.mean(dim=1) + cross_video.mean(dim=1))
        a_embed = self.cross_norm_a(a.mean(dim=1) + cross_audio.mean(dim=1))

        fused = torch.cat((v_embed, a_embed), dim=-1) * torch.sigmoid(self.fused_gate)

        if self.video_heat_dim:
            video_heat = (torch.zeros(batch, self.video_heat_dim, device=device)
                          if video_heat is None else video_heat)
            fused = torch.cat((fused, video_heat), dim=-1)
            v_embed_out = torch.cat((v_embed, video_heat), dim=-1)
        else:
            v_embed_out = v_embed
        if self.audio_heat_dim:
            audio_heat = (torch.zeros(batch, self.audio_heat_dim, device=device)
                          if audio_heat is None else audio_heat)
            fused = torch.cat((fused, audio_heat), dim=-1)
            a_embed_out = torch.cat((a_embed, audio_heat), dim=-1)
        else:
            a_embed_out = a_embed

        return {
            "fused": self.fused_head(fused),
            "video": self.video_head(v_embed_out),
            "audio": self.audio_head(a_embed_out),
            "video_present": video_mask,
            "audio_present": audio_mask,
        }
