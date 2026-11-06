"""From-scratch multimodal authenticity network for clips and aligned audio.

Inputs are sampled RGB frames and mono 16 kHz waveforms. All learned weights
are initialized locally; this module does not load pretrained checkpoints.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def _sinusoidal_positions(length: int, width: int, device: torch.device,
                          dtype: torch.dtype) -> torch.Tensor:
    position = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    scale = torch.exp(
        torch.arange(0, width, 2, device=device, dtype=torch.float32)
        * (-math.log(10_000.0) / width)
    )
    encoding = torch.zeros((length, width), device=device, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(position * scale)
    encoding[:, 1::2] = torch.cos(position * scale[:encoding[:, 1::2].shape[1]])
    return encoding.to(dtype=dtype)


def _conv_block(cin: int, cout: int, *, stride: int = 2) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.GELU(),
    )


class _AttentionPool(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.query = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.query, std=width ** -0.5)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(
            torch.einsum("btd,d->bt", tokens, self.query) / math.sqrt(tokens.shape[-1]),
            dim=1,
        )
        return torch.einsum("bt,btd->bd", weights, tokens)


class OracleVAModel(nn.Module):
    """Joint real/fake classifier with native video, audio, and fusion heads.

    Args:
        width: Shared token width for the temporal/audio/fusion towers.
        temporal_layers: Transformer layers in each modality sequence encoder.
        attention_heads: Number of self- and cross-attention heads.
        dropout: Dropout used in sequence and classification blocks.
        sample_rate: Required audio waveform sample rate. Waveforms must be
            mono, fixed-duration crops, and normalized to approximately [-1, 1].
        n_fft: STFT window size for the trainable audio branch's log spectrum.
        hop_length: STFT frame step.

    Inputs:
        video: optional float tensor ``[B,T,3,H,W]`` with RGB in ``[0,1]``.
        audio: optional float tensor ``[B,S]`` with mono audio at sample_rate.
        At least one modality is required. In a single-modality call the joint
        output aliases that modality's score; calibrate each mode separately.

    Returns a dictionary of raw logits. Positive logits indicate fake media.
    Apply sigmoid for probabilities and select thresholds on validation data.
    """

    def __init__(self, width: int = 192, temporal_layers: int = 2,
                 attention_heads: int = 4, dropout: float = 0.2,
                 sample_rate: int = 16_000, n_fft: int = 400,
                 hop_length: int = 160):
        super().__init__()
        if width % attention_heads:
            raise ValueError("width must be divisible by attention_heads")
        if sample_rate < 8_000 or n_fft < 64 or hop_length < 1:
            raise ValueError("invalid audio frontend configuration")
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("stft_window", torch.hann_window(n_fft), persistent=False)

        # Spatial video features are learned per frame, then modeled over time.
        self.video_stem = nn.Sequential(
            _conv_block(3, 32),
            _conv_block(32, 64),
            _conv_block(64, 96),
            _conv_block(96, 128),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(128, width),
            nn.LayerNorm(width),
            nn.GELU(),
        )
        video_layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=attention_heads, dim_feedforward=width * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.video_temporal = nn.TransformerEncoder(video_layer, num_layers=temporal_layers)
        self.video_pool = _AttentionPool(width)
        self.video_head = nn.Sequential(
            nn.LayerNorm(width), nn.Dropout(dropout), nn.Linear(width, 1),
        )

        # Log-magnitude STFT + learned 2D conv encoder + audio self-attention.
        self.audio_frontend = nn.Sequential(
            _conv_block(1, 32),
            _conv_block(32, 64),
            _conv_block(64, 96),
            _conv_block(96, width),
        )
        self.audio_projection = nn.Sequential(nn.LayerNorm(width), nn.GELU())
        audio_layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=attention_heads, dim_feedforward=width * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.audio_temporal = nn.TransformerEncoder(audio_layer, num_layers=temporal_layers)
        self.audio_pool = _AttentionPool(width)
        self.audio_head = nn.Sequential(
            nn.LayerNorm(width), nn.Dropout(dropout), nn.Linear(width, 1),
        )

        self.video_to_audio = nn.MultiheadAttention(
            width, attention_heads, dropout=dropout, batch_first=True,
        )
        self.audio_to_video = nn.MultiheadAttention(
            width, attention_heads, dropout=dropout, batch_first=True,
        )
        self.joint_head = nn.Sequential(
            nn.LayerNorm(width * 4),
            nn.Linear(width * 4, width * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, 1),
        )

    def _encode_video(self, video: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if video.ndim != 5 or video.shape[2] != 3:
            raise ValueError("video must have shape [B,T,3,H,W]")
        batch, frames, channels, height, width = video.shape
        if frames < 1 or min(height, width) < 32:
            raise ValueError("video needs at least one frame with spatial dimensions >= 32")
        x = video.reshape(batch * frames, channels, height, width).float()
        x = self.video_stem(x).reshape(batch, frames, -1)
        x = x + _sinusoidal_positions(frames, x.shape[-1], x.device, x.dtype)[None]
        tokens = self.video_temporal(x)
        return tokens, self.video_pool(tokens)

    def _encode_audio(self, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if audio.ndim != 2:
            raise ValueError("audio must have shape [B,samples] at the configured sample rate")
        if audio.shape[1] < self.n_fft:
            raise ValueError(f"audio must contain at least {self.n_fft} samples")
        spectrum = torch.stft(
            audio.float(), n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.n_fft, window=self.stft_window.to(device=audio.device),
            center=True, return_complex=True,
        ).abs()
        log_spectrum = torch.log1p(spectrum).unsqueeze(1)
        features = self.audio_frontend(log_spectrum)
        # Collapse frequency while retaining sequence order along audio time.
        tokens = features.mean(dim=2).transpose(1, 2)
        tokens = self.audio_projection(tokens)
        tokens = tokens + _sinusoidal_positions(tokens.shape[1], tokens.shape[-1],
                                                tokens.device, tokens.dtype)[None]
        tokens = self.audio_temporal(tokens)
        return tokens, self.audio_pool(tokens)

    def forward(self, video: torch.Tensor | None = None,
                audio: torch.Tensor | None = None) -> dict[str, torch.Tensor | None]:
        if video is None and audio is None:
            raise ValueError("provide video, audio, or both")

        video_tokens = video_pool = video_logit = None
        audio_tokens = audio_pool = audio_logit = None
        if video is not None:
            video_tokens, video_pool = self._encode_video(video)
            video_logit = self.video_head(video_pool).squeeze(-1)
        if audio is not None:
            audio_tokens, audio_pool = self._encode_audio(audio)
            audio_logit = self.audio_head(audio_pool).squeeze(-1)

        if video_tokens is None:
            joint_logit = audio_logit
        elif audio_tokens is None:
            joint_logit = video_logit
        else:
            v_from_a = self.video_to_audio(video_tokens, audio_tokens, audio_tokens,
                                           need_weights=False)[0].mean(dim=1)
            a_from_v = self.audio_to_video(audio_tokens, video_tokens, video_tokens,
                                           need_weights=False)[0].mean(dim=1)
            joint_logit = self.joint_head(torch.cat(
                (video_pool, audio_pool, v_from_a, a_from_v), dim=-1,
            )).squeeze(-1)

        return {
            "video_logit": video_logit,
            "audio_logit": audio_logit,
            "joint_logit": joint_logit,
        }
