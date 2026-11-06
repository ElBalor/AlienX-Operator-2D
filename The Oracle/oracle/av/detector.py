"""Top-level Oracle audiovisual detector: frozen image Oracle + stencil branches.

The image checkpoint is the part that already works, so it is loaded once,
frozen, and used in two ways:

1. As a per-frame scorer, giving a 512-d penultimate reading of every sampled
   frame that the temporal branch fuses in.
2. As the definition of what a frame's forensic channels mean, because the
   video branch consumes the same six channels.

Only the video branch, the audio branch and the fusion head train. That keeps
the fine-tune cheap and preserves the image behaviour the product already
ships, including the weak synthetic-art domain the caller has chosen to leave
alone for now.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .. import build_model
from .audio_branch import OracleAudioBranch
from .fusion import OracleAVFusion
from .video_branch import OracleVideoBranch

IMAGE_SIZE = 224
# OracleHybridDetector consumes RGB plus the six forensic channels.
IMAGE_INPUT_CHANNELS = 9


class OracleAVDetector(nn.Module):
    """Frozen image Oracle + space-time video stencil + audio stencil + fusion.

    Args:
        image_checkpoint: Path to an existing ``best.pt``. Optional so the
            module can be constructed and shape-tested without a checkpoint.
        image_frozen: Keep the image branch in ``eval()`` with no gradients.
        video_width / audio_width: Branch widths.
        fusion_width: Shared fusion width.
        video_blocks / audio_blocks: Stencil depth per branch.
        video_grid / audio_freq_bins / audio_time_bins: Lattice sizes.
        frames: Number of frames per clip the video branch expects.
    """

    def __init__(self, image_checkpoint: str | Path | None = None, *,
                 image_frozen: bool = True,
                 video_width: int = 128, video_blocks: int = 2, video_grid: int = 8,
                 audio_width: int = 128, audio_blocks: int = 3,
                 audio_in_channels: int = 5, audio_freq_bins: int = 16,
                 audio_time_bins: int = 24,
                 fusion_width: int = 256, heads: int = 4, dropout: float = 0.2,
                 frames: int = 8):
        super().__init__()
        self.frames = frames
        self.image_frozen = image_frozen

        image_config, image_state = _read_checkpoint(image_checkpoint)
        self.image_config = image_config
        self.image = build_model(image_config, load_pretrained=False)
        if image_state is not None:
            missing, unexpected = self.image.load_state_dict(image_state, strict=False)
            if missing:
                raise RuntimeError(
                    "image checkpoint does not match the image architecture; "
                    f"missing keys: {sorted(missing)[:8]}"
                )
            if unexpected:
                raise RuntimeError(
                    f"image checkpoint has unexpected keys: {sorted(unexpected)[:8]}"
                )
        if image_frozen:
            self.freeze_image()

        self.video_branch = OracleVideoBranch(
            width=video_width, blocks=video_blocks, grid_size=video_grid,
            heads=heads, dropout=dropout, frame_features=512,
        )
        self.audio_branch = OracleAudioBranch(
            in_channels=audio_in_channels, width=audio_width, blocks=audio_blocks,
            freq_bins=audio_freq_bins, time_bins=audio_time_bins,
            heads=heads, dropout=dropout,
        )
        self.fusion = OracleAVFusion(
            video_width=video_width, audio_width=audio_width,
            width=fusion_width, heads=heads, dropout=dropout,
        )

    # ---------------------------------------------------------------- freezing
    def freeze_image(self) -> None:
        """Put the image branch in eval mode and drop its gradients."""
        self.image.eval()
        for parameter in self.image.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True):
        """Keep the frozen image branch in eval() even in training mode."""
        super().train(mode)
        if self.image_frozen:
            self.image.eval()
        return self

    # ------------------------------------------------------------------- paths
    def frame_embeddings(self, rgb: torch.Tensor, forensic: torch.Tensor) -> torch.Tensor:
        """Score every frame with the frozen image Oracle.

        Args:
            rgb: ``[B, T, 3, H, W]`` in [0, 1].
            forensic: ``[B, T, 6, H, W]``.

        Returns:
            ``[B, T, 512]`` penultimate features.
        """
        batch, frames = rgb.shape[0], rgb.shape[1]
        stacked = torch.cat((rgb, forensic), dim=2).reshape(
            batch * frames, IMAGE_INPUT_CHANNELS, *rgb.shape[-2:])
        with torch.no_grad() if self.image_frozen else torch.enable_grad():
            features = self.image.forward_penultimate(stacked)
        return features.reshape(batch, frames, -1)

    def forward(self, rgb: torch.Tensor, forensic: torch.Tensor,
                audio_evidence: torch.Tensor,
                video_mask: torch.Tensor | None = None,
                audio_mask: torch.Tensor | None = None) -> dict:
        """Full audiovisual forward pass.

        Args:
            rgb: ``[B, T, 3, H, W]`` sampled frames in [0, 1].
            forensic: ``[B, T, 6, H, W]`` per-frame forensic channels.
            audio_evidence: ``[B, C, F, T_a]`` from
                ``oracle.av.audio_features.audio_evidence``.
            video_mask: ``[B]`` bool, ``True`` where a frame stream exists.
            audio_mask: ``[B]`` bool, ``True`` where an audio stream exists.

        Returns:
            Dict with ``fused``, ``video``, ``audio`` logits and the embeddings
            and tokens needed by :mod:`oracle.av.explain`.
        """
        if rgb.ndim != 5 or rgb.shape[2] != 3:
            raise ValueError(f"rgb must be [B,T,3,H,W], got {tuple(rgb.shape)}")
        if forensic.shape != (rgb.shape[0], rgb.shape[1], 6, *rgb.shape[-2:]):
            raise ValueError("forensic must be [B,T,6,H,W] matching rgb")

        frame_features = self.frame_embeddings(rgb, forensic)
        video_embedding, video_tokens = self.video_branch(forensic, frame_features)
        audio_embedding, audio_tokens = self.audio_branch(audio_evidence)

        logits = self.fusion(video_embedding, video_tokens,
                             audio_embedding, audio_tokens,
                             video_mask=video_mask, audio_mask=audio_mask)
        logits.update({
            "video_embedding": video_embedding,
            "audio_embedding": audio_embedding,
            "video_tokens": video_tokens,
            "audio_tokens": audio_tokens,
        })
        return logits

    # ------------------------------------------------------------- optimization
    def trainable_parameter_groups(self, lr: float, *, video_lr: float | None = None,
                                   audio_lr: float | None = None,
                                   fusion_lr: float | None = None) -> list[dict]:
        """Separate learning rates per branch, with the image branch excluded."""
        groups = []
        if video_lr is not None:
            groups.append({"params": list(self.video_branch.parameters()), "lr": video_lr})
        if audio_lr is not None:
            groups.append({"params": list(self.audio_branch.parameters()), "lr": audio_lr})
        if fusion_lr is not None:
            groups.append({"params": list(self.fusion.parameters()), "lr": fusion_lr})
        if not groups:
            trainable = [p for p in self.parameters() if p.requires_grad]
            groups.append({"params": trainable, "lr": lr})
        return groups

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def _read_checkpoint(path: str | Path | None) -> tuple[dict, dict | None]:
    """Read the image config and weights out of a run checkpoint."""
    if path is None:
        return {"architecture": "hybrid"}, None
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"image checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "model" not in payload:
        raise KeyError(f"{path} has no 'model' entry; keys were {sorted(payload)}")
    config = dict(payload.get("config") or {})
    config.setdefault("architecture", "hybrid")
    return config, payload["model"]
