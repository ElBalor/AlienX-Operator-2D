"""The Oracle: one multimodal model over image, video and audio.

Everything here is an isotropic stencil over a lattice. There is no convolution,
no pretrained backbone, and no separate "image model plus av model" split — an
image is the video branch with ``T = 1``, so the same weights and the same
operator see both.

Four decisions come out of one forward pass:

* ``image``  — per-frame manipulation type, averaged over the frames that exist.
  This is the head a still image is scored with, and it is trained by the same
  frame labels the video branch sees.
* ``video``  — which manipulation type the motion is.
* ``audio``  — which manipulation type the speech is.
* ``fused``  — which manipulation type the pair is jointly.

The geometry is scale- and rotation-relative by construction: every edge feature
is a distance divided by the node's own neighbour spacing and a direction
projected into the node's own frame. Resampling the input therefore does not
change what the operator is, which is what "the grid cannot collapse" means in
practice.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .branches import OracleAudioBranch, OracleImageBranch, OracleVideoBranch
from .heads import (AutoregressiveHead, HeatSensor, OracleFusion, SelectiveSSM)

# Manipulation types the model can name. Index 0 is always "real" (authentic);
# the rest are the manipulation families it has been trained to recognise.
MANIPULATION_TYPES: tuple[str, ...] = (
    "real", "deepfake", "face2face", "faceswap", "neuraltextures",
)
DEFAULT_NUM_CLASSES = len(MANIPULATION_TYPES)

# Named presets so a checkpoint carries a human-readable class set, not just a
# number. "ffpp" is the FaceForensics++ families (the default). "universal"
# is the Truth-Oracle set: it adds AI-generated imagery and real human art so
# the model can separate an AI painting, a real painting and a deepfake instead
# of only naming a video manipulation.
MANIPULATION_PRESETS: dict[str, tuple[str, ...]] = {
    "ffpp": MANIPULATION_TYPES,
    "universal": (
        "real", "ai_generated", "deepfake", "face2face", "faceswap",
        "neuraltextures", "real_art",
    ),
}


def manipulation_types_for(preset: str | None = None,
                           num_classes: int | None = None) -> tuple[str, ...]:
    """Resolve a class-name tuple from a preset name or a class count."""
    if preset is not None and preset in MANIPULATION_PRESETS:
        types = MANIPULATION_PRESETS[preset]
        if num_classes is None or num_classes == len(types):
            return types
    if num_classes is not None:
        base = MANIPULATION_PRESETS.get("universal", MANIPULATION_TYPES)
        if num_classes <= len(base):
            return base[:num_classes]
        return base + tuple(f"class_{i}" for i in range(len(base), num_classes))
    return MANIPULATION_TYPES


class OracleMultimodal(nn.Module):
    """Universal truth oracle: one stencil architecture over image, video and audio.

    Args:
        image_width / image_blocks / image_grid: image branch stencil stack.
        video_width / video_blocks / video_grid: space-time branch.
        audio_width / audio_blocks: spectrogram branch.
        audio_freq_bins / audio_time_bins: audio lattice size.
        fusion_width: shared width of the cross-modal fusion.
        heads: attention heads in every QSA and the fusion attention.
        frames: frames per clip the video branch expects.
        delta_dim: width of the thermal delta-rule state (0 disables it).
        use_ssm / use_autoregressive / use_heat_sensor: sequence read-outs.
        dropout: dropout in QSA, fusion and the heads.
    """

    def __init__(self, *, image_width: int = 128, image_blocks: int = 3,
                 image_grid: int = 24, video_width: int = 128,
                 video_blocks: int = 2, video_grid: int = 8,
                 audio_width: int = 128, audio_blocks: int = 3,
                 audio_in_channels: int = 5, audio_freq_bins: int = 16,
                 audio_time_bins: int = 32, fusion_width: int = 256,
                 heads: int = 4, dropout: float = 0.2, frames: int = 8,
                 delta_dim: int = 64, use_ssm: bool = True,
                 use_autoregressive: bool = True, use_heat_sensor: bool = True,
                 ssm_state_dim: int = 16, ssm_expand: int = 2,
                 ar_hidden: int | None = None, heat_decay: float = 0.85,
                 heat_threshold: float = 0.5,                  heat_temperature: float = 0.1,
                 readout: str = "logborn", num_classes: int = DEFAULT_NUM_CLASSES,
                 manipulation_types: tuple[str, ...] | None = None):
        super().__init__()
        self.frames = frames
        self.num_classes = num_classes
        self.manipulation_types = (tuple(manipulation_types)
                                   if manipulation_types is not None
                                   else manipulation_types_for(num_classes=num_classes))
        self.use_ssm = use_ssm
        self.use_autoregressive = use_autoregressive
        self.use_heat_sensor = use_heat_sensor and use_autoregressive

        self.image_branch = OracleImageBranch(
            width=image_width, blocks=image_blocks, grid_size=image_grid,
            heads=heads, dropout=dropout, delta_dim=delta_dim,
        )
        self.image_head = nn.Sequential(
            nn.LayerNorm(image_width), nn.Dropout(dropout),
            nn.Linear(image_width, num_classes),
        )
        self.video_branch = OracleVideoBranch(
            width=video_width, blocks=video_blocks, grid_size=video_grid,
            heads=heads, dropout=dropout, delta_dim=delta_dim,
        )
        self.audio_branch = OracleAudioBranch(
            in_channels=audio_in_channels, width=audio_width, blocks=audio_blocks,
            freq_bins=audio_freq_bins, time_bins=audio_time_bins,
            heads=heads, dropout=dropout, delta_dim=delta_dim,
        )

        heat_dim = HeatSensor.FEATURE_DIM if self.use_heat_sensor else 0
        self.heat_dim = heat_dim
        self.fusion = OracleFusion(
            video_width=video_width, audio_width=audio_width, width=fusion_width,
            heads=heads, dropout=dropout, video_heat_dim=heat_dim,
            audio_heat_dim=heat_dim, readout=readout, num_classes=num_classes,
        )
        if use_ssm:
            self.video_ssm = SelectiveSSM(video_width, state_dim=ssm_state_dim,
                                          expand=ssm_expand, dropout=dropout)
            self.audio_ssm = SelectiveSSM(audio_width, state_dim=ssm_state_dim,
                                          expand=ssm_expand, dropout=dropout)
        if use_autoregressive:
            self.video_ar = AutoregressiveHead(video_width, classes=num_classes,
                                               hidden=ar_hidden, dropout=dropout)
            self.audio_ar = AutoregressiveHead(audio_width, classes=num_classes,
                                               hidden=ar_hidden, dropout=dropout)
        if self.use_heat_sensor:
            self.video_heat = HeatSensor(decay=heat_decay, threshold=heat_threshold,
                                         temperature=heat_temperature)
            self.audio_heat = HeatSensor(decay=heat_decay, threshold=heat_threshold,
                                         temperature=heat_temperature)

    # ------------------------------------------------------------------ config
    def model_config(self) -> dict:
        """Everything needed to rebuild this model exactly, for checkpoints."""
        return {
            "image_width": self.image_branch.width,
            "image_blocks": len(self.image_branch.blocks),
            "image_grid": self.image_branch.grid_size,
            "video_width": self.video_branch.width,
            "video_blocks": len(self.video_branch.blocks),
            "video_grid": self.video_branch.grid_size,
            "audio_width": self.audio_branch.width,
            "audio_blocks": len(self.audio_branch.blocks),
            "audio_freq_bins": self.audio_branch.freq_bins,
            "audio_time_bins": self.audio_branch.time_bins,
            "fusion_width": self.fusion.width,
            "num_classes": self.num_classes,
            "manipulation_types": list(self.manipulation_types),
            "frames": self.frames,
            "use_ssm": self.use_ssm,
            "use_autoregressive": self.use_autoregressive,
            "use_heat_sensor": self.use_heat_sensor,
            "delta_dim": (self.image_branch.delta.delta_dim
                          if self.image_branch.delta is not None else 0),
        }

    # ----------------------------------------------------------------- forward
    def frame_embeddings(self, rgb: torch.Tensor, forensic: torch.Tensor) -> torch.Tensor:
        """Score every sampled frame with the image branch: ``[B,T,image_width]``."""
        batch, frames = rgb.shape[0], rgb.shape[1]
        flat_rgb = rgb.reshape(batch * frames, 3, *rgb.shape[-2:])
        flat_forensic = forensic.reshape(batch * frames, 6, *forensic.shape[-2:])
        return self.image_branch(flat_rgb, flat_forensic).reshape(batch, frames, -1)

    def forward(self, rgb: torch.Tensor, forensic: torch.Tensor,
                audio: torch.Tensor,
                video_mask: torch.Tensor | None = None,
                audio_mask: torch.Tensor | None = None) -> dict:
        """One clip in, four decisions out.

        Args:
            rgb: ``[B,T,3,H,W]`` frames in [0, 1].
            forensic: ``[B,T,6,H,W]`` per-frame forensic channels.
            audio: ``[B,C,F,T_a]`` spectrogram evidence.
            video_mask: ``[B]`` bool, ``True`` where a frame stream exists.
            audio_mask: ``[B]`` bool, ``True`` where audio exists.

        Returns:
            Dict with ``image``, ``video``, ``audio`` and ``fused`` logits, plus
            the sequences, embeddings and AR/heat diagnostics.
        """
        if rgb.ndim != 5 or rgb.shape[2] != 3:
            raise ValueError(f"rgb must be [B,T,3,H,W], got {tuple(rgb.shape)}")
        if forensic.shape != (rgb.shape[0], rgb.shape[1], 6, *rgb.shape[-2:]):
            raise ValueError("forensic must be [B,T,6,H,W] matching rgb")

        frame_features = self.frame_embeddings(rgb, forensic)
        frame_logits = self.image_head(frame_features)      # [B, T, 2]
        if video_mask is not None:
            mask = video_mask.to(frame_logits.dtype).view(-1, 1, 1)
            image_logits = ((frame_logits * mask).sum(dim=1)
                            / mask.sum(dim=1).clamp_min(1.0))
        else:
            image_logits = frame_logits.mean(dim=1)

        video_sequence, video_tokens = self.video_branch.forward_sequence(rgb, forensic)
        audio_sequence, audio_tokens = self.audio_branch.forward_sequence(audio)
        if self.use_ssm:
            video_sequence = self.video_ssm(video_sequence)
            audio_sequence = self.audio_ssm(audio_sequence)

        out: dict = {"image": image_logits, "image_frames": frame_logits,
                     "video_tokens": video_tokens, "audio_tokens": audio_tokens,
                     "video_sequence": video_sequence, "audio_sequence": audio_sequence}

        video_heat_features = audio_heat_features = None
        if self.use_autoregressive:
            video_ar = self.video_ar(video_sequence)
            audio_ar = self.audio_ar(audio_sequence)
            out.update({"video_residual": video_ar["residual"],
                        "audio_residual": audio_ar["residual"],
                        "video_step_logits": video_ar["logits"],
                        "audio_step_logits": audio_ar["logits"]})
            if self.use_heat_sensor:
                video_heat = self.video_heat(video_ar["residual"])
                audio_heat = self.audio_heat(audio_ar["residual"])
                video_heat_features = video_heat["features"]
                audio_heat_features = audio_heat["features"]
                out.update({"video_heat": video_heat["heat"],
                            "audio_heat": audio_heat["heat"],
                            "video_spikes": video_heat["spikes"],
                            "audio_spikes": audio_heat["spikes"],
                            "video_spike_rate": video_heat["spike_rate"],
                            "audio_spike_rate": audio_heat["spike_rate"]})

        decisions = self.fusion(video_sequence, audio_sequence,
                                video_mask=video_mask, audio_mask=audio_mask,
                                video_heat=video_heat_features,
                                audio_heat=audio_heat_features)
        out.update({k: v for k, v in decisions.items()
                    if k in {"fused", "video", "audio"}})
        return out

    # ------------------------------------------------------------ optimisation
    def parameter_groups(self, lr: float, *, image_lr: float | None = None,
                         video_lr: float | None = None,
                         audio_lr: float | None = None,
                         fusion_lr: float | None = None) -> list[dict]:
        """Per-branch learning rates; falls back to one group when all are None."""
        groups = []
        if image_lr is not None:
            groups.append({"params": list(self.image_branch.parameters())
                           + list(self.image_head.parameters()), "lr": image_lr})
        if video_lr is not None:
            params = list(self.video_branch.parameters())
            if self.use_ssm:
                params += list(self.video_ssm.parameters())
            if self.use_autoregressive:
                params += list(self.video_ar.parameters())
            groups.append({"params": params, "lr": video_lr})
        if audio_lr is not None:
            params = list(self.audio_branch.parameters())
            if self.use_ssm:
                params += list(self.audio_ssm.parameters())
            if self.use_autoregressive:
                params += list(self.audio_ar.parameters())
            groups.append({"params": params, "lr": audio_lr})
        if fusion_lr is not None:
            groups.append({"params": list(self.fusion.parameters()), "lr": fusion_lr})
        if not groups:
            groups.append({"params": [p for p in self.parameters() if p.requires_grad],
                           "lr": lr})
        return groups

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(config: dict) -> OracleMultimodal:
    """Rebuild a model from a checkpoint's ``model_config``."""
    return OracleMultimodal(**{k: v for k, v in config.items()
                               if k in _BUILD_KEYS})


_BUILD_KEYS = {
    "image_width", "image_blocks", "image_grid", "video_width", "video_blocks",
    "video_grid", "audio_width", "audio_blocks", "audio_in_channels",
    "audio_freq_bins", "audio_time_bins", "fusion_width", "heads", "dropout", "num_classes",
    "manipulation_types", "frames", "delta_dim", "use_ssm", "use_autoregressive", "use_heat_sensor",
    "ssm_state_dim", "ssm_expand", "ar_hidden", "heat_decay", "heat_threshold",
    "heat_temperature", "readout",
}


def load_checkpoint(path, map_location="cpu"):
    """Load a checkpoint and rebuild the model it describes."""
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model = build_model(payload.get("model_config") or payload["config"])
    state = payload.get("model") or payload.get("state_dict")
    model.load_state_dict(state, strict=True)
    return model, payload
