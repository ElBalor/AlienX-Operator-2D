"""Cross-modal fusion for The Oracle, with per-modality decisions preserved.

The product requirement is three answers, not one: *is the video fake*, *is the
audio fake*, and *is the pair jointly fake*. A late-fusion head that collapses
to a single logit destroys the first two, so this module keeps three separate
heads over shared evidence and adds a cross-modal attention step that lets the
audio tokens look at video tokens and vice versa.

Missing modalities are handled explicitly with learned null tokens rather than
by zero-padding. A clip with no audio track must not look like a clip whose
audio is silent-but-real, and zeros would blur that distinction.
"""

from __future__ import annotations

import torch
from torch import nn


class OracleAVFusion(nn.Module):
    """Fuse video and audio token sequences into fused and per-modality logits.

    Args:
        video_width: Channel width of ``OracleVideoBranch``.
        audio_width: Channel width of ``OracleAudioBranch``.
        width: Shared fusion width.
        heads: Attention heads for cross-modal attention.
        dropout: Dropout before each classifier.
        hidden: Hidden size of the classifiers.
    """

    def __init__(self, video_width: int = 128, audio_width: int = 128,
                 width: int = 256, heads: int = 4, dropout: float = 0.2,
                 hidden: int = 256):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.width = width

        self.video_projection = nn.Sequential(nn.LayerNorm(video_width),
                                              nn.Linear(video_width, width), nn.GELU())
        self.audio_projection = nn.Sequential(nn.LayerNorm(audio_width),
                                              nn.Linear(audio_width, width), nn.GELU())

        # Learned stand-ins for an absent modality.
        self.null_video = nn.Parameter(torch.zeros(width))
        self.null_audio = nn.Parameter(torch.zeros(width))

        self.video_to_audio = nn.MultiheadAttention(width, heads, dropout=dropout,
                                                    batch_first=True)
        self.audio_to_video = nn.MultiheadAttention(width, heads, dropout=dropout,
                                                    batch_first=True)
        self.cross_norm_v = nn.LayerNorm(width)
        self.cross_norm_a = nn.LayerNorm(width)

        self.pool_query = nn.Parameter(torch.empty(2 * width))
        nn.init.normal_(self.pool_query, std=(2 * width) ** -0.5)

        def classifier(in_features: int) -> nn.Sequential:
            return nn.Sequential(nn.LayerNorm(in_features), nn.Dropout(dropout),
                                 nn.Linear(in_features, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, 2))

        # The fused head reads both modality embeddings, so it is twice as wide.
        self.fused_head = classifier(2 * width)
        self.video_head = classifier(width)
        self.audio_head = classifier(width)

    def forward(self, video_embedding: torch.Tensor, video_tokens: torch.Tensor,
                audio_embedding: torch.Tensor, audio_tokens: torch.Tensor,
                video_mask: torch.Tensor | None = None,
                audio_mask: torch.Tensor | None = None) -> dict:
        """Return logits for fused, video-only and audio-only decisions.

        Args:
            video_embedding: ``[B, video_width]``.
            video_tokens: ``[B, Nv, video_width]``.
            audio_embedding: ``[B, audio_width]``.
            audio_tokens: ``[B, Na, audio_width]``.
            video_mask: ``[B]`` bool, ``True`` where a video stream exists.
            audio_mask: ``[B]`` bool, ``True`` where an audio stream exists.

        Returns:
            Dict with ``fused``, ``video`` and ``audio`` logits, each ``[B, 2]``,
            plus the modality masks actually applied.
        """
        batch = video_embedding.shape[0]
        device = video_embedding.device
        video_mask = torch.ones(batch, dtype=torch.bool, device=device) \
            if video_mask is None else video_mask.bool()
        audio_mask = torch.ones(batch, dtype=torch.bool, device=device) \
            if audio_mask is None else audio_mask.bool()

        v_embed = self.video_projection(video_embedding)
        a_embed = self.audio_projection(audio_embedding)
        v_tokens = self.video_projection(video_tokens)
        a_tokens = self.audio_projection(audio_tokens)

        # Replace absent modalities with the learned null token and mask their
        # key/value positions so attention cannot read them.
        v_present = video_mask[:, None, None]
        a_present = audio_mask[:, None, None]
        v_embed = torch.where(v_present[..., 0], v_embed, self.null_video.expand(batch, -1))
        a_embed = torch.where(a_present[..., 0], a_embed, self.null_audio.expand(batch, -1))
        v_tokens = torch.where(v_present, v_tokens, self.null_video.expand_as(v_tokens))
        a_tokens = torch.where(a_present, a_tokens, self.null_audio.expand_as(a_tokens))

        # A key-padding mask of True means "ignore this position".
        v_pad = ~video_mask[:, None].expand(batch, v_tokens.shape[1])
        a_pad = ~audio_mask[:, None].expand(batch, a_tokens.shape[1])

        cross_v, _ = self.video_to_audio(a_tokens, v_tokens, v_tokens,
                                         key_padding_mask=v_pad, need_weights=False)
        cross_a, _ = self.audio_to_video(v_tokens, a_tokens, a_tokens,
                                         key_padding_mask=a_pad, need_weights=False)
        v_embed = self.cross_norm_v(v_embed + cross_v.mean(dim=1))
        a_embed = self.cross_norm_a(a_embed + cross_a.mean(dim=1))

        joint = torch.cat((v_embed, a_embed), dim=-1)
        weights = torch.softmax((joint * self.pool_query) / (joint.shape[-1] ** 0.5), dim=-1)
        fused = (joint * weights[..., None]).sum(dim=-1)

        return {
            "fused": self.fused_head(fused),
            "video": self.video_head(v_embed),
            "audio": self.audio_head(a_embed),
            "video_present": video_mask,
            "audio_present": audio_mask,
        }
