"""Optional six-way domain head for The Oracle hybrid checkpoint.

The released checkpoint has a single real/fake head. This module adds a second
head over the frozen 512-d fused representation so a checkpoint can also name
which trained domain an image most resembles. It never changes the binary
decisions; it is a separate output trained on the ``bucket`` column of the
mixture manifests.
"""

from __future__ import annotations

import torch
from torch import nn

# Order is the label order stored in the checkpoint, so it must stay stable.
DOMAIN_KEYS: tuple[str, ...] = (
    "ffpp",
    "synthetic_portrait",
    "synthetic_art",
    "edited_photoshop",
    "real_photo",
    "real_art",
)

DOMAIN_LABELS: dict[str, str] = {
    "ffpp": "Deepfake faces (FF++)",
    "synthetic_portrait": "AI-generated portraits",
    "synthetic_art": "AI-generated artwork",
    "edited_photoshop": "Photoshop-style edits",
    "real_photo": "Real photographs",
    "real_art": "Real artwork and paintings",
}

DOMAIN_KINDS: dict[str, str] = {
    "ffpp": "fake",
    "synthetic_portrait": "fake",
    "synthetic_art": "fake",
    "edited_photoshop": "fake",
    "real_photo": "real",
    "real_art": "real",
}


class OracleDomainHead(nn.Module):
    """Small MLP over the fused embedding; trained on frozen backbone features."""

    def __init__(self, in_features: int = 512, num_domains: int = len(DOMAIN_KEYS),
                 hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.in_features = in_features
        self.num_domains = num_domains
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_domains),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


def build_domain_head(state: dict | None, *, in_features: int = 512,
                      labels: tuple[str, ...] | None = None,
                      hidden: int = 256, dropout: float = 0.2) -> OracleDomainHead:
    """Rebuild a head from a checkpoint payload and load its weights."""
    head = OracleDomainHead(in_features=in_features,
                            num_domains=len(labels or DOMAIN_KEYS),
                            hidden=hidden, dropout=dropout)
    if state:
        head.load_state_dict(state, strict=True)
    return head
