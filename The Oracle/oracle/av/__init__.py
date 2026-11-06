"""The Oracle audiovisual stack: video, audio and joint deepfake detection.

The image Oracle is unchanged and its checkpoint stays valid. This package adds
three things around it, all built from the same isotropic-stencil primitives:

- :class:`oracle.av.video_branch.OracleVideoBranch` — a 3D (time, y, x) stencil
- :class:`oracle.av.audio_branch.OracleAudioBranch` — the 2D stencil over a
  time-frequency lattice
- :class:`oracle.av.fusion.OracleAVFusion` — cross-modal attention with
  separate video, audio and fused decisions

:mod:`oracle.av.explain` turns any of those decisions into ranked, readable
evidence.
"""

from .audio_branch import OracleAudioBranch
from .audio_features import audio_evidence
from .detector import OracleAVDetector
from .explain import attribute_channels, attribute_frames, explain_av, explain_image
from .fusion import OracleAVFusion
from .stencil3d import IsotropicMessageBlock3D, grid3d, local_frame3d
from .video_branch import OracleVideoBranch

__all__ = [
    "OracleAVDetector",
    "OracleAudioBranch",
    "OracleVideoBranch",
    "OracleAVFusion",
    "IsotropicMessageBlock3D",
    "grid3d",
    "local_frame3d",
    "audio_evidence",
    "explain_image",
    "explain_av",
    "attribute_channels",
    "attribute_frames",
]
