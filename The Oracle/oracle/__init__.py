"""The Oracle — a universal truth oracle.

One stencil-only model that reads any input (image, video or audio) and names
the manipulation family behind it: real, ai_generated, deepfake, face2face,
faceswap, neuraltextures, real_art. No convolution, no pretrained backbone,
no separate image/AV split.

Public surface:

    from oracle import OracleMultimodal, build_model, forensic_features

One model, three modalities, four decisions, no convolution anywhere.
"""

from .features import forensic_features
from .model import (DEFAULT_NUM_CLASSES, MANIPULATION_PRESETS,
                    MANIPULATION_TYPES, OracleMultimodal, build_model,
                    load_checkpoint, manipulation_types_for)
from .stencil import (ComplexQSA, IsotropicMessageBlock, IsotropicMessageBlock3D,
                      ThermalDeltaScan)

__all__ = [
    "OracleMultimodal", "build_model", "load_checkpoint", "forensic_features",
    "MANIPULATION_PRESETS", "MANIPULATION_TYPES", "manipulation_types_for",
    "IsotropicMessageBlock", "IsotropicMessageBlock3D", "ComplexQSA",
    "ThermalDeltaScan",
]
