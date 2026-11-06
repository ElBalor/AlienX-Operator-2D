"""The Oracle image-level forensic models."""

from .model import OracleDetector
from .hybrid import OracleHybridDetector


def build_model(config: dict, *, load_pretrained: bool = False):
    """Build a model from run/checkpoint configuration."""
    architecture = config.get("architecture", "legacy")
    if architecture == "hybrid":
        return OracleHybridDetector(
            width=int(config.get("width", 128)),
            blocks=int(config.get("blocks", 3)),
            grid_size=int(config.get("grid_size", 14)),
            attention=config.get("attention", "complex"),
            pretrained=load_pretrained,
        )
    if architecture != "legacy":
        raise ValueError(f"Unknown Oracle architecture: {architecture}")
    return OracleDetector(
        width=int(config.get("width", 128)),
        blocks=int(config.get("blocks", 3)),
        grid_size=int(config.get("grid_size", 24)),
        input_mode=config.get("input_mode", "forensic"),
        spatial_encoder=config.get("spatial_encoder", "isn"),
        attention=config.get("attention", "complex"),
        pooling=config.get("pooling", "attention"),
    )

__all__ = ["OracleDetector", "OracleHybridDetector", "build_model"]
