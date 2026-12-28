"""Architecture guarantees for The Oracle.

These are the properties the licence rests on, so they are tested rather than
asserted in prose:

* no convolution and no pretrained weights anywhere,
* the operator is exactly invariant under the square group (90/180/270 degrees),
* resampling the input does not change the operator,
* the thermal delta scan is live and its gate actually reads the node heat.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oracle import OracleMultimodal                      # noqa: E402
from oracle.stencil import ThermalDeltaScan              # noqa: E402

SMALL = dict(image_width=32, image_blocks=2, image_grid=16, video_width=32,
             video_blocks=1, video_grid=4, audio_width=32, audio_blocks=1,
             fusion_width=32, heads=2, frames=2, delta_dim=8)


def build(**overrides) -> OracleMultimodal:
    torch.manual_seed(0)
    return OracleMultimodal(**{**SMALL, **overrides}).eval()


def sample(size: int = 64, seed: int = 0, noise: float = 1.0):
    """A smooth coloured field plus six forensic-like channels.

    ``noise=0`` keeps the field band-limited, which is the right input for an
    equivariance test: a broadband field cannot be rotated by bilinear sampling
    without loss, so the measurement would report the interpolator, not the
    operator.
    """
    generator = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size),
                            indexing="ij")
    base = torch.sin(3 * xx + 0.7) * torch.cos(2 * yy - 0.4)
    rgb = torch.stack([0.5 + 0.4 * base, 0.5 + 0.4 * base * 0.9,
                       0.5 + 0.4 * base * 1.1], dim=0)[None, None]
    rgb = rgb + 0.02 * noise * torch.randn(rgb.shape, generator=generator)
    forensic = torch.stack([base * (1 + 0.2 * i) for i in range(6)], dim=0)[None, None]
    forensic = forensic + 0.05 * noise * torch.randn(forensic.shape, generator=generator)
    audio = torch.zeros(1, 5, 16, 40)
    return rgb, forensic, audio


def image_logits(model: OracleMultimodal, rgb, forensic, audio) -> torch.Tensor:
    with torch.no_grad():
        out = model(rgb, forensic, audio)
    return torch.softmax(out["image"].float(), dim=-1)[0]


def test_no_convolution_anywhere():
    model = build()
    named = [name for name, _ in model.named_modules() if "conv" in name.lower()]
    assert named == []
    assert sum(1 for module in model.modules()
               if isinstance(module, torch.nn.Conv1d | torch.nn.Conv2d
                             | torch.nn.Conv3d)) == 0
    assert sum(1 for name, _ in model.named_parameters() if "conv" in name.lower()) == 0


def test_no_pretrained_or_torchvision_import():
    for path in (ROOT / "oracle").glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "torchvision" not in source, f"{path.name} pulls in torchvision"
        assert "load_pretrained" not in source, f"{path.name} can load pretrained weights"


@pytest.mark.parametrize("turns", [1, 2, 3])
def test_square_group_rotation_is_bit_exact(turns: int):
    """A 90/180/270 degree turn must not change the decision at all."""
    model = build()
    rgb, forensic, audio = sample()
    base = image_logits(model, rgb, forensic, audio)
    turned = image_logits(model, torch.rot90(rgb, turns, dims=(-2, -1)),
                          torch.rot90(forensic, turns, dims=(-2, -1)), audio)
    assert torch.allclose(base, turned, atol=1e-6), float((base - turned).abs().max())


@pytest.mark.parametrize("angle,tolerance", [(13.0, 0.02), (45.0, 0.05)])
def test_continuous_rotation_stays_near_the_resampling_floor(angle: float,
                                                             tolerance: float):
    """At arbitrary angles the residual is the bilinear resampling of the input.

    45 degrees is the worst case: a square lattice sampled along the diagonal is
    the least like itself. The operator is not the source of this error - the
    exact square-group test above is bit-exact, and a CNN cannot pass either.
    """
    import math

    import torch.nn.functional as F

    model = build(image_width=64)
    rgb, forensic, audio = sample(128, noise=0.0)
    base = image_logits(model, rgb, forensic, audio)

    radians = angle * math.pi / 180.0
    cosine, sine = math.cos(radians), math.sin(radians)
    theta = torch.tensor([[[cosine, -sine, 0.0], [sine, cosine, 0.0]]])

    def turn(tensor):
        frames = tensor.shape[1]
        grid = F.affine_grid(theta, (frames, 3, tensor.shape[-2], tensor.shape[-1]),
                             align_corners=False)
        flat = tensor.reshape(frames, tensor.shape[2], *tensor.shape[-2:])
        return F.grid_sample(flat, grid, mode="bilinear", padding_mode="border",
                             align_corners=False).reshape(1, frames, -1, *tensor.shape[-2:])

    turned = image_logits(model, turn(rgb), turn(forensic), audio)
    assert float((base - turned).abs().max()) < tolerance


def test_resolution_does_not_change_the_operator():
    """Zooming the same field must not move the decision."""
    model = build()
    audio = torch.zeros(1, 5, 16, 40)
    probabilities = []
    for size in (64, 128, 256):
        rgb, forensic, _ = sample(size)
        probabilities.append(float(image_logits(model, rgb, forensic, audio)[1]))
    spread = max(probabilities) - min(probabilities)
    assert spread < 5e-3, probabilities


def test_forward_shapes_and_gradients():
    model = build()
    rgb, forensic, audio = sample(48)
    rgb = rgb.expand(2, 2, -1, -1, -1).contiguous()
    forensic = forensic.expand(2, 2, -1, -1, -1).contiguous()
    audio = audio.expand(2, -1, -1, -1).contiguous()

    out = model(rgb, forensic, audio)
    for head in ("image", "video", "audio", "fused"):
        assert out[head].shape == (2, 5)
    assert out["image_frames"].shape == (2, 2, 5)

    total = sum(out[head].sum() for head in ("image", "video", "audio", "fused"))
    total.backward()
    gradient = sum(p.grad.abs().sum() for p in model.parameters() if p.grad is not None)
    assert float(gradient) > 0


def test_thermal_scan_gate_reads_heat():
    """The delta decay must depend on the node temperature, not only on the token."""
    torch.manual_seed(0)
    scan = ThermalDeltaScan(width=16, delta_dim=8, levels=6).eval()
    # The gate starts closed (zero weights) so training can open it; give it a
    # live weight here so the sensitivity itself is what is under test.
    torch.nn.init.normal_(scan.heat_gate.weight, std=1.0)
    scan.heat_gate.bias.data.normal_(std=0.5)
    tokens = torch.randn(2, 24, 16)
    coords = torch.randn(2, 24, 2) * 0.3
    e1 = torch.nn.functional.normalize(torch.randn(2, 24, 2), dim=-1)

    from oracle.stencil import sweep_weights
    weights = sweep_weights(coords, e1, 1, scan.levels)

    cold = scan(tokens, weights, torch.zeros(2, 24))
    hot = scan(tokens, weights, torch.rand(2, 24) * 4.0)
    assert not torch.allclose(cold, hot, atol=1e-6)


def test_thermal_scan_is_rotation_equivariant():
    """Rotating the geometry must permute nothing: the scan is frame-relative."""
    torch.manual_seed(0)
    scan = ThermalDeltaScan(width=16, delta_dim=8, levels=6).eval()
    tokens = torch.randn(1, 24, 16)
    energy = torch.rand(1, 24)
    coords = torch.randn(1, 24, 2) * 0.4
    e1 = torch.nn.functional.normalize(torch.randn(1, 24, 2), dim=-1)

    from oracle.stencil import sweep_weights
    base = scan(tokens, sweep_weights(coords, e1, 1, scan.levels), energy)

    # Rotate the geometry: coordinates and frame turn together.
    import math

    angle = 0.7
    rotation = torch.tensor([[math.cos(angle), -math.sin(angle)],
                             [math.sin(angle), math.cos(angle)]])
    turned = scan(tokens, sweep_weights(coords @ rotation.T, e1 @ rotation.T,
                                        1, scan.levels), energy)
    assert torch.allclose(base, turned, atol=1e-6)
