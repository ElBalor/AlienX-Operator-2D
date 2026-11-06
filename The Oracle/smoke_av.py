"""Smoke check for the Oracle audiovisual stack.

Verifies, on synthetic tensors, that:
  * the image checkpoint loads into the frozen image branch unchanged,
  * the video, audio and fusion branches produce the documented shapes,
  * gradients reach only the trainable branches and never the frozen image model,
  * a missing audio track or missing video stream is handled without an error,
  * both explanation paths return readable reasons.

This is a pipeline check. Synthetic accuracy is not evidence of detection
quality, and nothing here measures real deepfake performance.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from oracle.av import (  # noqa: E402
    OracleAVDetector,
    audio_evidence,
    explain_av,
    explain_image,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-checkpoint", default=None,
                        help="Optional best.pt to verify checkpoint compatibility.")
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(0)

    print("== build ==")
    detector = OracleAVDetector(args.image_checkpoint, frames=args.frames).to(device)
    frozen = sum(p.numel() for p in detector.image.parameters())
    trainable = detector.trainable_parameter_count()
    print(f"image branch (frozen): {frozen:,} params")
    print(f"trainable av params:  {trainable:,} params")
    assert all(not p.requires_grad for p in detector.image.parameters()), \
        "frozen image branch must have no gradients"

    batch, frames, size = 1, args.frames, args.image_size
    rgb = torch.rand(batch, frames, 3, size, size, device=device)
    forensic = torch.randn(batch, frames, 6, size, size, device=device) * 0.5
    waveform = torch.randn(batch, 16000, device=device) * 0.1
    audio = audio_evidence(waveform, 16000).to(device)
    print(f"audio evidence shape: {tuple(audio.shape)}")

    print("\n== forward ==")
    outputs = detector(rgb, forensic, audio)
    for key in ("fused", "video", "audio"):
        assert outputs[key].shape == (batch, 2), f"{key} wrong shape"
        print(f"{key} logits: {tuple(outputs[key].shape)}")

    print("\n== backward ==")
    loss = sum(torch.nn.functional.cross_entropy(outputs[k], torch.zeros(batch, dtype=torch.long,
                                                                        device=device))
               for k in ("fused", "video", "audio"))
    loss.backward()
    no_grad_on_image = all(p.grad is None for p in detector.image.parameters())
    got_grad = [name for name, p in detector.named_parameters()
                if p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0]
    print(f"image params received grad: {not no_grad_on_image}")
    print(f"trainable params with nonzero grad: {len(got_grad)}")
    assert no_grad_on_image, "frozen image branch must not receive gradients"
    assert got_grad, "no trainable parameter received a gradient"
    detector.zero_grad(set_to_none=True)

    print("\n== missing modality ==")
    masks = {
        "audio absent": (None, torch.zeros(batch, dtype=torch.bool, device=device)),
        "video absent": (torch.zeros(batch, dtype=torch.bool, device=device), None),
    }
    for label, (video_mask, audio_mask) in masks.items():
        out = detector(rgb, forensic, audio, video_mask=video_mask, audio_mask=audio_mask)
        values = out["fused"].softmax(-1)[0, 1].item()
        assert torch.isfinite(out["fused"]).all(), f"{label} produced non-finite logits"
        print(f"{label}: fused fake prob {values:.4f} (finite)")

    print("\n== image explanation ==")
    single_rgb = rgb[0, 0].unsqueeze(0)
    single_forensic = forensic[0, 0].unsqueeze(0)
    report = explain_image(detector.image, single_rgb, single_forensic)
    print(f"verdict: {report['verdict']}  p(fake)={report['fake_probability']:.4f}")
    for reason in report["reasons"]:
        print(f"  - {reason}")
    assert len(report["reasons"]) == 3
    assert len(report["contributions"]) == 6

    print("\n== audiovisual explanation ==")
    av_report = explain_av(detector, rgb, forensic, audio)
    print(f"verdict: {av_report['verdict']}  p(fake)={av_report['fake_probability']:.4f}")
    print(f"video: {av_report['modalities']['video']}")
    print(f"audio: {av_report['modalities']['audio']}")
    for reason in av_report["reasons"]:
        print(f"  - {reason}")
    assert len(av_report["frame_contributions"]) == frames

    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
