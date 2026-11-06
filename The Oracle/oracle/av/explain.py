"""Attribution and natural-language explanation for The Oracle's decisions.

A verdict with no reason is not sellable to a public-sector buyer, and it is not
auditable if it is challenged. This module turns the model's evidence into
something an analyst can read: which forensic channel moved the decision, how
much, which frames carried it, and how the video and audio streams disagreed.

The method is deterministic occlusion, not a surrogate. Each input group is
ablated and the probability is recomputed with the real model, so the numbers
reported are true differences in the deployed decision rather than gradients
that may not reflect behaviour. Occlusion costs one forward pass per group, and
the groups are few (six channels, a handful of frames), so it stays cheap.

Nothing here establishes causation about how a file was produced. It reports
what the model responded to. A high-contribution channel is a lead for an
investigator, not a finding.
"""

from __future__ import annotations

import torch

CHANNEL_NAMES: tuple[str, ...] = (
    "high-frequency residual",
    "non-DC block-DCT energy",
    "local luminance variance",
    "red-green chroma offset",
    "blue-green chroma offset",
    "JPEG recompression difference",
)

CHANNEL_DESCRIPTIONS: dict[str, str] = {
    "high-frequency residual": (
        "the fine detail left after removing local smooth structure; generators "
        "often leave it too uniform or too periodic"
    ),
    "non-DC block-DCT energy": (
        "energy in 8x8 block transform coefficients, which exposes resampling, "
        "JPEG grids and blending seams"
    ),
    "local luminance variance": (
        "how brightness varies at short range, which changes under upscaling, "
        "denoising and diffusion-style smoothing"
    ),
    "red-green chroma offset": (
        "the red/green balance, which drifts when a face is re-lit or colour "
        "matched during a swap"
    ),
    "blue-green chroma offset": (
        "the blue/green balance, sensitive to compositing and colour transfer"
    ),
    "JPEG recompression difference": (
        "the change caused by re-encoding at quality 90; a file edited after "
        "compression, or synthesised then compressed, differs from a camera original"
    ),
}


def _fake_probability(logits: torch.Tensor) -> torch.Tensor:
    """Class-1 probability for a ``[B, 2]`` logit tensor."""
    return torch.softmax(logits.float(), dim=-1)[..., 1]


@torch.no_grad()
def attribute_channels(image_model, rgb: torch.Tensor,
                       forensic: torch.Tensor) -> dict[str, float]:
    """Occlude each forensic channel and report the drop in fake probability.

    Args:
        image_model: A built image Oracle (``forward_penultimate``/``forward``).
        rgb: ``[1, 3, H, W]`` in [0, 1]. A single image keeps the report readable.
        forensic: ``[1, 6, H, W]`` forensic channels for that image.

    Returns:
        Channel name -> signed change in fake probability when that channel is
        zeroed. Positive means the channel pushed the image toward FAKE; negative
        means it was evidence for REAL.
    """
    if rgb.shape[0] != 1:
        raise ValueError("attribute_channels explains one image at a time")
    baseline = _fake_probability(image_model(torch.cat((rgb, forensic), dim=1)))[0].item()

    contributions: dict[str, float] = {}
    for index, name in enumerate(CHANNEL_NAMES):
        ablated = forensic.clone()
        ablated[:, index] = 0.0
        probability = _fake_probability(image_model(torch.cat((rgb, ablated), dim=1)))[0].item()
        contributions[name] = baseline - probability
    return contributions


def explain_image(image_model, rgb: torch.Tensor, forensic: torch.Tensor, *,
                  threshold: float = 0.5, top_k: int = 3) -> dict:
    """Full image explanation: verdict, probability, ranked reasons.

    Args:
        image_model: Built image Oracle in eval mode.
        rgb: ``[1, 3, H, W]`` in [0, 1].
        forensic: ``[1, 6, H, W]``.
        threshold: Decision threshold from the run's calibration.
        top_k: How many reasons to surface.

    Returns:
        Dict with ``verdict``, ``fake_probability``, ``threshold``,
        ``contributions`` and a ``reasons`` list of strings ready to show a user.
    """
    image_model.eval()
    with torch.no_grad():
        probability = _fake_probability(image_model(torch.cat((rgb, forensic), dim=1)))[0].item()

    contributions = attribute_channels(image_model, rgb, forensic)
    verdict = "fake" if probability >= threshold else "real"
    confidence = probability if verdict == "fake" else 1.0 - probability

    ranked = sorted(contributions.items(), key=lambda item: abs(item[1]), reverse=True)
    reasons: list[str] = []
    for name, delta in ranked[:top_k]:
        direction = "toward AI-generated" if delta > 0 else "toward authentic"
        reasons.append(
            f"{name}: removing it moved the score {abs(delta):.3f} {direction}. "
            f"This channel captures {CHANNEL_DESCRIPTIONS[name]}."
        )

    return {
        "verdict": verdict,
        "fake_probability": probability,
        "threshold": threshold,
        "confidence": confidence,
        "contributions": contributions,
        "reasons": reasons,
        "caveat": (
            "Attribution reports what the model responded to, not proof of how "
            "the file was made. Codec, resize and camera processing can move the "
            "same channels."
        ),
    }


@torch.no_grad()
def attribute_frames(detector, rgb: torch.Tensor, forensic: torch.Tensor,
                     audio: torch.Tensor) -> list[float]:
    """Drop each frame in turn and report the change in fused fake probability.

    Args:
        detector: An ``OracleAVDetector``.
        rgb: ``[1, T, 3, H, W]``.
        forensic: ``[1, T, 6, H, W]``.
        audio: ``[1, C, F, T_a]``.

    Returns:
        Per-frame signed change in fused fake probability. Large positive values
        mark the frames that carried the fake decision, which is the first step
        toward temporal localisation.
    """
    baseline = _fake_probability(detector(rgb, forensic, audio)["fused"])[0].item()
    frames = rgb.shape[1]
    changes: list[float] = []

    for index in range(frames):
        frame_rgb = rgb.clone()
        frame_forensic = forensic.clone()
        # Repeat the neighbour so the clip keeps its length and the temporal
        # stencil sees a real frame rather than a black one.
        source = index - 1 if index > 0 else min(index + 1, frames - 1)
        frame_rgb[:, index] = rgb[:, source]
        frame_forensic[:, index] = forensic[:, source]
        probability = _fake_probability(
            detector(frame_rgb, frame_forensic, audio)["fused"])[0].item()
        changes.append(baseline - probability)
    return changes


@torch.no_grad()
def explain_av(detector, rgb: torch.Tensor, forensic: torch.Tensor, audio: torch.Tensor, *,
               threshold: float = 0.5, top_k: int = 3,
               video_mask: torch.Tensor | None = None,
               audio_mask: torch.Tensor | None = None) -> dict:
    """Explain an audiovisual decision with per-modality and per-frame detail.

    Returns a dict with three verdicts (``fused``, ``video``, ``audio``), the
    disagreement between the streams, the most suspicious frames, and reasons.

    Disagreement is the useful output for an analyst: a clip whose video reads
    authentic while its audio reads synthetic is a different finding from one
    where both are synthetic, and it points at audio-driven voice cloning rather
    than a face swap.
    """
    detector.eval()
    outputs = detector(rgb, forensic, audio,
                       video_mask=video_mask, audio_mask=audio_mask)

    fused = _fake_probability(outputs["fused"])[0].item()
    video = _fake_probability(outputs["video"])[0].item()
    audio_probability = _fake_probability(outputs["audio"])[0].item()

    verdict = lambda p: "fake" if p >= threshold else "real"  # noqa: E731
    frame_changes = attribute_frames(detector, rgb, forensic, audio)
    ranked_frames = sorted(enumerate(frame_changes), key=lambda item: item[1], reverse=True)

    reasons = [
        f"fused score {fused:.3f} ({verdict(fused)}), video {video:.3f} "
        f"({verdict(video)}), audio {audio_probability:.3f} ({verdict(audio_probability)})."
    ]
    if verdict(video) != verdict(audio_probability):
        reasons.append(
            "The two streams disagree, so the manipulation is most likely confined "
            "to one modality rather than a jointly generated clip."
        )
    top_frames = [index for index, change in ranked_frames[:top_k] if change > 0]
    if top_frames:
        reasons.append(
            "The decision rests mainly on frames "
            + ", ".join(str(index) for index in top_frames)
            + " relative to the clip baseline."
        )
    else:
        reasons.append(
            "No single frame dominates, so the evidence is spread across the clip "
            "rather than localised to a short segment."
        )

    return {
        "verdict": verdict(fused),
        "fake_probability": fused,
        "modalities": {
            "video": {"fake_probability": video, "verdict": verdict(video)},
            "audio": {"fake_probability": audio_probability,
                      "verdict": verdict(audio_probability)},
        },
        "frame_contributions": frame_changes,
        "top_frames": top_frames,
        "reasons": reasons,
        "caveat": (
            "Occlusion attribution shows which inputs the model used, not proof "
            "of provenance. Validate on your own held-out data before acting."
        ),
    }
