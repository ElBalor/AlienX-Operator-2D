"""Deterministic audio evidence channels for the Oracle audio branch.

These play the same role the six forensic channels play for images: a fixed,
interpretable, multi-view reading of the signal that a network does *not* have
to learn to compute. They are evidence, not proof. Each channel can also
respond to ordinary telephony codecs, noise suppression, room acoustics and
normalisation, so an ablation that removes them is part of any honest claim.

Channel order:
    0. log-mel magnitude, per-channel RMS normalised
    1. first temporal difference (onset / transition energy)
    2. second temporal difference (curvature of the spectral envelope)
    3. contrast: log-mel minus that frame's own mean, i.e. formant emphasis
    4. high-band ratio: energy fraction above ``high_band_hz``

Channels 1-4 are cheap residual views. Channel 4 targets the vocoder
artefacts that TTS and voice-conversion systems tend to leave in the top of the
band, but a band-limited genuine recording produces a similar signature, so it
must not be interpreted alone.
"""

from __future__ import annotations

import torch
import torchaudio


def _rms_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    scale = x.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(eps)
    return (x / scale).clamp(-8.0, 8.0)


def audio_evidence(waveform: torch.Tensor, sample_rate: int = 16000, *,
                   n_mels: int = 64, n_fft: int = 512, hop_length: int = 160,
                   high_band_hz: float = 6000.0, eps: float = 1e-6) -> torch.Tensor:
    """Build ``[B, 5, n_mels, T]`` audio evidence channels.

    Args:
        waveform: ``[B, samples]`` or ``[B, 1, samples]`` float audio in [-1, 1].
        sample_rate: Sample rate of ``waveform``.
        n_mels: Mel bands; becomes the frequency axis of the audio lattice.
        n_fft / hop_length: STFT settings.
        high_band_hz: Boundary for the high-band ratio channel.

    The transform is stateless and deterministic, so the same clip always maps
    to the same tensor on CPU or GPU.
    """
    if waveform.ndim == 3 and waveform.shape[1] == 1:
        waveform = waveform[:, 0]
    if waveform.ndim != 2:
        raise ValueError(f"waveform must be [B,samples], got {tuple(waveform.shape)}")
    if waveform.shape[1] < n_fft:
        waveform = torch.nn.functional.pad(waveform, (0, n_fft - waveform.shape[1]))

    waveform = waveform.float().clamp(-1.0, 1.0)
    device = waveform.device

    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length,
        n_mels=n_mels, power=2.0,
    ).to(device)
    spectrogram = mel(waveform)
    log_mel = torch.log(spectrogram + eps)

    delta1 = torch.diff(log_mel, dim=-1, prepend=log_mel[..., :1])
    delta2 = torch.diff(delta1, dim=-1, prepend=delta1[..., :1])
    contrast = log_mel - log_mel.mean(dim=1, keepdim=True)

    # Each channel is [B, n_mels, T]; add an explicit channel axis so they stack
    # as [B, 5, n_mels, T] rather than being merged into the frequency axis.
    log_mel = log_mel.unsqueeze(1)
    delta1 = delta1.unsqueeze(1)
    delta2 = delta2.unsqueeze(1)
    contrast = contrast.unsqueeze(1)

    # High-band ratio needs linear-frequency energy, so take it from the STFT and
    # fold the same time frames back onto the mel time axis.
    stft = torch.stft(waveform, n_fft=n_fft, hop_length=hop_length,
                      window=torch.hann_window(n_fft, device=device),
                      return_complex=True)
    power = stft.abs().square()
    freqs = torch.linspace(0.0, sample_rate / 2.0, power.shape[1], device=device)
    high_mask = (freqs >= high_band_hz).float()[None, :, None]
    high = (power * high_mask).sum(dim=1, keepdim=True)
    total = power.sum(dim=1, keepdim=True).clamp_min(eps)
    ratio = high / total
    ratio = torch.nn.functional.interpolate(ratio, size=log_mel.shape[-1],
                                            mode="nearest")
    # One ratio per time frame; broadcast it across mel bands so every node of
    # the audio lattice carries the same high-band reading.
    ratio = ratio.unsqueeze(1).expand(-1, 1, n_mels, -1)

    channels = torch.cat((
        _rms_normalize(log_mel),
        _rms_normalize(delta1),
        _rms_normalize(delta2),
        _rms_normalize(contrast),
        _rms_normalize(ratio),
    ), dim=1)
    return channels
