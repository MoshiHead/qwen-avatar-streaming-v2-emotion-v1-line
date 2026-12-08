"""Timing-preserving audio augmentation for the audio -> motion student.

The teacher's audio is PersonaPlex's voice through the Mimi decoder; at runtime the student
hears Qwen3-TTS ("Aiden") through Qwen's own codec, with exact digital silence between
clauses. Nothing here may move a sound in time (the motion labels are frame-locked), so
only pitch (phase vocoder, length kept), spectral tilt / EQ, level, low noise and silence
gating are used.
"""
from __future__ import annotations

import numpy as np
import torch

SR = 24_000
STEP = 1920


def _fit(x: torch.Tensor, n: int) -> torch.Tensor:
    if x.shape[-1] > n:
        return x[..., :n]
    if x.shape[-1] < n:
        return torch.nn.functional.pad(x, (0, n - x.shape[-1]))
    return x


def pitch_shift(x: torch.Tensor, semitones: float) -> torch.Tensor:
    import torchaudio
    if abs(semitones) < 1e-3:
        return x
    y = torchaudio.functional.pitch_shift(x.unsqueeze(0), SR, n_steps=float(semitones),
                                          bins_per_octave=12, n_fft=1024, hop_length=256)[0]
    return _fit(y, x.shape[-1])


def random_eq(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    import torchaudio.functional as AF
    y = x.unsqueeze(0)
    for _ in range(int(rng.integers(1, 4))):
        f = float(np.exp(rng.uniform(np.log(150.0), np.log(7000.0))))
        y = AF.equalizer_biquad(y, SR, f, gain=float(rng.uniform(-8.0, 8.0)),
                                Q=float(rng.uniform(0.5, 2.0)))
    if rng.random() < 0.3:
        y = AF.lowpass_biquad(y, SR, float(rng.uniform(4500.0, 9000.0)))
    if rng.random() < 0.3:
        y = AF.highpass_biquad(y, SR, float(rng.uniform(60.0, 200.0)))
    return y[0]


def gate_silence(x: torch.Tensor, thresh: float = 0.004) -> torch.Tensor:
    """Zero every 80 ms step whose RMS is below thresh (Qwen's gaps are exact zeros)."""
    n = x.shape[-1] // STEP
    if n == 0:
        return x
    v = x[: n * STEP].view(n, STEP)
    quiet = v.pow(2).mean(-1).sqrt() < thresh
    y = x.clone()
    y[: n * STEP].view(n, STEP)[quiet] = 0.0
    return y


def augment(x: torch.Tensor, rng: np.random.Generator, *, pitch: float = 3.0,
            eq: bool = True, gain_db: float = 6.0, noise_snr: tuple = (30.0, 50.0),
            gate_p: float = 0.5) -> torch.Tensor:
    """x float [N] (any device) -> augmented float [N], same length and timing."""
    y = x.float()
    if pitch > 0:
        y = pitch_shift(y, float(rng.uniform(-pitch, pitch)))
    if eq:
        y = random_eq(y, rng)
    if gain_db > 0:
        y = y * float(10.0 ** (rng.uniform(-gain_db, gain_db) / 20.0))
    if noise_snr:
        sig = y.pow(2).mean().clamp_min(1e-10)
        snr = float(rng.uniform(*noise_snr))
        g = torch.Generator(device="cpu").manual_seed(int(rng.integers(1 << 31)))
        noise = torch.randn(y.shape, generator=g).to(y.device)
        y = y + noise * (sig / (10.0 ** (snr / 10.0))).sqrt()
    if gate_p > 0 and rng.random() < gate_p:
        y = gate_silence(y)
    peak = y.abs().max().clamp_min(1e-9)
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y


VARIANTS = {
    "clean": lambda x, rng: x,
    "gated": lambda x, rng: gate_silence(x),
    "aug": lambda x, rng: augment(x, rng),
}


def variant_names(n_aug: int) -> list[str]:
    """clean, gated, then n_aug random augmentations."""
    return ["clean", "gated"] + [f"aug{i}" for i in range(max(0, n_aug))]


def apply_variant(name: str, x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    if name.startswith("aug"):
        return VARIANTS["aug"](x, rng)
    return VARIANTS[name](x, rng)
