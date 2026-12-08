"""A small SYNTHETIC dataset in the exact teacher format, for smoke tests without PersonaPlex.

    python -m qwen_avatar.synthetic --out /tmp/qa_synth [--sessions 12] [--seconds 40]

Audio is speech-like (voiced harmonics with a moving pitch, syllable-rate envelope, pauses);
the "teacher" motion is a smooth function of the audio envelope (mouth opening follows the
loudness, with a little lag), so a correct pipeline visibly learns it. The Helium array is a
fixed random projection of the motion. Only for testing the plumbing: features, multi-GPU
training, checkpoint resume, evaluation, the runtime engine and the service.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

SR, STEP = 24_000, 1920


def speechlike(rng, seconds: float) -> tuple[np.ndarray, np.ndarray]:
    n = int(seconds * SR) // STEP * STEP
    t = np.arange(n) / SR
    f0 = 110 + 60 * rng.random() + 25 * np.sin(2 * np.pi * 0.7 * t + rng.random() * 6)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    voiced = sum(np.sin(h * phase) / h for h in range(1, 12))
    syl = 0.5 + 0.5 * np.sin(2 * np.pi * (3.0 + rng.random()) * t + rng.random() * 6)
    env = syl ** 2
    # pauses: ~30% of 1-2 s blocks are silent
    block = (np.arange(n) // int(1.5 * SR))
    keep = rng.random(block.max() + 1) > 0.3
    env = env * keep[block]
    noise = 0.02 * rng.standard_normal(n)
    x = (0.25 * voiced * env + noise * env).astype(np.float32)
    return x, env.astype(np.float32)


def motion_from_env(env: np.ndarray, rng) -> np.ndarray:
    steps = env.size // STEP
    fr = env[: steps * STEP].reshape(steps * 2, STEP // 2).mean(1)        # 25 fps loudness
    fr = np.convolve(fr, np.ones(3) / 3, mode="same")                       # smooth
    fr = np.concatenate([[fr[0]], fr[:-1]])                                 # 40 ms lag
    basis = rng.standard_normal((2, 32)).astype(np.float32)
    head = 0.05 * np.sin(np.arange(steps * 2)[:, None] * 0.05 + np.arange(32)[None] * 0.3)
    m = fr[:, None] * basis[0] * 0.8 + 0.2 * basis[1] + head
    return m.reshape(steps, 2, 32).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sessions", type=int, default=12)
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--helium", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    proj = np.random.default_rng(999).standard_normal((64, 4096)).astype(np.float32) * 0.2
    for i in range(a.sessions):
        rng = np.random.default_rng([a.seed, i])
        x, env = speechlike(rng, a.seconds * (0.7 + 0.6 * rng.random()))
        motion = motion_from_env(env, np.random.default_rng(7))
        steps = motion.shape[0]
        name = f"s00_{i:05d}"
        np.save(out / f"{name}.audio.npy", (np.clip(x, -1, 1) * 32767).astype(np.int16))
        np.save(out / f"{name}.motion.npy", motion)
        if a.helium:
            h = motion.reshape(steps, 64) @ proj + 0.05 * rng.standard_normal((steps, 4096))
            np.save(out / f"{name}.helium.npy", h.astype(np.float16))
        step_rms = np.sqrt((x[: steps * STEP].reshape(steps, STEP) ** 2).mean(1))
        speech = step_rms > 0.006
        np.save(out / f"{name}.speech.npy", speech)
        np.save(out / f"{name}.user_rms.npy", np.zeros(steps, np.float32))
        (out / f"{name}.json").write_text(json.dumps({
            "name": name, "steps": steps, "seconds": steps * 0.08, "speech_s": float(speech.sum()) * 0.08,
            "voice": "synthetic", "turns": [], "text": "", "shard": 0, "synthetic": True,
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    print(f"[synthetic] {a.sessions} sessions -> {out}")


if __name__ == "__main__":
    main()
