"""Lip-sync QA: run audio through the exact runtime path and write MP4s.

    # any audio, e.g. real Qwen3-TTS "Aiden" clauses (no labels exist for those)
    python -m qwen_avatar.preview --student runs/audio_student/best.pt \
        --renderer weights/renderer_narrow.pt --mimi weights/mimi.safetensors \
        --wav aiden1.wav --wav aiden2.wav --out previews/

    # held-out teacher sessions: teacher | student side by side + error and lag numbers
    python -m qwen_avatar.preview ... --data DATA --sessions 3 --out previews/

Printed `lag` is a label-free measure: the delay (in 40 ms frames) that best aligns motion
speed with audio-energy change. >0 means the video is late. On teacher sessions compare
the student's value with the teacher's on the same audio.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

SR, STEP, FPS = 24_000, 1920, 25


def write_wav(path, pcm_i16: np.ndarray, sr: int = SR):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.ascontiguousarray(pcm_i16, dtype=np.int16).tobytes())


def write_video(path, frames: np.ndarray, pcm_i16: np.ndarray, fps: int = FPS, sr: int = SR):
    """frames uint8 RGB [n,H,W,3] + int16 audio -> MP4 (ffmpeg), else AVI + WAV."""
    path = Path(path)
    n, H, W, _ = frames.shape
    ff = shutil.which("ffmpeg")
    if ff:
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "a.wav"
            write_wav(wav, pcm_i16, sr)
            cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-i", str(wav),
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                   "-c:a", "aac", "-b:a", "128k", "-shortest", str(path)]
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            p.stdin.write(np.ascontiguousarray(frames).tobytes())
            p.stdin.close()
            if p.wait() != 0:
                raise RuntimeError("ffmpeg failed")
        return path
    import cv2
    alt = path.with_suffix(".avi")
    vw = cv2.VideoWriter(str(alt), cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
    for f in frames:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()
    write_wav(path.with_suffix(".wav"), pcm_i16, sr)
    print(f"[preview] no ffmpeg: wrote {alt} + {path.with_suffix('.wav')} (mux them yourself)")
    return alt


def sync_lag(pcm_f32: np.ndarray, motion_frames: np.ndarray, max_lag: int = 8):
    """Lag (frames) that best aligns |d motion| with |d log-energy|; >0 = video late."""
    hop = SR // FPS
    n = min(motion_frames.shape[0], pcm_f32.size // hop)
    if n < 20:
        return 0, 0.0
    e = np.log(np.sqrt(np.mean(pcm_f32[: n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-4)
    de = np.abs(np.diff(e))
    mv = np.linalg.norm(np.diff(motion_frames[:n].reshape(n, -1), axis=0), axis=1)
    de, mv = de - de.mean(), mv - mv.mean()
    best, arg = -2.0, 0
    for lag in range(-max_lag, max_lag + 1):
        a = mv[lag:] if lag >= 0 else mv[:lag]
        b = de[: len(de) - lag] if lag >= 0 else de[-lag:]
        c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        if c > best:
            best, arg = c, lag
    return arg, best


def load_24k(path) -> np.ndarray:
    from qwen_avatar.features import load_audio
    return load_audio(path, SR)


def render_all(eng, motion: np.ndarray) -> np.ndarray:
    import torch
    flat = torch.from_numpy(motion.reshape(-1, 32))
    eng.render_cursor = 0
    return np.concatenate([eng.render(flat[i:i + 50]) for i in range(0, flat.shape[0], 50)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--renderer", required=True)
    ap.add_argument("--mimi", required=True)
    ap.add_argument("--wav", action="append", default=[])
    ap.add_argument("--data", default="")
    ap.add_argument("--sessions", type=int, default=3, help="N held-out sessions (train.py's split)")
    ap.add_argument("--val_pct", type=float, default=5.0)
    ap.add_argument("--max_s", type=float, default=60.0)
    ap.add_argument("--out", default="previews")
    ap.add_argument("--gain", type=float, default=None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from qwen_avatar.engine import AudioMotionEngine
    eng = AudioMotionEngine(a.student, a.renderer, a.mimi, a.device, motion_gain=a.gain, warmup=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    for w in a.wav:
        pcm = load_24k(w)[: int(a.max_s * SR)]
        eng.reset()
        motion = eng.run_clip(pcm)
        frames = render_all(eng, motion)
        lag, c = sync_lag(pcm, motion.reshape(-1, 32))
        i16 = (np.clip(pcm, -1, 1) * 32767).astype(np.int16)[: motion.shape[0] * STEP]
        p = write_video(out / (Path(w).stem + ".student.mp4"), frames, i16)
        print(f"[preview] {w}: {motion.shape[0] * 0.08:.1f}s lag={lag:+d} frames ({lag * 40:+d} ms, "
              f"r={c:.2f}) -> {p}", flush=True)

    if a.data:
        data = Path(a.data)
        from qwen_avatar.dataset import list_sessions, split
        _train, held = split(list_sessions(data), a.val_pct)
        names = held[:a.sessions]
        for name in names:
            pcm_i16 = np.load(data / f"{name}.audio.npy")
            teach = np.load(data / f"{name}.motion.npy").astype(np.float32)
            n = min(teach.shape[0], int(a.max_s / 0.08))
            pcm = pcm_i16[: n * STEP].astype(np.float32) / 32768.0
            eng.reset()
            stud = eng.run_clip(pcm)[:n]
            teach = teach[:n]
            mm, ms = eng.model.motion_mean.cpu().numpy(), eng.model.motion_std.cpu().numpy()
            tn, sn = (teach - mm) / ms, (stud - mm) / ms
            nmse = float(((sn - tn) ** 2).sum() / max(((tn - tn.reshape(-1, 32).mean(0)) ** 2).sum(), 1e-9))
            lt, ct = sync_lag(pcm, teach.reshape(-1, 32))
            ls, cs = sync_lag(pcm, stud.reshape(-1, 32))
            ft, fs = render_all(eng, teach), render_all(eng, stud)
            p = write_video(out / f"{name}.teacher_vs_student.mp4", np.concatenate([ft, fs], axis=2),
                            pcm_i16[: n * STEP])
            print(f"[preview] {name}: nmse={nmse:.3f} lag teacher={lt:+d} (r={ct:.2f}) "
                  f"student={ls:+d} (r={cs:.2f}) frames -> {p}", flush=True)


if __name__ == "__main__":
    main()
