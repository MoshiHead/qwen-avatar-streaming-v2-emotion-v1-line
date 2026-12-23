"""Stage A test videos: the ORIGINAL full IMTalker renderer next to the stage A FINE-TUNED one, same audio, same motion.

Run by notebook 05a right after stage A training (read-only: nothing it reads is modified, it only writes <out>/).

    test wav -> the EXISTING adapter (qwen_avatar.engine, the exact runtime path) -> talking motion [F,32]
    + for every emotion the data-driven expression offset of the emotion data (index.json "offsets"/"peak"),
      eased in like the live engine shows it (the same arithmetic as qwen_avatar.emotion.eased_offset)
    -> drawn by   original   = weights/renderer.ckpt
                  fine-tuned = renderer_avatar_ft.ckpt     (both with the same blink composite when a blink file is given)

One MP4 per emotion (left original | right fine-tuned, the audio muxed in), a contact sheet and test_videos.json.
The motion is identical in both panels, so every visible difference comes from the renderer weights alone.

    python -m qwen_avatar.teacher_videos --base final.pt --mimi mimi.safetensors --narrow renderer_narrow.pt \\
        --orig renderer.ckpt --ft renderer_avatar_ft.ckpt --ref ref.jpeg --blink blink_motion.pt \\
        --emotion_data <data> --wav tools/test_question.wav --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_NILOYS = Path(__file__).resolve().parent.parent
if str(_NILOYS) not in sys.path:
    sys.path.insert(0, str(_NILOYS))

NAMES = {0: "neutral", 1: "happy", 2: "sad", 3: "angry", 4: "surprise", 5: "disgust"}
STEP = 1920
EASE = 0.15                  # = qwen_avatar.emotion.OFFSET_EASE (per 80 ms step); duplicated so this module needs no emotion import


def emotion_motions(talk, offsets, scale: float = 1.0, ease: bool = True, alpha: float = EASE) -> dict:
    """talk [F,32] (the adapter's raw motion, 2 frames per audio step) + offsets [>=6,32] -> {name: [F,32]}.

    'neutral' is the talking motion itself. An emotion adds scale x its peak offset, eased in from zero exactly as the
    live engine does (cur <- (1-a) cur + a target once per 80 ms step, two frames per step)."""
    talk = np.asarray(talk, np.float32).reshape(-1, 32)
    n_frames = talk.shape[0]
    offs = torch.as_tensor(np.asarray(offsets), dtype=torch.float32)
    if offs.ndim != 2 or offs.shape[1] != 32 or offs.shape[0] < 6:
        raise ValueError(f"offsets must be [>=6,32], got {tuple(offs.shape)}")
    out = {NAMES[0]: talk.copy()}
    n_steps = (n_frames + 1) // 2
    for e in range(1, 6):
        target = float(scale) * offs[e]
        if ease:
            cur, rows = torch.zeros(32), []
            for _ in range(n_steps):
                cur = cur * (1.0 - alpha) + target * alpha
                rows.append(cur)
            add = torch.stack(rows).repeat_interleave(2, dim=0)[:n_frames].numpy()
        else:
            add = np.repeat(target.numpy()[None], n_frames, axis=0)
        out[NAMES[e]] = talk + add
    return out


@torch.no_grad()
def render_seq(teacher, motion, blink_len: int, device, chunk: int = 8) -> torch.Tensor:
    """motion [F,32] raw -> [F,3,512,512] float 0..1 on the CPU, with the blink phase of the live runtime."""
    mo = torch.from_numpy(np.ascontiguousarray(motion, np.float32))
    out = []
    for i in range(0, mo.shape[0], chunk):
        m = mo[i:i + chunk].to(device)
        ph = (torch.arange(m.shape[0], device=device) + i) % int(blink_len) if blink_len else None
        out.append(teacher.render(m, ph).float().clamp(0, 1).cpu())
    return torch.cat(out)


def to_tile(frames: torch.Tensor, tile: int) -> np.ndarray:
    x = F.interpolate(frames, size=(tile, tile), mode="bilinear", align_corners=False, antialias=True)
    return x.clamp(0, 1).mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()


def side_by_side(left, right, left_label: str, right_label: str, label_fn=None) -> np.ndarray:
    """two uint8 [F,T,T,3] -> [F,T,2T,3] with a label burnt into each panel (label_fn(img, text) -> img)."""
    n = min(len(left), len(right))
    left, right = left[:n], right[:n]
    if label_fn is not None:
        left = np.stack([label_fn(left[i].copy(), left_label) for i in range(n)])
        right = np.stack([label_fn(right[i].copy(), right_label) for i in range(n)])
    return np.concatenate([left, right], axis=2)


def frame_difference(a: torch.Tensor, b: torch.Tensor) -> float:
    """mean |a - b| in 0..255 units over all frames: how much the two renderers differ for the SAME motion."""
    n = min(len(a), len(b))
    return float((a[:n] - b[:n]).abs().mean()) * 255.0


def sanity(frames: torch.Tensor) -> dict:
    """Cheap health check of a rendered sequence: finite, not blank, not frozen."""
    f = frames.float()
    d = float((f[1:] - f[:-1]).abs().mean()) * 255.0 if len(f) > 1 else 0.0
    return {"finite": bool(torch.isfinite(f).all()), "mean": float(f.mean()), "std": float(f.std()), "frame_change": d,
            "blank": bool(f.std() < 1e-3), "frozen": bool(d < 1e-4)}


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="the EXISTING adapter pack (final.pt)")
    ap.add_argument("--mimi", required=True)
    ap.add_argument("--narrow", required=True, help="weights/renderer_narrow.pt (only needed to build the adapter engine)")
    ap.add_argument("--orig", required=True, help="the ORIGINAL full renderer (weights/renderer.ckpt)")
    ap.add_argument("--ft", required=True, help="the stage A fine-tune (renderer_avatar_ft.ckpt)")
    ap.add_argument("--ref", required=True, help="weights/ref.jpeg")
    ap.add_argument("--blink", default="", help="weights/blink_motion.pt ('' = no blink composite)")
    ap.add_argument("--blink_mode", default="delta")
    ap.add_argument("--emotion_data", required=True, help="qwen_avatar.emotion_data output (index.json has the offsets)")
    ap.add_argument("--wav", action="append", required=True, help="test speech (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--offset", type=float, default=1.0, help="expression offset strength (the pack default is 1.0)")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--tile", type=int, default=384)
    ap.add_argument("--imtalker_dir", default=str(_NILOYS.parent / "imtalker"))
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def _talking_motions(a, dev, offs) -> list:
    """[(stem, {emotion: [F,32]}, pcm16)] for every test wav: the EXISTING adapter, then freed."""
    from qwen_avatar.engine import AudioMotionEngine
    from qwen_avatar.features import load_audio
    engine = AudioMotionEngine(a.base, a.narrow, a.mimi, device=str(dev), warmup=False)
    jobs = []
    for wav in a.wav:
        if not Path(wav).exists():
            print(f"[test-videos] {wav}: not found, skipped", flush=True)
            continue
        pcm = load_audio(wav)[: int(a.seconds * 24000)]
        n = pcm.size // STEP
        if n < 10:
            print(f"[test-videos] {wav}: shorter than 0.8 s, skipped", flush=True)
            continue
        engine.reset()
        talk = engine.run_clip(pcm[: n * STEP]).reshape(-1, 32)
        pcm16 = (np.clip(pcm[: n * STEP], -1, 1) * 32767).astype(np.int16)
        jobs.append((Path(wav).stem, emotion_motions(talk, offs, a.offset), pcm16[: (talk.shape[0] // 2) * STEP]))
    del engine
    return jobs



def u8_to_float(x: np.ndarray) -> torch.Tensor:
    """uint8 [F,T,T,3] -> float [F,3,T,T] in 0..1 (for the health numbers and the contact sheet)."""
    return torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).float() / 255.0


def render_all(jobs, a, dev, Teacher) -> dict:
    """{(tag, stem, emotion): uint8 [F,T,T,3]}: one full renderer in memory at a time (each is several GB), and every
    sequence is stored at video size as uint8 right away (8x smaller than float frames at 512 px)."""
    frames = {}
    for tag, ckpt in (("original", a.orig), ("finetuned", a.ft)):
        teacher = Teacher(ckpt, a.ref, a.blink or None, dev, a.imtalker_dir, a.blink_mode if a.blink else "none")
        blink_len = int(getattr(teacher, "blink_len", 0) or 0)
        for stem, motions, _pcm in jobs:
            for nm, mo in motions.items():
                frames[(tag, stem, nm)] = to_tile(render_seq(teacher, mo, blink_len, dev), a.tile)
        print(f"[test-videos] rendered with the {tag} renderer", flush=True)
        del teacher
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return frames


def write_outputs(jobs, frames, a, out, write_video, label_fn) -> dict:
    """One MP4 per (clip, emotion), the contact sheet and the per-video health numbers."""
    report = {"orig": str(a.orig), "ft": str(a.ft), "offset": a.offset, "clips": {}, "videos": []}
    sheet = []
    for stem, motions, pcm16 in jobs:
        rep = report["clips"].setdefault(stem, {})
        for nm in motions:
            u_o, u_f = frames.pop(("original", stem, nm)), frames.pop(("finetuned", stem, nm))
            vid = side_by_side(u_o, u_f, f"ORIGINAL | {nm}", f"FINE-TUNED (stage A) | {nm}", label_fn)
            path = out / f"{stem}_{nm}_original_vs_finetuned.mp4"
            report["videos"].append(str(write_video(path, vid, pcm16[: (len(vid) // 2) * STEP])))
            fo, ff = u8_to_float(u_o), u8_to_float(u_f)
            rep[nm] = {"frames": int(len(fo)), "renderer_difference_0_255": frame_difference(fo, ff),
                       "original": sanity(fo), "finetuned": sanity(ff)}
            j = len(fo) // 2
            sheet.append(torch.cat([F.avg_pool2d(fo[j:j + 1], 2), F.avg_pool2d(ff[j:j + 1], 2)], 3)[0])
        print(f"[test-videos] {stem}: {len(motions)} videos written", flush=True)
    try:
        import torchvision
        torchvision.utils.save_image(torch.stack(sheet[:12]), str(out / "contact_sheet_original_vs_finetuned.png"), nrow=1)
    except Exception as e:                                                # noqa: BLE001
        print(f"[test-videos] contact sheet skipped: {e!r}", flush=True)
    report["problems"] = [f"{s}/{n}/{t}" for s, r in report["clips"].items() for n, v in r.items()
                          for t in ("original", "finetuned") if v[t]["blank"] or v[t]["frozen"] or not v[t]["finite"]]
    return report


def main(argv=None) -> int:
    a = _parse_args(argv)
    from qwen_avatar.emotion_data import load_index
    from qwen_avatar.emotion_preview import _label
    from qwen_avatar.preview import write_video
    from qwen_avatar.train_emotion_renderer import Teacher

    dev = torch.device(a.device if (torch.cuda.is_available() or a.device == "cpu") else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for label, p in (("original renderer", a.orig), ("fine-tuned renderer", a.ft), ("avatar image", a.ref),
                     ("adapter", a.base), ("emotion data", Path(a.emotion_data) / "index.json")):
        if not Path(p).exists():
            raise SystemExit(f"[test-videos] {label} not found: {p}")
    offs = (load_index(a.emotion_data).get("offsets") or {}).get("peak")
    if offs is None:
        raise SystemExit("[test-videos] the emotion data has no expression offsets (run 05a Section 7 first)")
    print(f"[test-videos] original {Path(a.orig).name} vs fine-tuned {Path(a.ft).name} | offset x{a.offset:g} | device {dev}",
          flush=True)
    jobs = _talking_motions(a, dev, offs)
    if not jobs:
        raise SystemExit("[test-videos] no usable test audio")
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    frames = render_all(jobs, a, dev, Teacher)
    report = write_outputs(jobs, frames, a, out, write_video, _label)
    report["seconds"] = round(time.time() - t0, 1)
    (out / "test_videos.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    if report["problems"]:
        print(f"[test-videos] WARNING: blank / frozen / non-finite renders: {report['problems']}", flush=True)
    print(f"[test-videos] done in {report['seconds']:.0f} s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

