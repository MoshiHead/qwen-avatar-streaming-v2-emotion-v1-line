"""F0 - READ-ONLY baseline diagnosis: where does the weak lip-sync come from?

The audio -> motion adapter outputs the 32-D IMTalker motion latent that BOTH renderers consume. This tool feeds the
SAME audio through the EXISTING adapter (the exact runtime path, AudioMotionEngine.run_clip) and draws the result on

    full   the original IMTalker IMTRenderer (weights/renderer.ckpt, no blink composite)
    narrow the shipped DistilledRenderer (weights/renderer_narrow.pt)

and, where the emotion dataset (notebook 05a, <WORK>/data) provides real speech with REAL motion latents, draws
that ground truth on both renderers too. Per clip it measures

    lip-sync     mouth-region change of the frames vs the audio envelope (lipsync_metrics.lipsync_report)
    motion       adapter motion vs the real motion of the same audio (lipsync_metrics.motion_similarity)

and writes f0_report.json / f0_report.md plus side-by-side videos. Nothing is trained, nothing existing is modified:
only <out>/ is written.

    python -m qwen_avatar.diagnose_renderers --base weights/adapter/.../final.pt --mimi weights/mimi.safetensors \\
        --narrow weights/renderer_narrow.pt --full weights/renderer.ckpt --ref weights/ref.jpeg \\
        --data /workspace/qwen_emotion/data --out /workspace/qwen_emotion/diagnosis_f0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_NILOYS = Path(__file__).resolve().parent.parent
if str(_NILOYS) not in sys.path:
    sys.path.insert(0, str(_NILOYS))

from qwen_avatar import lipsync_metrics as LM            # noqa: E402

# Mouth region as fractions (x0, y0, x1, y1) of the 512x512 frame, measured on this avatar's frames (lips + chin
# movement; the eyes and brows are far outside). Override with --mouth_box for another avatar.
MOUTH_BOX = (0.34, 0.535, 0.645, 0.74)
STEP = 1920


def box_pixels(size: int, frac=MOUTH_BOX):
    x0, y0, x1, y1 = frac
    return int(round(y0 * size)), int(round(y1 * size)), int(round(x0 * size)), int(round(x1 * size))


def frames_box_luma(frames, frac=MOUTH_BOX) -> np.ndarray:
    """frames uint8 [F,H,W,3] (or float [0,1]) -> luminance of the mouth box [F,h,w] float32 0..255."""
    fr = np.asarray(frames)
    if fr.dtype != np.uint8:
        fr = np.clip(fr * 255.0, 0, 255)
    y0, y1, x0, x1 = box_pixels(fr.shape[1], frac)
    b = fr[:, y0:y1, x0:x1, :].astype(np.float32)
    return 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]


def mouth_signal(box_luma) -> np.ndarray:
    """[F,h,w] -> [F]: mean DARKENING of the mouth box, max(reference - luminance, 0).

    reference = each pixel's own 90th percentile over the clip (its brightest typical state, i.e. the closed mouth /
    lips), so no neutral frame is needed and the number is comparable across renderers. It is ONE-SIDED on purpose:
    an absolute deviation from a median is V-shaped (a mouth more closed AND more open than the median both score
    high), which the unit test caught. Darkening rises monotonically with the dark mouth cavity and is 0 for a
    motionless mouth. Limits: bright teeth reduce it, and it does not measure lip shape (visemes).
    """
    b = np.asarray(box_luma, np.float32)
    ref = np.percentile(b, 90, axis=0, keepdims=True)
    return np.maximum(ref - b, 0.0).mean(axis=(1, 2)).astype(np.float64)


def analyse_arrays(pcm_i16, gt_motion, ad_motion, boxes: dict, max_lag: int = 8) -> dict:
    """One clip. pcm_i16 [n*1920]; gt_motion / ad_motion [n,2,32] or None; boxes {name: [F,h,w] mouth-box luminance}
    with names gt_full / adapter_full / adapter_narrow / gt_narrow (any may be missing)."""
    n_frames = None
    for v in boxes.values():
        n_frames = len(v) if n_frames is None else min(n_frames, len(v))
    env = LM.audio_envelope(pcm_i16, n_frames)
    out = {"n_frames": int(n_frames), "lipsync": {}, "motion": None}
    for k, b in boxes.items():
        out["lipsync"][k] = LM.lipsync_report(mouth_signal(b[:n_frames]), env, max_lag=max_lag)
    if gt_motion is not None and ad_motion is not None:
        out["motion"] = LM.motion_similarity(ad_motion, gt_motion, max_lag=max_lag)
    return out


def per_group(clips: list[dict], key: str = "group") -> dict:
    """Summaries per group (emotion) next to the overall one."""
    groups = {}
    for c in clips:
        groups.setdefault(c.get(key, "all"), []).append(c)
    return {g: LM.summarize(cs) for g, cs in groups.items()}


def build_report(clips: list[dict], meta: dict) -> dict:
    s = LM.summarize(clips)
    return {"meta": meta, "summary": s, "by_group": per_group(clips), "verdict": LM.verdict(s),
            "clips": [{k: v for k, v in c.items() if k != "boxes"} for c in clips]}


def report_markdown(rep: dict) -> str:
    s, v = rep["summary"], rep["verdict"]
    L = ["# F0 baseline diagnosis (read-only)", "",
         f"clips analysed: {s['n_clips']}  |  articulation correlation = mouth-region change vs speech loudness, "
         f"high-passed (higher = the mouth follows the speech)", "",
         "| source | renderer | articulation corr | best lag (frames) | raw corr |", "|---|---|---|---|---|"]
    for key, src, rend in (("gt_full", "REAL motion", "full"), ("adapter_full", "existing adapter", "full"),
                           ("adapter_narrow", "existing adapter", "narrow"), ("gt_narrow", "REAL motion", "narrow")):
        d = s[key]
        if d["n"]:
            L.append(f"| {src} | {rend} | {d['hp_best_corr']:.2f} | {d['best_lag_frames']:+.1f} | {d['best_corr']:.2f} |")
    m = s["motion"]
    if m["n"]:
        L += ["", f"adapter vs real motion: weighted corr {m['corr']:.2f}, best lag {m['best_lag_frames']:+.1f} frames, "
                  f"amplitude {m['amp_ratio']:.0%}, nmse {m['nmse']:.2f}"]
    L += ["", "## Findings", ""] + [f"- {x}" for x in v["findings"]]
    L += ["", "## Recommendation", ""] + [f"- {x}" for x in v["recommendation"]]
    L += ["", "_Thresholds are heuristics: " + json.dumps(v["thresholds"]) + "_",
          "", "_These are proxies (mouth-region change vs speech loudness), not viseme accuracy: judge the videos too._"]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- GPU part (needs the pod: torch, Mimi, both renderers)

def _render_full(teacher, motion_np, device, chunk: int = 8) -> np.ndarray:
    """[F,32] -> uint8 [F,512,512,3] through the ORIGINAL full renderer (no blink composite, eyes as the latent draws)."""
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, motion_np.shape[0], chunk):
            m = torch.from_numpy(np.ascontiguousarray(motion_np[i:i + chunk], np.float32)).to(device)
            fr = teacher.render(m)                                     # [B,3,512,512] in [0,1]
            out.append(fr.clamp(0, 1).mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


def _render_narrow(D, motion_np) -> np.ndarray:
    """[F,32] -> uint8 [F,512,512,3] through the shipped narrow renderer, with its range guard and blink phase."""
    import torch
    from qwen_avatar.emotion_preview import render_motion
    fr = render_motion(D, torch.from_numpy(np.ascontiguousarray(motion_np, np.float32)))
    return fr.clamp(0, 1).mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def _pick_clips(data: Path, per_emotion: int, seed: int):
    """Held-out clips of the emotion dataset (real audio + real motion), balanced over the emotions."""
    from qwen_avatar.emotion_data import load_index
    idx = load_index(data)
    rng = np.random.default_rng(seed)
    by = {}
    for c in idx["clips"]:
        if c.get("val"):
            by.setdefault(int(c["emotion"]), []).append(c)
    picked = []
    for e in sorted(by):
        cs = by[e]
        order = rng.permutation(len(cs))
        picked += [cs[i] for i in order[:per_emotion]]
    return picked, idx


def _side_by_side(panels: list, labels: list, tile: int) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    from qwen_avatar.emotion_preview import _label
    cols = []
    for fr, lab in zip(panels, labels):
        t = torch.from_numpy(fr).permute(0, 3, 1, 2).float()
        t = F.interpolate(t, size=(tile, tile), mode="bilinear", align_corners=False, antialias=True)
        u = t.clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
        cols.append(np.stack([_label(u[i], lab) for i in range(u.shape[0])]))
    return np.concatenate(cols, 2)



def _parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="the EXISTING adapter pack (final.pt)")
    ap.add_argument("--mimi", required=True)
    ap.add_argument("--narrow", required=True, help="weights/renderer_narrow.pt")
    ap.add_argument("--full", required=True, help="weights/renderer.ckpt (original IMTalker renderer)")
    ap.add_argument("--ref", required=True, help="weights/ref.jpeg")
    ap.add_argument("--data", default="", help="emotion data of notebook 05a (real audio + real motion); '' = no ceiling")
    ap.add_argument("--wav", action="append", default=[], help="extra speech without ground truth (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_emotion", type=int, default=3)
    ap.add_argument("--max_seconds", type=float, default=8.0)
    ap.add_argument("--videos", type=int, default=6, help="side-by-side videos to write (first N clips)")
    ap.add_argument("--tile", type=int, default=384)
    ap.add_argument("--imtalker_dir", default=str(_NILOYS.parent / "imtalker"))
    ap.add_argument("--mouth_box", default="", help="x0,y0,x1,y1 as frame fractions (default: this avatar)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def _collect_jobs(a):
    """-> [(name, group, pcm_i16 [n*1920], gt_motion [n,2,32] | None)]"""
    from qwen_avatar.features import load_audio
    jobs = []
    nmax = int(a.max_seconds / 0.08)
    if a.data:
        from qwen_avatar.emotion import EMOTION_NAMES
        picked, _idx = _pick_clips(Path(a.data), a.per_emotion, a.seed)
        for c in picked:
            nm = c["name"]
            pcm = np.load(Path(a.data) / f"{nm}.audio.npy")
            gt = np.load(Path(a.data) / f"{nm}.motion.npy")         # retargeted into the avatar's motion space
            jobs.append((nm, EMOTION_NAMES[int(c["emotion"])], pcm[: nmax * STEP], gt[:nmax]))
        print(f"[F0] {len(jobs)} held-out dataset clips (real motion available)", flush=True)
    for w in a.wav:
        pcm = (np.clip(load_audio(w), -1, 1) * 32767).astype(np.int16)[: nmax * STEP]
        jobs.append((Path(w).stem, "speech_only", pcm[: (pcm.size // STEP) * STEP], None))
    if not jobs:
        raise SystemExit("[F0] nothing to analyse: give --data and/or --wav")
    return jobs



def _analyse_job(job, engine, teacher, D_narrow, dev, frac):
    name, group, pcm, gt = job
    engine.reset()
    ad = engine.run_clip(pcm.astype(np.float32) / 32768.0)             # [n,2,32]: THE runtime path of the existing adapter
    n = min(len(ad), pcm.size // STEP, len(gt) if gt is not None else 10 ** 9)
    ad, pcm = ad[:n], pcm[: n * STEP]
    frames = {"adapter_full": _render_full(teacher, ad.reshape(-1, 32), dev),
              "adapter_narrow": _render_narrow(D_narrow, ad.reshape(-1, 32))}
    if gt is not None:
        frames["gt_full"] = _render_full(teacher, gt[:n].reshape(-1, 32), dev)
        frames["gt_narrow"] = _render_narrow(D_narrow, gt[:n].reshape(-1, 32))
    boxes = {k: frames_box_luma(v, frac) for k, v in frames.items()}
    res = analyse_arrays(pcm, gt[:n] if gt is not None else None, ad if gt is not None else None, boxes)
    res.update(name=name, group=group)
    return res, frames, pcm


def main(argv=None) -> int:
    a = _parse_args(argv)
    import torch
    from qwen_avatar.engine import AudioMotionEngine
    from qwen_avatar.emotion_preview import load_renderer
    from qwen_avatar.preview import write_video
    from qwen_avatar.train_emotion_renderer import Teacher

    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    frac = tuple(float(x) for x in a.mouth_box.split(",")) if a.mouth_box else MOUTH_BOX
    t0 = time.time()
    print(f"[F0] adapter {Path(a.base).name} | full {Path(a.full).name} | narrow {Path(a.narrow).name} | device {dev}", flush=True)
    # the adapter exactly as the service runs it (own CUDA graph, gain, streaming Mimi features); the renderers are
    # loaded separately so one object is never asked to do both jobs
    engine = AudioMotionEngine(a.base, a.narrow, a.mimi, device=str(dev), warmup=False)
    teacher = Teacher(a.full, a.ref, None, dev, a.imtalker_dir, "none")      # full renderer, no blink composite
    D_narrow, _pack = load_renderer(a.narrow, dev)
    print(f"[F0] engine: context={engine.k} lookahead={engine.L} gain={engine.gain:.2f}", flush=True)
    jobs = _collect_jobs(a)
    labels = {"gt_full": "REAL motion | full", "adapter_full": "adapter | full",
              "adapter_narrow": "adapter | narrow", "gt_narrow": "REAL motion | narrow"}
    clips = []
    for j, job in enumerate(jobs):
        res, frames, pcm = _analyse_job(job, engine, teacher, D_narrow, dev, frac)
        clips.append(res)
        s = res["lipsync"]
        print(f"[F0] {j + 1}/{len(jobs)} {res['name']:32s} {res['group']:11s} " + " ".join(
            f"{k}={s[k]['hp_best_corr']:.2f}" for k in ("gt_full", "adapter_full", "adapter_narrow") if k in s), flush=True)
        if j < a.videos:
            order = [k for k in ("gt_full", "adapter_full", "adapter_narrow", "gt_narrow") if k in frames]
            vid = _side_by_side([frames[k] for k in order], [labels[k] for k in order], a.tile)
            write_video(out / f"f0_{j:02d}_{res['group']}_{res['name']}.mp4", vid, pcm)
        del frames
    meta = {"adapter": str(a.base), "full": str(a.full), "narrow": str(a.narrow), "mouth_box": list(frac),
            "gain": engine.gain, "context": engine.k, "lookahead": engine.L, "n_clips": len(clips),
            "device": str(dev), "seconds": round(time.time() - t0, 1)}
    rep = build_report(clips, meta)
    (out / "f0_report.json").write_text(json.dumps(rep, indent=1, default=float))
    (out / "f0_report.md").write_text(report_markdown(rep), encoding="utf-8")
    print("\n" + report_markdown(rep), flush=True)
    print(f"[F0] report -> {out / 'f0_report.json'} ({time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

