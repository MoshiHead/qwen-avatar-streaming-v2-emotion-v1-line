"""Diagnose the emotion pipeline stage by stage (QWEN_EMOTION_V2/V3), no training.

    python -m qwen_avatar.diagnose_emotion --base weights/adapter/final.pt \
        --emotion runs/emotion_v1/emotion_adapter.pt --renderer weights/renderer_narrow.pt \
        --mimi weights/mimi.safetensors --wav tools/test_question.wav --device cuda

For the base adapter and for every emotion label at several guidance values, on the REAL test
voice, it free-runs the exact runtime step and reports, per run:

    motion   max |normalized motion| and the first step beyond 6 (the runaway detector)
    render   what the renderer receives (raw motion range) and produces (frame mean/std,
             near-flat / black / white frames -- the "disappearing video" symptom)

Exit code: 0 = every run stable, 2 = an emotion run is unstable (do not stream that pack),
1 = usage/loading error.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_NILOYS = str(Path(__file__).resolve().parent.parent)
if _NILOYS not in sys.path:
    sys.path.insert(0, _NILOYS)

from student.model import CausalMotionStudent, StudentConfig                        # noqa: E402
from qwen_avatar.emotion import (EMOTION_NAMES, NULL_IDX, load_base_pack,           # noqa: E402
                                 load_emotion_student)
from qwen_avatar.emotion_preview import audio_features, load_renderer, render_motion  # noqa: E402
from qwen_avatar.features import load_audio, load_mimi_encoder, stack_context       # noqa: E402

STABLE_MAX = 6.0          # |normalized motion| beyond this = leaving the training range
FLAT_STD = 0.005          # rendered-frame std below this = a flat (single-colour) frame


@torch.no_grad()
def free_run_emotion(model, x, eid: int, cfg: float):
    st = model.init_state(1, x.device, torch.float32)
    ids = torch.tensor([eid], device=x.device)
    outs = [model.step_ids(x[t:t + 1], st, ids, cfg=cfg) for t in range(x.shape[0])]
    return torch.stack(outs, 1)[0]                                # [n,2,32] normalized


@torch.no_grad()
def free_run_base(model, x):
    st = model.init_state(1, x.device, torch.float32)
    outs = [model.step(x[t:t + 1], st) for t in range(x.shape[0])]
    return torch.stack(outs, 1)[0]


def motion_stats(mn: torch.Tensor):
    mx = float(mn.abs().max())
    over = (mn.abs().amax(dim=(1, 2)) > STABLE_MAX).nonzero()
    first = int(over[0]) if len(over) else -1
    tail = float(mn[int(0.8 * len(mn)):].abs().mean())
    return {"max": mx, "first_over": first, "tail_mean": tail,
            "finite": bool(torch.isfinite(mn).all())}


def frame_stats(frames: torch.Tensor):
    """frames [F,3,H,W] in [0,1] -> flat / black / white counts."""
    f = frames.reshape(frames.shape[0], -1)
    std = f.std(1)
    mean = f.mean(1)
    return {"mean": float(mean.mean()), "std": float(std.mean()),
            "flat": int((std < FLAT_STD).sum()), "black": int((mean < 0.02).sum()),
            "white": int((mean > 0.98).sum()), "n": int(frames.shape[0])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--emotion", default="", help="trained emotion pack (optional)")
    ap.add_argument("--renderer", required=True)
    ap.add_argument("--mimi", required=True)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--cfg", default="", help="comma list (default: 1.0, pack default, 2.0)")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)

    base_pack = load_base_pack(a.base)
    af = base_pack["audio_features"]
    k, L = int(af["context"]), int(af["lookahead"])
    D, _ = load_renderer(a.renderer, dev)
    mimi = load_mimi_encoder(a.mimi, dev)
    pcm = load_audio(a.wav)[: int(a.seconds * 24000)]
    x = stack_context(audio_features(mimi, pcm, L, dev).float(), k,
                      torch.as_tensor(af["pad"], device=dev))
    print(f"[diagnose] {a.wav}: {x.shape[0]} steps ({x.shape[0] * 0.08:.1f} s), device {dev}")

    rows = []

    def run(tag, pred_n, raw_n, denorm, clamp: float = 0.0, L: int = 0):
        """pred_n: the SHOWN (service-like, clamp active) motion; raw_n: the same run WITHOUT the
        clamp (identical when the clamp never engages). The first L outputs are the lookahead
        warm-up the runtime never displays (DelayLine / run_clip discard them), so every stat and
        every rendered frame uses the runtime-visible steps [L:]; the warm-up maximum is printed
        separately and never gates."""
        vis = pred_n[L:] if L > 0 else pred_n
        rvis = raw_n[L:] if L > 0 else raw_n
        ms, rms = motion_stats(vis), motion_stats(rvis)
        warm = float(pred_n[:L].abs().max()) if L > 0 else 0.0
        raw = denorm(vis).reshape(-1, 32)
        fr = render_motion(D, raw)
        fs = frame_stats(fr)
        lim = max(STABLE_MAX + 2.0, clamp + 1.0)
        stable = ms["finite"] and ms["max"] < lim and rms["finite"] and rms["max"] < lim
        pinned = clamp > 0 and ms["max"] >= clamp * 0.99
        rows.append((tag, ms, rms, fs, stable, pinned))
        suffix = ""
        if pinned and rms["max"] >= lim:
            suffix = "  CLAMP-REACHED, unclamped motion diverges"
        elif pinned:
            suffix = "  CLAMP-REACHED (expression clipped at the limit)"
        print(f"[diagnose] {tag:22s} max|m|={ms['max']:8.2f} first>6 step={ms['first_over']:5d} "
              f"tail|m|={ms['tail_mean']:7.2f} unclamped={rms['max']:8.2f} warm-up={warm:6.2f} "
              f"| renderer in [{float(raw.min()):9.1f},{float(raw.max()):9.1f}] "
              f"| frames mean={fs['mean']:.3f} std={fs['std']:.4f} flat={fs['flat']}/{fs['n']} "
              f"black={fs['black']} white={fs['white']}"
              + suffix)
        return stable and not pinned

    # 1 the ORIGINAL adapter: the reference (must be stable and well rendered)
    bm = CausalMotionStudent(StudentConfig(**base_pack["cfg"]))
    bm.load_state_dict(base_pack["model"])
    bm = bm.to(dev).eval()
    b_pred = free_run_base(bm, x)
    base_ok = run("BASE original adapter", b_pred, b_pred, bm.denorm_motion, 0.0, L)

    # 2 the emotion pack per label x guidance
    emo_ok, ran = True, False
    if a.emotion:
        ran = True
        model, _c, _bp, ep = load_emotion_student(a.base, a.emotion, dev)
        dflt = float((ep.get("defaults") or {}).get("cfg_scale", 1.5))
        cfgs = sorted({float(v) for v in a.cfg.split(",") if v.strip()} or {1.0, dflt, 2.0})
        clamp = float(ep.get("motion_clamp") or 0.0)
        print(f"[diagnose] emotion pack step {ep.get('step')}, motion_clamp={clamp:g}, cfgs {cfgs} "
              f"(first {L} warm-up outputs per run are discarded, as the runtime does)")
        for cfg in cfgs:
            for e in [NULL_IDX] + list(range(1, 6)):
                tag = f"{EMOTION_NAMES.get(e, 'none')} cfg {cfg:g}"
                pred = free_run_emotion(model, x, e, cfg)
                raw = pred
                vis_max = float(pred[L:].abs().max()) if L > 0 else float(pred.abs().max())
                if clamp > 0 and vis_max >= clamp * 0.99:      # clamp engaged: measure the true raw run
                    model.set_runtime(clamp=0.0)
                    raw = free_run_emotion(model, x, e, cfg)
                    model.set_runtime(clamp=clamp)
                emo_ok &= run(tag, pred, raw, model.denorm_motion, clamp, L)

    print("\n[diagnose] summary")
    if not base_ok:
        print("  DIAGNOSIS: the ORIGINAL adapter is already unstable on this audio -- the problem "
              "is the base adapter / renderer / audio, NOT the emotion pack.")
    if ran:
        unstable = [t for t, ms, rms, fs, ok, pin in rows[1:] if not ok and not pin]
        pinned = [(t, rms["max"]) for t, ms, rms, fs, ok, pin in rows[1:] if pin]
        flat = [t for t, ms, rms, fs, ok, pin in rows[1:] if fs["flat"] > fs["n"] // 2]
        if unstable:
            print(f"  DIAGNOSIS: the emotion adapter's free-running motion runs away for "
                  f"{unstable} (guidance feedback compounds). Do NOT stream this pack; retrain.")
        elif pinned:
            worst_raw = max(r for _t, r in pinned)
            print(f"  DIAGNOSIS: {[t for t, _r in pinned]} reach the motion clamp on runtime-visible "
                  f"frames (worst unclamped max|m|={worst_raw:.2f}). Expressions are clipped at the "
                  f"limit -- frames still render (no disappearance), but the pack is exaggerated: "
                  f"lower the guidance or retrain. Do NOT stream as-is.")
        elif flat:
            print(f"  DIAGNOSIS: motion is in range but {flat} render flat frames -- the renderer "
                  f"cannot draw this motion (re-distil it with notebook 06).")
        else:
            print("  DIAGNOSIS: every run is stable and rendered -- the pack is safe to stream.")
    return 0 if (base_ok and emo_ok) else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:                                      # noqa: BLE001
        print(f"[diagnose] error: {e!r}", file=sys.stderr)
        sys.exit(1)
