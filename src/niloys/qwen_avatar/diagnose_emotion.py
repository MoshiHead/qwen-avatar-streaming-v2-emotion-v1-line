"""Diagnose the emotion pipeline stage by stage (QWEN_EMOTION_V2/V3), no training.

    python -m qwen_avatar.diagnose_emotion --base weights/adapter/final.pt \
        --emotion runs/emotion_v1/emotion_adapter.pt --renderer weights/renderer_narrow.pt \
        --mimi weights/mimi.safetensors --wav tools/test_question.wav --device cuda

For the base adapter and for every emotion label at several guidance values, on the REAL test
voice, it free-runs the exact runtime step and reports, per run:

    motion   max |normalized motion|, the first step beyond 6, and the RAW motion maximum
             (what the renderer actually receives -- stability is judged in raw units)
    render   the raw motion range and the produced frame mean/std,
             near-flat / black / white frames -- the "disappearing video" symptom

Exit code: 0 = every run stable, 2 = an emotion run is unstable (do not stream that pack),
1 = usage/loading error.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as Fn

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
    ap.add_argument("--clamp", type=float, default=None,
                    help="override the pack's normalized motion clamp (0 = off)")
    ap.add_argument("--no-clamp", action="store_true", help="shorthand for --clamp 0")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)

    base_pack = load_base_pack(a.base)
    af = base_pack["audio_features"]
    k, L = int(af["context"]), int(af["lookahead"])
    gain = float(base_pack.get("suggested_gain", 1.0) or 1.0)
    D, _ = load_renderer(a.renderer, dev)
    mimi = load_mimi_encoder(a.mimi, dev)
    pcm = load_audio(a.wav)[: int(a.seconds * 24000)]
    x = stack_context(audio_features(mimi, pcm, L, dev).float(), k,
                      torch.as_tensor(af["pad"], device=dev))
    print(f"[diagnose] {a.wav}: {x.shape[0]} steps ({x.shape[0] * 0.08:.1f} s), device {dev}, "
          f"motion_gain={gain:.2f}")

    rows = []
    faces = {}          # tag -> downsampled luminance [F,1,32,32]: the renderer-response comparison

    def run(tag, pred_n, raw_n, denorm, clamp: float = 0.0, L: int = 0, raw_limit=None):
        """pred_n: the SHOWN (service-like, clamp active) motion; raw_n: the same run WITHOUT the
        clamp (identical when the clamp never engages). The first L outputs are the lookahead
        warm-up the runtime never displays (DelayLine / run_clip discard them), so every stat and
        every rendered frame uses the runtime-visible steps [L:].

        Stability is judged in RAW motion units (what the renderer receives), not normalized
        units: a large normalized value can simply mean a dimension with a small motion_std.
        raw_limit = the original adapter's raw maximum on this audio + 2x the largest data
        expression offset. The normalized clamp is reported as a diagnostic only."""
        vis = pred_n[L:] if L > 0 else pred_n
        rvis = raw_n[L:] if L > 0 else raw_n
        ms, rms = motion_stats(vis), motion_stats(rvis)
        warm = float(pred_n[:L].abs().max()) if L > 0 else 0.0
        raw_shown = denorm(vis).reshape(-1, 32)
        raw_unc = denorm(rvis).reshape(-1, 32)
        raw_max = float(raw_shown.abs().max())
        raw_unc_max = float(raw_unc.abs().max())
        fr = render_motion(D, raw_shown)
        fs = frame_stats(fr)
        # compact luminance signature (300 x 32 x 32) for the renderer-response comparison below
        faces[tag] = Fn.adaptive_avg_pool2d(fr.mean(dim=1, keepdim=True), 32).clone()
        finite = ms["finite"] and rms["finite"] and math.isfinite(raw_max) and math.isfinite(raw_unc_max)
        in_limit = raw_limit is None or (raw_max <= raw_limit and raw_unc_max <= raw_limit)
        not_flat = fs["flat"] <= fs["n"] // 2
        stable = bool(finite and in_limit and not_flat)
        pinned = clamp > 0 and ms["max"] >= clamp * 0.99
        rows.append((tag, ms, rms, fs, stable, pinned, raw_max, raw_unc_max))
        suffix = ""
        if pinned and raw_unc_max > (raw_limit if raw_limit is not None else float("inf")):
            suffix = "  CLAMP-REACHED, unclamped RAW motion exceeds the renderer-safe limit"
        elif pinned:
            suffix = ("  CLAMP-REACHED (normalized) -- the clamp CLIPS the expression; raw motion is "
                      "inside the renderer-safe limit")
        print(f"[diagnose] {tag:22s} max|m|={ms['max']:8.2f} first>6 step={ms['first_over']:5d} "
              f"tail|m|={ms['tail_mean']:7.2f} unclamped|m|={rms['max']:8.2f} warm-up={warm:6.2f} "
              f"raw|max|={raw_max:7.2f} raw-unclamped={raw_unc_max:7.2f} "
              f"| renderer in [{float(raw_shown.min()):9.1f},{float(raw_shown.max()):9.1f}] "
              f"| frames mean={fs['mean']:.3f} std={fs['std']:.4f} flat={fs['flat']}/{fs['n']} "
              f"black={fs['black']} white={fs['white']}"
              + suffix)
        return stable

    # 1 the ORIGINAL adapter: the reference (must be stable and well rendered)
    bm = CausalMotionStudent(StudentConfig(**base_pack["cfg"]))
    bm.load_state_dict(base_pack["model"])
    bm = bm.to(dev).eval()
    b_pred = free_run_base(bm, x)
    base_denorm = lambda m: bm.denorm_motion(m * gain)
    base_ok = run("BASE original adapter", b_pred, b_pred, base_denorm, 0.0, L)
    b_vis = b_pred[L:] if L > 0 else b_pred
    base_raw_max = float(base_denorm(b_vis).reshape(-1, 32).abs().max())

    # 2 the emotion pack per label x guidance
    emo_ok, ran, raw_limit = True, False, None
    if a.emotion:
        ran = True
        clamp_override = 0.0 if a.no_clamp else a.clamp
        model, _c, _bp, ep = load_emotion_student(a.base, a.emotion, dev, motion_clamp=clamp_override)
        emo_denorm = lambda m: model.denorm_motion(m * gain)
        dflt = float((ep.get("defaults") or {}).get("cfg_scale", 1.5))
        cfgs = sorted({float(v) for v in a.cfg.split(",") if v.strip()} or {1.0, dflt, 2.0})
        stored_clamp = float(ep.get("motion_clamp") or 0.0)
        clamp = stored_clamp if clamp_override is None else max(0.0, float(clamp_override))
        offs = torch.as_tensor((ep.get("offsets") or {}).get("peak") or torch.zeros(7, 32).tolist()).float()
        off_max = max([float(offs[e].norm()) for e in range(1, 6) if float(offs[e].norm()) > 1e-6] or [0.0])
        raw_margin = 2.0 * off_max if off_max > 1e-6 else 6.0
        raw_limit = base_raw_max + raw_margin
        clamp_txt = f"{clamp:g}" + (f" (override of the pack's {stored_clamp:g})"
                                   if clamp != stored_clamp else "")
        print(f"[diagnose] emotion pack step {ep.get('step')}, motion_clamp={clamp_txt}, cfgs {cfgs} "
              f"(first {L} warm-up outputs per run are discarded, as the runtime does; "
              f"raw-safe limit {raw_limit:.1f} = base {base_raw_max:.1f} + {raw_margin:.1f})")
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
                emo_ok &= run(tag, pred, raw, emo_denorm, clamp, L, raw_limit)

        # Renderer response: how much the FACE actually changes between the original adapter and each
        # label at the same guidance. Motion in range + a nearly identical face here means the RENDERER
        # does not draw the expression (notebooks 05a / 05c), NOT that the emotion adapter is wrong.
        print("\n[diagnose] renderer response vs the original adapter (same cfg): mean |dpixel| in 0-255 "
              "units and the share of pixels that change by more than 2/255")
        weak = []
        for cfg in cfgs:
            ref = faces.get(f"none cfg {cfg:g}")
            if ref is None:
                continue
            for e in range(1, 6):
                tag = f"{EMOTION_NAMES[e]} cfg {cfg:g}"
                cur = faces.get(tag)
                if cur is None:
                    continue
                d = (cur - ref).abs()
                md = float(d.mean()) * 255.0
                frac = float((d > 2.0 / 255).float().mean()) * 100.0
                flag = "   <- the face barely changes: RENDERER-limited" if frac < 0.5 else ""
                print(f"[diagnose] {tag:20s} mean|dpix|={md:6.2f}/255  changed={frac:5.2f}% of pixels{flag}")
                if frac < 0.5:
                    weak.append(tag)
        if weak:
            print(f"  RENDERER: the motion is in range but the rendered face barely moves for {weak}. The "
                  f"emotion adapter is therefore NOT the bottleneck -- the renderer is. Re-distil it on "
                  f"emotional motion (notebooks 05a / 05c); meanwhile --offset 1 (or AVATAR_EMOTION_OFFSET=1) makes "
                  f"the same expression visible with the current renderer.")

    print("\n[diagnose] summary")
    if not base_ok:
        print("  DIAGNOSIS: the ORIGINAL adapter is already unstable on this audio -- the problem "
              "is the base adapter / renderer / audio, NOT the emotion pack.")
    if ran:
        unstable = [t for t, ms, rms, fs, ok, pin, r0, r1 in rows[1:] if not ok]
        pinned = [(t, ms, rms, r1) for t, ms, rms, fs, ok, pin, r0, r1 in rows[1:] if pin]
        flat = [t for t, ms, rms, fs, ok, pin, r0, r1 in rows[1:] if fs["flat"] > fs["n"] // 2]
        if unstable:
            print(f"  DIAGNOSIS: the emotion adapter's RAW motion leaves the renderer-safe range or "
                  f"renders flat frames for {unstable}. Do NOT stream this pack; retrain.")
        elif pinned:
            worst_raw = max(r for _t, _m, _r, r in pinned)
            if raw_limit is not None and worst_raw <= raw_limit:
                # the UNCLAMPED normalized peak (rms), not the shown/clamped one (ms) -- otherwise the
                # "cut" is always 0 % and the recommendation is just the current clamp
                peak_norm = max(float(r["max"]) for _t, _m, r, _x in pinned)
                clamp_now = float(clamp)
                cut = (1.0 - clamp_now / peak_norm) * 100.0 if peak_norm > 0 else 0.0
                rec = max(clamp_now + 1.0, math.ceil(peak_norm * 1.1))
                per_emo = ", ".join(f"{t.split(' cfg')[0]} {float(r['max']):.1f}"
                                    for t, _m, r, _x in pinned)
                print(f"  DIAGNOSIS: {[t for t, _m, _r, _x in pinned]} reach the NORMALIZED motion clamp "
                      f"({clamp_now:g}) while their raw motion (worst {worst_raw:.2f}) is INSIDE the "
                      f"renderer-safe limit ({raw_limit:.1f}).")
                print(f"  The clamp is therefore CLIPPING the expression for no safety benefit. Unclamped "
                      f"normalized peaks: {per_emo}. Worst {peak_norm:.2f} vs a clamp of {clamp_now:g}, so up "
                      f"to {cut:.0f}% of the peak is cut -- the most expressive emotions look weaker than "
                      f"the data.")
                print(f"  FIX (no retraining needed): raise the clamp to {rec:g} or disable it (--clamp 0) "
                      f"when previewing / streaming this pack. Frames stay safe because the RAW motion is "
                      f"what the renderer sees, and it is in range.")
            else:
                print(f"  DIAGNOSIS: {[t for t, _m, _r, _x in pinned]} reach the motion clamp and their "
                      f"unclamped raw motion ({worst_raw:.2f}) exceeds the renderer-safe limit. "
                      f"Do NOT stream as-is; retrain or lower the guidance.")
        elif flat:
            print(f"  DIAGNOSIS: motion is in range but {flat} render flat frames -- the renderer "
                  f"cannot draw this motion (re-distil it with notebooks 05a / 05c).")
        else:
            print("  DIAGNOSIS: every run is stable and rendered -- the pack is safe to stream.")
    return 0 if (base_ok and emo_ok) else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:                                      # noqa: BLE001
        print(f"[diagnose] error: {e!r}", file=sys.stderr)
        sys.exit(1)
