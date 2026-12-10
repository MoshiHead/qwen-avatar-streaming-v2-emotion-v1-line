"""Re-select the best emotion pack of a finished run with the CURRENT metrics (no retraining).

    python -m qwen_avatar.reselect_emotion --base weights/adapter/final.pt \
        --run runs/emotion_v1 --test_wav tools/test_question.wav --mimi weights/mimi.safetensors \
        --device cuda [--apply] [--force]

Why: the early V3 smoke run was evaluated with a bug -- the metrics included the first L
lookahead outputs that the runtime never displays (DelayLine / run_clip discard them), so every
checkpoint was marked unstable and the weak step-250 pack was exported. The current metrics also
judge stability in RAW motion units (what the renderer receives), because a large normalized
value can simply mean a dimension with a small motion_std. This tool re-runs the test-voice
evaluation (runtime-visible steps + raw-motion stability,
qwen_avatar.train_emotion.test_voice_eval) on every packs/stepNNNNNN.pt, prints one line per
pack, picks the best by --select_by (default stable_score: stability + lip-sync gated expression
quality) and, with --apply, writes it to run/emotion_adapter.pt + run/best.pt with the corrected
eval metadata.

Packs whose stored eval already carries the CURRENT metric version (eval_version == 2: raw-motion
stability + runtime-visible steps) are reused as-is unless --force is given; packs trained with an
older metric set are re-evaluated automatically.
Exit code: 0 = a stable pack was found (and applied with --apply), 2 = none passed the gate.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

_NILOYS = str(Path(__file__).resolve().parent.parent)
if _NILOYS not in sys.path:
    sys.path.insert(0, _NILOYS)

from qwen_avatar.emotion import load_base_pack, load_emotion_pack, load_emotion_student  # noqa: E402
from qwen_avatar.features import load_mimi_encoder                                       # noqa: E402
from qwen_avatar.train import atomic_torch_save, atomic_write_text                      # noqa: E402
from qwen_avatar.train_emotion import select_score, test_voice_eval                     # noqa: E402


def _step_of(p: Path) -> int:
    try:
        return int(p.stem.replace("step", ""))
    except ValueError:
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="base Qwen audio adapter (final.pt)")
    ap.add_argument("--run", required=True, help="training output folder (contains packs/ or last.pt)")
    ap.add_argument("--test_wav", required=True, help="the streaming-voice test wav")
    ap.add_argument("--mimi", required=True, help="weights/mimi.safetensors")
    ap.add_argument("--select_by", default="stable_score", choices=["stable_score", "probe_cos", "val_loss"])
    ap.add_argument("--default_cfg", type=float, default=0.0,
                    help="guidance for the evaluation (0 = each pack's stored default)")
    ap.add_argument("--motion_clamp", type=float, default=0.0,
                    help="clamp for the evaluation (0 = each pack's stored motion_clamp)")
    ap.add_argument("--force", action="store_true", help="re-evaluate even packs with corrected metrics")
    ap.add_argument("--no_save_metrics", action="store_true",
                    help="do not write the corrected metrics back into packs/stepNNNNNN.pt (by default "
                         "they are cached there, so the next run is instant instead of re-evaluating)")
    ap.add_argument("--apply_clamp", type=float, default=None,
                    help="write this motion_clamp into the exported pack (0 = off). Use the value "
                         "diagnose_emotion recommends when it reports the clamp is clipping a raw-safe "
                         "pack; the default keeps the pack's stored clamp")
    ap.add_argument("--apply", action="store_true",
                    help="write the winning pack to run/emotion_adapter.pt + run/best.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    run = Path(a.run)
    packs = sorted((run / "packs").glob("step*.pt"), key=_step_of) if (run / "packs").exists() else []
    if not packs:                                   # tiny / --no_save_every_eval runs
        packs = [p for p in (run / "best.pt", run / "last.pt") if p.exists()]
    if not packs:
        print(f"[reselect] no packs found in {run} (looked in packs/, best.pt, last.pt)", file=sys.stderr)
        return 1

    base_pack = load_base_pack(a.base)
    af = base_pack["audio_features"]
    k, L = int(af["context"]), int(af["lookahead"])
    gain = float(base_pack.get("suggested_gain", 1.0) or 1.0)
    pad = np.asarray(af["pad"], np.float32)
    dev = torch.device(a.device)
    mimi = load_mimi_encoder(a.mimi, dev)

    print(f"[reselect] {len(packs)} packs in {run} | base {Path(a.base).name} | test voice "
          f"{Path(a.test_wav).name} | metrics on runtime-visible steps [L:] with L={L} | "
          f"motion_gain={gain:.2f}")
    print(f"[reselect] {'step':>7} {'stable':>7} {'lipsync':>8} {'probe_cos':>9} "
          f"{'strength':>8} {'raw|max|':>8} {'score':>9}  src")

    best_path, best_score, best_ev = None, -float("inf"), None
    for p in packs:
        model, _c, _bp, ep = load_emotion_student(a.base, p, dev, verbose=False)
        ev0 = dict(ep.get("eval") or {})
        if a.force or int(ev0.get("eval_version", 0) or 0) < 2:
            ns = SimpleNamespace(context=k, lookahead=L, test_wav=a.test_wav,
                                default_cfg=(a.default_cfg if a.default_cfg > 0
                                             else float((ep.get("defaults") or {}).get("cfg_scale", 1.5))),
                                motion_clamp=(a.motion_clamp if a.motion_clamp > 0
                                              else float(ep.get("motion_clamp") or 0.0)))
            offs = torch.as_tensor((ep.get("offsets") or {}).get("peak")
                                   or torch.zeros(7, 32).tolist()).float()
            ev = test_voice_eval(model, ns, pad, dev, offs, mimi, gain=gain)
            for key in ("val_loss", "val_mse", "val_expr", "val_preserve", "free_nmse", "free_corr",
                        "probe_cos", "probe_strength", "probe_neutral_shift", "probe"):
                if key in ev0:
                    ev.setdefault(key, ev0[key])
            src = "re-evaluated"
            if not a.no_save_metrics:          # cache, so the next run does not re-evaluate this pack
                try:
                    ep_cached = dict(ep)
                    ep_cached["eval"] = ev
                    atomic_torch_save(ep_cached, p)
                except Exception as e:          # noqa: BLE001 - caching must never break the run
                    print(f"[reselect] WARNING: could not cache the metrics in {p.name}: {e}")
        else:
            ev = ev0
            src = "stored"
        score = select_score(ev, a.select_by)
        stable = bool(ev.get("ood_stable"))
        print(f"[reselect] {ep.get('step', _step_of(p)):>7} {str(stable):>7} "
              f"{float(ev.get('ood_lipsync', float('nan'))):>8.3f} "
              f"{float(ev.get('ood_probe_cos', float('nan'))):>9.3f} "
              f"{float(ev.get('ood_probe_strength', float('nan'))):>8.3f} "
              f"{float(ev.get('ood_raw_max', ev.get('ood_max_motion', float('nan')))):>8.2f} {score:>9.3f}  {src}")
        if score > best_score and score > -1e8:
            best_path, best_score, best_ev = p, score, ev
        del model

    if best_path is None:
        print("[reselect] NO pack passed the stability gate -- nothing applied. Retrain or check the "
              "per-emotion diagnose output on the last pack.")
        return 2
    print(f"[reselect] best: {best_path.name} (score {best_score:.3f})")

    if a.apply:
        ep = load_emotion_pack(best_path)
        ep["eval"] = {**dict(ep.get("eval") or {}), **best_ev,
                      "score": best_score, "select_by": a.select_by,
                      "reselected": time.strftime("%Y-%m-%d %H:%M:%S")}
        if a.apply_clamp is not None:
            old = float(ep.get("motion_clamp") or 0.0)
            ep["motion_clamp"] = max(0.0, float(a.apply_clamp))
            print(f"[reselect] motion_clamp {old:g} -> {ep['motion_clamp']:g} in the exported pack")
        atomic_torch_save(ep, run / "emotion_adapter.pt")
        atomic_torch_save(ep, run / "best.pt")
        info = {"emotion_adapter": str(run / "emotion_adapter.pt"), "from": best_path.name,
                "step": ep.get("step"), "eval": ep["eval"], "base": ep.get("base"),
                "defaults": ep.get("defaults"), "motion_clamp": ep.get("motion_clamp", 0.0),
                "select_by": a.select_by, "reselected": ep["eval"]["reselected"]}
        atomic_write_text(run / "emotion_info.json", json.dumps(info, indent=1, default=str))
        print(f"[reselect] applied -> {run / 'emotion_adapter.pt'} (best.pt, emotion_info.json updated)")
    else:
        print("[reselect] dry run (add --apply to write run/emotion_adapter.pt / best.pt)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
