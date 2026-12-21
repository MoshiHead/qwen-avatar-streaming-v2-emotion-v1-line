"""CPU test of the F0 pipeline (qwen_avatar.diagnose_renderers), everything except the GPU renderers.

    python tools/dev/test_diagnose_renderers.py

A synthetic 'face' (a flat frame with a dark ellipse in the mouth box whose height follows a chosen signal) stands
in for a renderer, so the full chain  frames -> mouth box -> mouth signal -> lip-sync report -> verdict -> report
files  runs with a KNOWN answer: a mouth driven by the speech must score high, a frozen one must score ~0, and a
mouth that is late must be reported late by the right number of frames.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "niloys"))
import qwen_avatar.diagnose_renderers as DR                                  # noqa: E402
import qwen_avatar.lipsync_metrics as LM                                     # noqa: E402

n_ok = 0


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


rng = np.random.default_rng(1)
S = 128
N = 300                                                  # frames (12 s)
SR = 24000

# speech-like audio: bursts of a 200 Hz tone with different loudness, silence in between
pcm = np.zeros(N * 960, np.float32)
bursts = [(10, 25, 0.5), (50, 18, 0.25), (80, 35, 0.6), (130, 14, 0.4), (160, 30, 0.55), (210, 45, 0.45),
          (270, 20, 0.5)]
for s, l, amp in bursts:
    t = np.arange(l * 960) / SR
    pcm[s * 960:(s + l) * 960] = amp * np.sin(2 * np.pi * 200 * t) * (0.7 + 0.3 * np.sin(2 * np.pi * 4 * t) ** 2)
pcm16 = (pcm * 32767).astype(np.int16)
env = LM.audio_envelope(pcm16, N)


def face(opening):
    """frames uint8 [F,S,S,3]: skin colour, with a dark mouth ellipse in the MOUTH_BOX whose half-height = opening."""
    F = len(opening)
    fr = np.full((F, S, S, 3), (205, 155, 125), np.uint8)
    y0, y1, x0, x1 = DR.box_pixels(S)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    yy, xx = np.mgrid[0:S, 0:S]
    for i, o in enumerate(opening):
        ry = max(0.5, float(o) * (y1 - y0) / 2.2)
        rx = 0.35 * (x1 - x0)
        m = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1.0
        fr[i][m] = (40, 20, 25)
    return fr


# ---- 1. geometry of the mouth box
y0, y1, x0, x1 = DR.box_pixels(512)
check("mouth box is inside the frame, below the eyes (y > 0.5) and centred horizontally",
      0 <= y0 < y1 <= 512 and 0 <= x0 < x1 <= 512 and y0 > 0.5 * 512 and abs((x0 + x1) / 2 - 256) < 40, f"{(y0, y1, x0, x1)}")
b = DR.frames_box_luma(face(env / env.max()), DR.MOUTH_BOX)
check("frames_box_luma returns [F,h,w] luminance in 0..255 and accepts float frames too",
      b.shape[0] == N and b.ndim == 3 and 0 <= b.min() and b.max() <= 255
      and DR.frames_box_luma(face(env / env.max()).astype(np.float32) / 255.0).shape == b.shape)

# ---- 2. mouth_signal
open_sig = DR.mouth_signal(DR.frames_box_luma(face(env / env.max())))
frozen = DR.mouth_signal(DR.frames_box_luma(face(np.full(N, 0.4))))
check("mouth_signal: a frozen mouth is ~0", float(frozen.max()) < 1e-6, f"{frozen.max():.2e}")
check("mouth_signal: an opening mouth produces a signal that follows the opening",
      LM.pearson(open_sig, env) > 0.85, f"{LM.pearson(open_sig, env):.3f}")
ramp = np.array([0.0, 0.05, 0.2, 0.4, 0.6, 0.8, 1.0] * 4)
ms = DR.mouth_signal(DR.frames_box_luma(face(ramp)))[:7]
check("mouth_signal is MONOTONE in the mouth opening (regression: an absolute deviation from the median was V-shaped "
      "and correlated -0.77 with the opening)", bool(np.all(np.diff(ms) >= -1e-9)) and ms[-1] > ms[0] + 10,
      str(np.round(ms, 1)))

# ---- 3. the whole chain on synthetic 'renderers'
late = np.roll(env / env.max(), 3)                       # mouth 3 frames LATE
boxes = {"gt_full": DR.frames_box_luma(face(env / env.max())),
         "adapter_full": DR.frames_box_luma(face(late)),
         "adapter_narrow": DR.frames_box_luma(face(np.full(N, 0.4)))}
res = DR.analyse_arrays(pcm16, None, None, boxes)
ls = res["lipsync"]
check("analyse_arrays: a mouth driven by the speech scores high at lag ~0",
      ls["gt_full"]["hp_best_corr"] > 0.85 and abs(ls["gt_full"]["best_lag_frames"]) <= 1,
      f"{ls['gt_full']['hp_best_corr']:.2f}")
check("analyse_arrays: a mouth that is 3 frames late is reported late by 3 frames",
      ls["adapter_full"]["best_lag_frames"] == 3, f"{ls['adapter_full']['best_lag_frames']}")
check("analyse_arrays: a frozen mouth has no articulation correlation",
      not np.isfinite(ls["adapter_narrow"]["hp_best_corr"]) or abs(ls["adapter_narrow"]["hp_best_corr"]) < 0.3)
check("analyse_arrays: without ground-truth motion there is no motion comparison", res["motion"] is None)
mot = rng.normal(size=(N // 2, 2, 32)).cumsum(0) * 0.05
res2 = DR.analyse_arrays(pcm16, mot, np.roll(mot, 2, axis=0), {"adapter_full": boxes["adapter_full"]})
check("analyse_arrays: motion compared when both are given (adapter 2 steps = 4 frames late)",
      res2["motion"]["best_lag_frames"] == 4, f"{res2['motion']['best_lag_frames']}")
check("analyse_arrays tolerates clips of different frame counts (uses the shortest)",
      DR.analyse_arrays(pcm16, None, None, {"adapter_full": boxes["gt_full"][:200], "gt_full": boxes["gt_full"]})["n_frames"] == 200)


# ---- 4. report + files
def clip_result(gt_open, ad_open, group):
    bx = {"gt_full": DR.frames_box_luma(face(gt_open)), "adapter_full": DR.frames_box_luma(face(ad_open)),
          "adapter_narrow": DR.frames_box_luma(face(ad_open)), "gt_narrow": DR.frames_box_luma(face(gt_open))}
    r = DR.analyse_arrays(pcm16, mot, mot.copy(), bx)
    r.update(name=f"c_{group}", group=group)
    return r


good = [clip_result(env / env.max(), env / env.max(), g) for g in ("happy", "sad")]
rep = DR.build_report(good, {"adapter": "x"})
check("build_report: per-group summaries next to the overall one; clips carry no raw arrays",
      set(rep["by_group"]) == {"happy", "sad"} and all("boxes" not in c for c in rep["clips"]))
check("build_report: an adapter whose mouth matches the real one is 'NOT the weak link'",
      any("NOT the weak link" in x for x in rep["verdict"]["findings"]), rep["verdict"]["findings"][1][:90])
bad = [clip_result(env / env.max(), np.full(N, 0.4), g) for g in ("happy", "sad")]
rb = DR.build_report(bad, {})
check("build_report: an adapter with a frozen mouth against a moving real mouth -> headroom / retrain",
      any("headroom" in x for x in rb["verdict"]["findings"]) and any("design B" in x for x in rb["verdict"]["recommendation"]))
md = DR.report_markdown(rep)
check("report_markdown: has the table, the findings, the recommendation and the proxy disclaimer",
      "| REAL motion | full |" in md and "## Findings" in md and "## Recommendation" in md and "proxies" in md)
json.dumps(rep, default=float)
check("the report is JSON-serialisable", True)
print(f"\nALL {n_ok} F0 PIPELINE CHECKS PASSED")

