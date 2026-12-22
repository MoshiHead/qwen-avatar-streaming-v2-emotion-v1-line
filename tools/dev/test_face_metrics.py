"""CPU tests of qwen_avatar.face_metrics (numpy + cv2, synthetic landmarks / frames with a KNOWN answer).

    python tools/dev/test_face_metrics.py

The landmark metrics replace F0's mouth-box proxy, so each one is checked against a face whose mouth opening, head
position, scale, rotation and blinking are set by construction: the opening must be recovered, must not change when the
head moves / scales / rotates, a late mouth must be reported late by the right number of frames, and a frozen mouth must
never be skipped.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "niloys"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen_avatar.face_metrics as FM                                           # noqa: E402
import qwen_avatar.lipsync_metrics as LM                                        # noqa: E402
import synth_face as SF                                                         # noqa: E402

n_ok = 0


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


def raises(fn, exc=ValueError) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


rng = np.random.default_rng(0)
N = 300


def face(opening, **kw):
    """landmarks [N,68,2] of the shared synthetic face (tools/dev/synth_face.py), with this file's random generator."""
    return SF.face(opening, rng=rng, **kw)


# speech-like envelope: bursts of different size and length with pauses between
env = np.zeros(N)
for s, l, a in [(10, 20, 1.0), (45, 15, 0.6), (75, 30, 1.2), (120, 12, 0.8), (150, 25, 1.0), (200, 40, 0.9), (260, 18, 1.1)]:
    env[s:s + l] = a * (0.6 + 0.4 * np.sin(np.linspace(0, 6 * np.pi, l)) ** 2)
env = LM.moving_mean(env, 3)
open_true = 0.02 + 0.10 * env / env.max()

# ---- 1. geometry
L = face(open_true)
check("face_scale is the inter-ocular distance (100 here)", abs(FM.face_scale(L) - 100.0) < 1e-6, f"{FM.face_scale(L):.3f}")
op = FM.mouth_opening(L)
check("mouth_opening recovers the set opening: lip gap 100 x opening over the inter-ocular 100",
      np.allclose(op, open_true, atol=1e-9), f"max err {np.abs(op - open_true).max():.2e}")
for tag, k in (("translated", dict(shift=(37.0, -12.0))), ("scaled x1.8", dict(scale=1.8)), ("rotated 20 deg", dict(rot=0.35)),
               ("translated + scaled + rotated", dict(shift=(5.0, 9.0), scale=0.6, rot=-0.2))):
    check(f"mouth_opening is invariant when the head is {tag}", np.allclose(FM.mouth_opening(face(open_true, **k)), op, atol=1e-6))
check("mouth_width is the corner distance / inter-ocular distance (0.55)", np.allclose(FM.mouth_width(L), 0.55, atol=1e-6))
bad = L.copy()
bad[:, 45] = bad[:, 36]
check("a degenerate face (eye corners coincide) raises ValueError instead of dividing by ~0", raises(lambda: FM.face_scale(bad)))
check("landmarks with the wrong shape raise ValueError", raises(lambda: FM.mouth_opening(np.zeros((5, 20, 2)))))

# ---- 2. articulation report: lag sign, frozen mouth, unrelated mouth
rep = FM.articulation_report(op, env)
check("a mouth driven by the speech: high articulation correlation at lag ~0",
      rep["corr"]["hp_best_corr"] > 0.9 and abs(rep["corr"]["best_lag_frames"]) <= 1, f"{rep['corr']['hp_best_corr']:.2f}")
late = FM.articulation_report(FM.mouth_opening(face(np.roll(open_true, 3))), env)
check("a mouth 3 frames LATE is reported late by +3 (the convention of lipsync_metrics)",
      late["corr"]["best_lag_frames"] == 3, f"{late['corr']['best_lag_frames']}")
early = FM.articulation_report(FM.mouth_opening(face(np.roll(open_true, -2))), env)
check("a mouth 2 frames EARLY is reported as -2", early["corr"]["best_lag_frames"] == -2, f"{early['corr']['best_lag_frames']}")
frozen = FM.articulation_report(FM.mouth_opening(face(np.full(N, 0.05))), env)
check("a frozen mouth is reported motionless with correlation 0 (never skipped as NaN)",
      frozen["corr"]["motionless"] and frozen["corr"]["hp_best_corr"] == 0.0 and frozen["open_range"] < 1e-9)
rand = FM.articulation_report(FM.mouth_opening(face(0.02 + 0.1 * rng.random(N))), env)
check("a mouth unrelated to the speech scores low", abs(rand["corr"]["hp_best_corr"]) < 0.35, f"{rand['corr']['hp_best_corr']:.2f}")
check("open_range is the p95 - p05 spread of the opening",
      abs(rep["open_range"] - (np.percentile(op, 95) - np.percentile(op, 5))) < 1e-9)
big = FM.articulation_report(FM.mouth_opening(face(2.0 * open_true)), env)
check("a mouth that moves twice as far has twice the range at the same correlation",
      abs(big["open_range"] / rep["open_range"] - 2.0) < 0.05
      and abs(big["corr"]["hp_best_corr"] - rep["corr"]["hp_best_corr"]) < 0.02, f"{big['open_range'] / rep['open_range']:.2f}")
check("d' separates open-mouth speech frames from closed-mouth silence for a speech-driven mouth",
      rep["dprime"] > 3.0, f"{rep['dprime']:.1f}")
check("d' is ~0 for a mouth that ignores the speech", abs(rand["dprime"]) < 1.0, f"{rand['dprime']:.2f}")

# ---- 3. speech masks do not depend on the recording level
sp1, si1 = FM.speech_masks(env)
sp2, si2 = FM.speech_masks(env * 37.0)
check("speech_masks are identical for a 37x louder recording", (sp1 == sp2).all() and (si1 == si2).all())
check("speech and silence masks are disjoint and both non-empty", not (sp1 & si1).any() and sp1.sum() > 20 and si1.sum() > 20)
z1, z2 = FM.speech_masks(np.zeros(50))
check("an all-silent clip has no speech and no silence frames (nothing to separate)", not z1.any() and not z2.any())

# ---- 4. stability: speech must not move the rigid points; noise and drift are measured
st_clean = FM.head_stability(face(open_true))
check("a steady head has zero jitter / wobble / drift whatever the mouth does",
      st_clean["head_jitter"] < 1e-9 and st_clean["head_wobble"] < 1e-9 and st_clean["head_drift"] < 1e-9)
noisy = FM.head_stability(face(open_true, noise=0.8))
check("landmark noise shows up as head jitter", noisy["head_jitter"] > 20 * max(st_clean["head_jitter"], 1e-6),
      f"{noisy['head_jitter']:.4f}")
sway = np.stack([np.sin(np.arange(N) / 30.0) * 12.0, np.zeros(N)], 1)
st_sway = FM.head_stability(face(open_true, shift=sway))
check("a slow sway is drift, not jitter", st_sway["head_drift"] > 0.1 and st_sway["head_jitter"] < 0.01,
      f"drift {st_sway['head_drift']:.3f} jitter {st_sway['head_jitter']:.4f}")
shake = np.stack([(np.arange(N) % 2) * 4.0, np.zeros(N)], 1)
check("a per-frame shake is large jitter", FM.head_stability(face(open_true, shift=shake))["head_jitter"] > 0.03)
check("stability is normalised by the face size (a bigger render does not look shakier)",
      abs(FM.head_stability(face(open_true, scale=2.0))["head_jitter"] - st_clean["head_jitter"]) < 1e-9)


# ---- 5. eyes, brows, blinks
ear_open = FM.eye_aspect(face(open_true))
check("eye aspect ratio of the open template is 0.3 +- 0.05",
      np.allclose(ear_open, ear_open[0]) and 0.25 < ear_open[0] < 0.35, f"{ear_open[0]:.3f}")
blink = face(open_true).copy()
for t in (50, 51, 52, 150, 151, 152, 153):
    blink[t, [37, 38, 43, 44], 1] += 5.5
    blink[t, [41, 40, 47, 46], 1] -= 5.5
ear_b = FM.eye_aspect(blink)
check("closing the eyelids lowers the eye aspect ratio", ear_b[51] < 0.5 * ear_b[0], f"{ear_b[51]:.3f} vs {ear_b[0]:.3f}")
check("two blinks in 12 s are counted as 10 per minute", abs(FM.blink_rate(ear_b) - 10.0) < 1e-6, f"{FM.blink_rate(ear_b):.2f}")
check("no blinks -> 0 per minute", FM.blink_rate(ear_open) == 0.0)
check("a one-frame dip (landmark glitch) is not a blink", FM.blink_rate(np.where(np.arange(N) == 100, 0.05, 0.3)) == 0.0)
check("too short a clip has no blink rate", np.isnan(FM.blink_rate(np.ones(5))))
raised = face(open_true).copy()
raised[:, 17:27, 1] -= 10
check("raising the brows increases the brow height",
      FM.brow_height(raised).mean() > FM.brow_height(face(open_true)).mean() + 0.05)

# ---- 6. frame quality
H = 128
yy, xx = np.mgrid[0:H, 0:H]
checker = (((yy // 4 + xx // 4) % 2) * 120 + 60).astype(np.uint8)
sharp_fr = np.repeat(checker[None, :, :, None], 3, 3).repeat(20, 0)
blur_fr = np.stack([cv2.GaussianBlur(f, (0, 0), 3.0) for f in sharp_fr])
box = (0.2, 0.3, 0.8, 0.9)
check("sharpness: a blurred frame scores far below the sharp one",
      FM.sharpness(blur_fr, box)["mean"] < 0.2 * FM.sharpness(sharp_fr, box)["mean"])
check("sharpness of a flat frame is ~0", FM.sharpness(np.full((5, H, H, 3), 120, np.uint8), box)["mean"] < 1e-6)
small_static = FM.downsample_rgb(sharp_fr, 32)
check("downsample_rgb returns float32 [N,3,s,s] in 0..1",
      small_static.shape == (20, 3, 32, 32) and small_static.dtype == np.float32
      and 0 <= small_static.min() and small_static.max() <= 1.0)
mask = FM.box_mask(32, (0.25, 0.25, 0.75, 0.75))
check("box_mask marks the right fraction of the frame", abs(mask.mean() - 0.25) < 0.02, f"{mask.mean():.3f}")
t_static = FM.temporal_abs(small_static, mask)
check("a static video has zero temporal energy / spike / jerk", t_static["energy"] < 1e-9 and t_static["jerk"] < 1e-9)
flick = small_static.copy()
flick[::2] = np.clip(flick[::2] + 0.2, 0, 1)
t_flick = FM.temporal_abs(flick, mask)
smooth = small_static + np.linspace(0, 0.2, 20)[:, None, None, None].astype(np.float32)
t_smooth = FM.temporal_abs(smooth, mask)
check("alternating brightness (flicker) has far more jerk than the same change spread smoothly",
      t_flick["jerk"] > 10 * t_smooth["jerk"], f"flicker {t_flick['jerk']:.4f} vs smooth {t_smooth['jerk']:.5f}")
check("temporal_abs of a 2-frame video is NaN, not an error", np.isnan(FM.temporal_abs(small_static[:2], mask)["jerk"]))

# ---- 7. motion range violations
m = np.clip(rng.normal(size=(100, 2, 32)), -2.5, 2.5)              # strictly inside [-3, 3]
lo, hi = np.full(32, -3.0), np.full(32, 3.0)
check("no value outside the range -> 0 violations", FM.motion_range_violation(m, lo, hi) == 0.0)
m2 = m.copy()
m2[:10, :, 5] = 9.0
check("20 of 6400 values outside -> the fraction", abs(FM.motion_range_violation(m2, lo, hi) - 20 / 6400) < 1e-9)
print(f"\nALL {n_ok} FACE-METRIC CHECKS PASSED")

