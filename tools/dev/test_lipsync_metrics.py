"""CPU tests of qwen_avatar.lipsync_metrics (numpy only, synthetic signals with a KNOWN answer).

    python tools/dev/test_lipsync_metrics.py

A diagnosis is only as trustworthy as its metrics, so each one is checked against a signal whose lag, correlation
and amplitude are known by construction, including the sign convention (lag > 0 = the signal is LATE).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "niloys"))
import qwen_avatar.lipsync_metrics as LM                                    # noqa: E402

n_ok = 0


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


rng = np.random.default_rng(0)
N = 400
# a speech-like envelope: bursts of different length / size separated by pauses
env = np.zeros(N)
for s, l, a in [(10, 20, 1.0), (45, 15, 0.6), (75, 30, 1.2), (120, 12, 0.8), (150, 25, 1.0), (200, 40, 0.9),
                (260, 18, 1.1), (300, 22, 0.7), (340, 30, 1.0)]:
    env[s:s + l] = a * (0.6 + 0.4 * np.sin(np.linspace(0, 6 * np.pi, l)) ** 2)
env = LM.moving_mean(env, 3)

# ---- 1. audio envelope
sr = LM.SR
t = np.arange(sr * 2) / sr
pcm = np.sin(2 * np.pi * 220 * t) * np.concatenate([np.zeros(sr // 2), np.ones(sr), np.zeros(sr // 2)])
e = LM.audio_envelope((pcm * 32767).astype(np.int16), 50)
check("audio_envelope: one value per 40 ms frame, silence = 0, a unit sine = 1/sqrt(2)",
      e.shape == (50,) and e[:10].max() < 1e-3 and abs(e[20] - 1 / np.sqrt(2)) < 0.02, f"{e[20]:.3f}")
check("audio_envelope accepts int16 and float input identically",
      np.allclose(LM.audio_envelope((pcm * 32767).astype(np.int16), 50), LM.audio_envelope(pcm, 50), atol=1e-3))
check("audio_envelope zero-pads past the end of the audio", LM.audio_envelope(np.ones(2000, np.float32), 5)[-1] == 0.0)

# ---- 2. correlation + lag (sign convention: lag > 0 = signal LATE)
check("pearson: identical = 1, negated = -1, constant = nan",
      abs(LM.pearson(env, env) - 1) < 1e-9 and abs(LM.pearson(env, -env) + 1) < 1e-9
      and np.isnan(LM.pearson(np.ones(10), env[:10])))
for true_lag in (-5, -2, 0, 3, 6):
    sig = np.roll(env, true_lag)                  # np.roll(+k): sig[t] = env[t - k]  -> late by k
    lag, best, c0, _ = LM.lag_scan(sig, env, max_lag=8)
    check(f"lag_scan recovers a known lag of {true_lag:+d} frames (positive = signal late)",
          lag == true_lag and best > 0.98, f"lag {lag}, corr {best:.3f}")
noisy = np.roll(env, 4) + rng.normal(0, 0.08, N)
check("lag_scan survives noise", LM.lag_scan(noisy, env, 8)[0] == 4)
check("lag_scan: unrelated signals give a low correlation", LM.lag_scan(rng.normal(size=N), env, 8)[1] < 0.3)

# ---- 3. high-pass keeps articulation, drops the held pose
held = np.full(N, 5.0) + 0.5 * env
hp = LM.highpass(held, 25)
check("highpass removes a constant pose and keeps the fast part",
      abs(float(hp.mean())) < 0.05 and LM.pearson(hp, LM.highpass(env, 25)) > 0.95)
slow = np.sin(np.linspace(0, 2 * np.pi, N))
check("highpass removes a slow drift (period >> window)", float(np.abs(LM.highpass(slow, 25)).max()) < 0.2)

# ---- 4. lipsync_report: a mouth that follows speech vs one that does not
follow = 0.8 * np.roll(env, 1) + 0.3
r1 = LM.lipsync_report(follow, env)
check("lipsync_report: a mouth that follows the speech 1 frame late reports lag +1 and a high correlation",
      r1["best_lag_frames"] == 1 and r1["hp_best_corr"] > 0.9 and abs(r1["best_lag_ms"] - 40) < 1e-6)
held_mouth = 3.0 + 0.05 * rng.normal(size=N)                      # mouth open and held: no articulation
check("lipsync_report: a held pose has no articulation correlation",
      abs(LM.lipsync_report(held_mouth, env)["hp_best_corr"]) < 0.3)
fr = LM.lipsync_report(np.full(N, 3.0), env)
check("lipsync_report: a mouth that NEVER moves is reported as correlation 0 + motionless (not NaN, which the "
      "NaN-safe averaging would silently drop and so hide the worst case)",
      fr["motionless"] is True and fr["hp_best_corr"] == 0.0 and fr["best_corr"] == 0.0)
check("lipsync_report: a moving mouth is not flagged motionless", r1["motionless"] is False)
check("lipsync_report: a flat AUDIO envelope (nothing to correlate with) stays NaN, not 'motionless'",
      not LM.lipsync_report(follow, np.zeros(N))["motionless"])
sm0 = LM.summarize([{"lipsync": {"adapter_full": LM.lipsync_report(np.full(N, 3.0), env)}, "motion": None},
                    {"lipsync": {"adapter_full": LM.lipsync_report(follow, env)}, "motion": None}])
check("summarize counts a frozen mouth as 0 in the mean (it drags the average down instead of vanishing)",
      0.0 < sm0["adapter_full"]["hp_best_corr"] < LM.lipsync_report(follow, env)["hp_best_corr"])

# ---- 5. motion_similarity
F = 300
base = rng.normal(size=(F, 32)).cumsum(0) * 0.05
gt = base + 0.01 * rng.normal(size=(F, 32))
sim = LM.motion_similarity(gt.copy(), gt)
check("motion_similarity: identical motion -> corr 1, lag 0, amp 1, nmse 0",
      sim["corr"] > 0.999 and sim["best_lag_frames"] == 0 and abs(sim["amp_ratio"] - 1) < 1e-9 and sim["nmse"] < 1e-9)
check("motion_similarity: motion delayed by 3 frames -> best lag +3",
      LM.motion_similarity(np.roll(gt, 3, axis=0), gt)["best_lag_frames"] == 3)
check("motion_similarity: motion advanced by 2 frames -> best lag -2",
      LM.motion_similarity(np.roll(gt, -2, axis=0), gt)["best_lag_frames"] == -2)
half = gt.mean(0) + 0.5 * (gt - gt.mean(0))
sh = LM.motion_similarity(half, gt)
check("motion_similarity: half-size articulation -> amp_ratio 0.5 with corr still 1",
      abs(sh["amp_ratio"] - 0.5) < 1e-6 and sh["corr"] > 0.999)
check("motion_similarity: unrelated motion has a low correlation",
      LM.motion_similarity(rng.normal(size=(F, 32)).cumsum(0) * 0.05, gt)["corr"] < 0.5)
check("motion_similarity weights dimensions by the real motion's variance (a flat dimension does not count)",
      LM.motion_similarity(np.c_[gt[:, :31], np.zeros(F)], np.c_[gt[:, :31], np.full(F, 7.0)])["corr"] > 0.99)
check("motion_similarity accepts [steps, 2, 32] input (the dataset layout)",
      LM.motion_similarity(gt.reshape(150, 2, 32), gt.reshape(150, 2, 32))["corr"] > 0.999)


# ---- 6. summarize + verdict
def clip(gtf, adf, adn, gtn, mot):
    return {"lipsync": {"gt_full": gtf, "adapter_full": adf, "adapter_narrow": adn, "gt_narrow": gtn}, "motion": mot}


def rep(hp_best):
    return {"corr0": hp_best, "best_corr": hp_best, "hp_corr0": hp_best, "hp_best_corr": hp_best,
            "best_lag_frames": 0, "best_lag_ms": 0.0, "hp_best_lag_frames": 0}


mot_ok = {"corr": 0.9, "corr0": 0.9, "best_lag_frames": 0, "best_lag_ms": 0, "nmse": 0.2, "amp_ratio": 1.0}
v = LM.verdict(LM.summarize([clip(rep(0.80), rep(0.78), rep(0.77), rep(0.79), mot_ok) for _ in range(3)]))
check("verdict: adapter at the ceiling of real motion -> 'NOT the weak link' and no retrain",
      any("NOT the weak link" in x for x in v["findings"]) and any("Do not retrain" in x for x in v["recommendation"]))
check("verdict: same lip-sync on both renderers -> 'renderer is not what loosens the mouth'",
      any("equally" in x for x in v["findings"]))
vs = LM.verdict(LM.summarize([clip(rep(0.80), rep(0.40), rep(0.41), rep(0.79), mot_ok) for _ in range(3)]))
check("verdict: adapter far below the real-motion ceiling -> headroom, retrain justified",
      any("headroom" in x for x in vs["findings"]) and any("dataset design B" in x for x in vs["recommendation"]))
vc = LM.verdict(LM.summarize([clip(rep(0.30), rep(0.28), rep(0.29), rep(0.30), mot_ok) for _ in range(3)]))
check("verdict: even REAL motion lip-syncs weakly -> flagged as a ceiling / proxy limit, not an adapter fault",
      any(x.startswith("CEILING") and "weakly" in x for x in vc["findings"]))
vr = LM.verdict(LM.summarize([clip(rep(0.80), rep(0.70), rep(0.40), rep(0.79), mot_ok) for _ in range(3)]))
check("verdict: the renderer changes the mouth -> says which one is better",
      any("full is better" in x for x in vr["findings"]))
mot_lag = dict(mot_ok, best_lag_frames=3.0, amp_ratio=0.6, corr=0.5)
vl = LM.verdict(LM.summarize([clip(rep(0.8), rep(0.7), rep(0.7), rep(0.8), mot_lag) for _ in range(3)]))
check("verdict: timing offset, partial motion match and damped amplitude are each reported",
      any(x.startswith("TIMING") and "+3.0" in x for x in vl["findings"])
      and any(x.startswith("MOTION") for x in vl["findings"]) and any("damped" in x for x in vl["findings"]))
vn = LM.verdict(LM.summarize([{"lipsync": {"adapter_full": rep(0.5), "adapter_narrow": rep(0.5)}, "motion": None}]))
check("verdict: with no ground-truth clips it says so instead of crashing",
      any("No ground-truth" in x for x in vn["findings"]))
sm = LM.summarize([clip(rep(float("nan")), rep(0.5), rep(0.5), rep(0.5), mot_ok),
                   clip(rep(0.6), rep(0.5), rep(0.5), rep(0.5), mot_ok)])
check("summarize ignores NaN clips", abs(sm["gt_full"]["hp_best_corr"] - 0.6) < 1e-9)
check("verdict always returns its thresholds (so the report is auditable)", "ceiling_low" in v["thresholds"])
print(f"\nALL {n_ok} LIPSYNC-METRIC CHECKS PASSED")

