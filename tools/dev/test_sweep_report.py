"""CPU tests of qwen_avatar.sweep_report: aggregation, paired statistics, validity gates and the verdict (numpy only).

    python tools/dev/test_sweep_report.py

The verdict is the part a reader trusts, so each rule is checked on a synthetic sweep whose answer is KNOWN: a gain that
really helps must be SUPPORTED; a gain that only enlarges the mouth, one that makes the head shake, one that leaves the
motion range, noise-sized differences, a failed landmark gate and a failed SyncNet gate must each be reported as such,
and the verdict must never claim more than the data allow.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "niloys"))
import qwen_avatar.sweep_report as R                                            # noqa: E402

n_ok = 0


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


rng = np.random.default_rng(0)


def panel(art=0.4, rng_=0.10, jit=0.010, spike=0.01, conf=0.9, low=0.0, sync=6.0, viol=0.0, lag=1.0, dp=2.0):
    return {"n_frames": 200, "motion": {"range_violation": viol, "guard_clip": 0.0},
            "lm": {"conf_mean": conf, "low_conf_frac": low},
            "art": {"corr": {"hp_best_corr": art, "corr0": art - 0.02, "best_lag_frames": lag}, "open_range": rng_, "dprime": dp},
            "stab": {"head_jitter": jit, "jaw_jitter": jit * 2, "head_wobble": jit},
            "quality": {"sharp_mean": 300.0, "mouth": {"spike": spike, "jerk": spike / 4}, "face": {"jerk": 0.001}},
            "sync": {"conf": sync, "min_dist": 8.0, "offset": 1}, "proxy": {"hp_best_corr": 0.3}}


def make(n=12, d_art=0.0, d_rng=0.0, d_jit=0.0, d_spike=0.0, viol=0.0, conf=0.9, real_sync=7.0, neg_sync=2.0, noise=0.02,
         gains=(1.0, 1.25, 1.5), real_art=0.3):
    """n clips x {full, narrow} x {real, each gain}; the gain k (index) adds k x d_* to the base gain's values."""
    clips = []
    for i in range(n):
        base_art = 0.40 + rng.normal(0, 0.05)
        c = {"name": f"c{i}", "group": ["happy", "sad", "angry"][i % 3], "panels": {}, "sync_neg": {}}
        for r in ("full", "narrow"):
            c["panels"][f"{r}|real"] = panel(art=real_art + rng.normal(0, 0.03), rng_=0.12, sync=real_sync, conf=conf)
            c["sync_neg"][f"{r}|real"] = {"conf": neg_sync}
            for k, g in enumerate(gains):
                c["panels"][f"{r}|{R.gain_key(g)}"] = panel(
                    art=base_art + k * d_art + rng.normal(0, noise), rng_=0.06 + k * d_rng, jit=0.010 + k * d_jit,
                    spike=0.010 + k * d_spike, conf=conf, viol=viol if k else 0.0, sync=4.0 + k * d_art * 4)
                c["sync_neg"][f"{r}|{R.gain_key(g)}"] = {"conf": 2.5}
        clips.append(c)
    return clips


def run(clips, gains=(1.0, 1.25, 1.5)):
    panels = sorted({p for c in clips for p in c["panels"]})
    s = R.summarize_panels(clips, panels)
    return panels, s, R.verdict(clips, panels, s, list(gains), 1.0)


# ---- 1. small helpers
check("get() walks nested dicts and returns NaN for anything missing", R.get({"a": {"b": 2}}, ("a", "b")) == 2.0
      and np.isnan(R.get({"a": {}}, ("a", "b"))) and np.isnan(R.get(None, ("a",))) and np.isnan(R.get({"a": None}, ("a",))))
check("gain_key is stable (g1.00 / g1.25)", R.gain_key(1) == "g1.00" and R.gain_key(1.25) == "g1.25")
ci = R.boot_ci(np.full(20, 0.1))
check("boot_ci of a constant is that constant", abs(ci[0] - 0.1) < 1e-9 and abs(ci[1] - 0.1) < 1e-9)
check("boot_ci refuses to give an interval for fewer than MIN_CLIPS values", np.isnan(R.boot_ci([0.1, 0.2])[0]))
lo, hi = R.boot_ci(rng.normal(0.5, 0.1, 40))
check("boot_ci brackets the true mean of noisy data", lo < 0.5 < hi and hi - lo < 0.15, f"[{lo:.3f}, {hi:.3f}]")
check("nanmean ignores NaN / None", abs(R.nanmean([1.0, float("nan"), None, 3.0]) - 2.0) < 1e-12 and np.isnan(R.nanmean([])))

# ---- 2. paired statistic
clips = make(d_art=0.10)
d = R.paired(clips, "full|g1.00", "full|g1.25", "art_hp")
check("paired: a gain that adds +0.10 to every clip is measured as +0.10 with an interval above 0",
      abs(d["mean_delta"] - 0.10) < 0.02 and d["ci_lo"] > 0 and d["improved"] >= 11, f"{d}")
dn = R.paired(make(d_art=0.0, noise=0.05), "full|g1.00", "full|g1.25", "art_hp")
check("paired: pure noise has an interval that contains 0", dn["ci_lo"] < 0 < dn["ci_hi"], f"[{dn['ci_lo']:.3f}, {dn['ci_hi']:.3f}]")
c_missing = make(n=6)
for c in c_missing[:3]:
    del c["panels"]["full|g1.25"]
check("paired uses only the clips that have BOTH panels", R.paired(c_missing, "full|g1.00", "full|g1.25", "art_hp")["n"] == 3)

# ---- 3. summaries: amplitude ratio vs the real panel of the same renderer, sync margin
panels, s, v = run(make())
check("amp_ratio = the panel's mouth range over the real motion's on the same renderer (0.06 / 0.12)",
      abs(s["full|g1.00"]["amp_ratio"] - 0.5) < 1e-6, f"{s['full|g1.00']['amp_ratio']:.3f}")
check("the real panels have no ratio against themselves", "amp_ratio" not in s["full|real"])
check("sync_margin = matched LSE-C - mismatched-audio LSE-C (7 - 2 for the real panel)", abs(s["full|real"]["sync_margin"] - 5.0) < 1e-9)
check("sync_win_frac = the share of clips where the matched pair beats the control by > SYNC_MARGIN_MIN",
      s["full|real"]["sync_win_frac"] == 1.0)

# ---- 4. validity gates
check("landmark gate passes on confident detections", v["gates"]["landmarks"]["ok"])
_, _, v_low = run(make(conf=0.4))
check("landmark gate FAILS when the detector is not confident, and the verdict says no landmark conclusion is drawn",
      not v_low["gates"]["landmarks"]["ok"] and any("GATE landmarks: FAIL" in f for f in v_low["findings"])
      and any("NO landmark-based conclusion" in f for f in v_low["findings"]))
check("a failed landmark gate makes no gain 'supported', whatever the numbers",
      not any(e["supported"] for e in run(make(d_art=0.2, conf=0.4))[2]["effects"]))
clips_np = make()
for c in clips_np:
    c["panels"]["narrow|g1.50"]["lm"] = {"conf_mean": float("nan"), "low_conf_frac": float("nan")}
_, _, v_np = run(clips_np)
check("a panel with NO landmarks fails the gate (it is never silently skipped)",
      not v_np["gates"]["landmarks"]["ok"] and "narrow|g1.50" in v_np["gates"]["landmarks"]["missing_panels"])
check("SyncNet gate passes when the real-motion renders beat the mismatched control", v["gates"]["syncnet"]["ok"])
_, _, v_sn = run(make(real_sync=2.2, neg_sync=2.0))
check("SyncNet gate FAILS when even the REAL-motion render does not beat the control; the verdict says it is not used",
      not v_sn["gates"]["syncnet"]["ok"] and any("GATE SyncNet: FAIL" in f and "NOT used" in f for f in v_sn["findings"]))
no_sync = make()
for c in no_sync:
    for p in c["panels"].values():
        p.pop("sync", None)
    c["sync_neg"] = {}
_, _, v_ns = run(no_sync)
check("without SyncNet the report says so and the landmark verdict still works",
      any("GATE SyncNet: not run" in f for f in v_ns["findings"]) and v_ns["gates"]["landmarks"]["ok"])

# ---- 5. the gain verdict
_, s_up, v_up = run(make(d_art=0.08, d_rng=0.02))
sup = {(e["renderer"], e["gain"]): e["supported"] for e in v_up["effects"]}
check("a gain that really improves the articulation correlation on both renderers is SUPPORTED",
      all(sup.values()) and len(sup) == 4, str(sup))
check("... and the recommendation names it, asks for the videos and says nothing is retrained",
      any("A higher gain helps" in r for r in v_up["recommendation"]) and any("videos" in r for r in v_up["recommendation"])
      and any("nothing is retrained" in r for r in v_up["recommendation"]))
_, _, v_size = run(make(d_art=0.0, d_rng=0.03, noise=0.05))
check("a gain that only ENLARGES the mouth (correlation unchanged) is not supported; the verdict says it is not a gain problem",
      not any(e["supported"] for e in v_size["effects"]) and any("not a gain problem" in r for r in v_size["recommendation"])
      and all(e["amp_delta"]["mean_delta"] > 0.02 for e in v_size["effects"]))
_, _, v_shake = run(make(d_art=0.08, d_jit=0.010))
check("a gain that helps the correlation but SHAKES the head (jitter x2-3) is rejected on stability",
      not any(e["supported"] for e in v_shake["effects"])
      and all(not e["stable"]["head_jitter"] for e in v_shake["effects"] if e["gain"] >= 1.25)
      and any("STABILITY FAIL: head_jitter" in f for f in v_shake["findings"]))
_, _, v_spk = run(make(d_art=0.08, d_spike=0.012))
check("a gain with a mouth-spike ratio > 1.5 x the real motion's is rejected",
      not any(e["supported"] for e in v_spk["effects"]) and any("STABILITY FAIL: mouth_spike" in f for f in v_spk["findings"]))
_, _, v_viol = run(make(d_art=0.08, viol=0.2))
check("a gain that pushes the motion out of the real range (20 % of values) is rejected",
      not any(e["supported"] for e in v_viol["effects"]) and any("in_range" in f for f in v_viol["findings"]))

_, _, v_few = run(make(n=3, d_art=0.2))
check("with fewer than MIN_CLIPS clips no gain is supported and the verdict says so",
      not any(e["supported"] for e in v_few["effects"]) and any("Only 3 clips" in f for f in v_few["findings"]))
_, _, v_small = run(make(d_art=0.008, noise=0.002))             # gains x1.25 / x1.5 add +0.008 / +0.016 (< MIN_DELTA 0.02)
check("a tiny improvement is statistically positive but below MIN_DELTA: it is NOT called an improvement",
      all(e["art_delta"]["ci_lo"] > 0 for e in v_small["effects"]) and not any(e["supported"] for e in v_small["effects"]),
      str([round(e["art_delta"]["mean_delta"], 3) for e in v_small["effects"]]))
_, _, v_worse = run(make(d_art=-0.08))
check("a gain that makes the correlation WORSE is not supported and its interval is below zero",
      not any(e["supported"] for e in v_worse["effects"]) and all(e["art_delta"]["ci_hi"] < 0 for e in v_worse["effects"]))
check("the base gain is never compared with itself", all(e["gain"] != 1.0 for e in v_up["effects"]))
check("sync deltas are only computed when the SyncNet gate passed",
      all(e["sync_delta"] is not None for e in v_up["effects"]) and all(e["sync_delta"] is None for e in v_sn["effects"]))

# ---- 6. renderer comparison
_, _, v_r = run(make())
check("identical renderers: 'no measurable difference' in how the mouth follows the speech",
      any("RENDERER" in f and "no measurable difference" in f for f in v_r["findings"]))
diff = make()
for c in diff:
    c["panels"]["narrow|g1.00"]["art"]["corr"]["hp_best_corr"] -= 0.15
_, _, v_rd = run(diff)
check("a renderer that really changes the correlation (-0.15) is reported as changing it",
      any("RENDERER" in f and "changes how the mouth follows" in f for f in v_rd["findings"]))
check("findings quote the real-motion reference and the amplitude ratio per renderer",
      any(f.startswith("[full] articulation") and "REAL motion" in f and "of the real mouth's" in f for f in v_r["findings"]))

# ---- 7. report files
META = {"n_clips": 12, "gains": [1.0, 1.25, 1.5], "base_gain": 1.0, "syncnet": True, "seconds": 1}
rep = R.build_report(make(), META, [1.0, 1.25, 1.5], 1.0)
check("the report is JSON-serialisable", bool(json.dumps(rep, default=float)))
check("panels are ordered renderer by renderer with the REAL motion first",
      rep["panels"][0] == "full|real" and rep["panels"][3] == "full|g1.50" and rep["panels"][4] == "narrow|real")
md = R.report_markdown(rep)
check("the markdown has the table, findings, recommendation, legend and the 'does NOT prove' section",
      all(t in md for t in ("| full|real |", "## Findings", "## Recommendation", "## Legend", "What this does NOT prove")))
check("by_group summarises every emotion group", set(rep["by_group"]) == {"happy", "sad", "angry"})
check("an empty clip list does not crash the verdict", bool(R.verdict([], [], {}, [1.0], 1.0)["recommendation"]))
print(f"\nALL {n_ok} SWEEP-REPORT CHECKS PASSED")

