"""CPU unit tests of the renderer-gate metric math (numpy only, no GPU / torch needed).

    python tools/dev/test_renderer_gate.py

Each test builds synthetic "teacher" and "student" frames with a KNOWN relationship and asserts that
the metric reports it, so a passing gate means something and a failing one names the right cause.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "niloys" / "qwen_avatar"))
import renderer_gate as G  # noqa: E402

H = W = 32
rng = np.random.default_rng(0)
FACE = np.zeros((H, W), bool)
FACE[4:28, 4:28] = True
BROW = np.zeros((H, W), bool)
BROW[4:10, 4:28] = True
MOUTH = np.zeros((H, W), bool)
MOUTH[20:28, 8:24] = True
REG = {"face": FACE, "brows": BROW, "mouth": MOUTH}
ok_count = 0


def check(name, cond, detail=""):
    global ok_count
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    ok_count += 1


base = np.full((3, H, W), 0.5, np.float32)
pattern = np.zeros((3, H, W), np.float32)
pattern[:, 5:9, 6:26] = 0.08                      # a brow-like change
pattern[:, 21:26, 10:22] = -0.06                  # a mouth-like change
N = 12
T = base[None] + pattern[None] * rng.uniform(0.8, 1.2, (N, 1, 1, 1)).astype(np.float32)


def stats(S):
    return G.change_stats(S, T, base, base, REG)


# 1. identical renderer: ratio 1, corr 1
s = stats(T.copy())
check("identical -> ratio 1, corr 1", abs(s["face"]["ratio"] - 1) < 1e-6 and abs(s["face"]["corr"] - 1) < 1e-6)
check("teacher amplitude is reported in 0-255", s["brows"]["t_amp"] > 10, f"{s['brows']['t_amp']:.1f}")

# 2. half-strength student: ratio ~0.5, corr stays 1 (the OLD failure: right place, too faint)
S = base[None] + (T - base[None]) * 0.5
s = stats(S)
check("half strength -> ratio 0.5, corr 1", abs(s["face"]["ratio"] - 0.5) < 1e-5 and s["face"]["corr"] > 0.999)

# 3. double-strength student: ratio 2 (caught by ratio_max)
s = stats(base[None] + (T - base[None]) * 2.0)
check("double strength -> ratio 2", abs(s["face"]["ratio"] - 2.0) < 1e-5)

# 4. right size but wrong place (the global-diffuse failure): corr ~0
wrong = np.zeros_like(pattern)
wrong[:, 5:9, 6:26] = 0.0
wrong[:, 12:16, 6:26] = 0.08 * 2                  # same energy elsewhere
S = base[None] + wrong[None] * np.ones((N, 1, 1, 1), np.float32)
s = stats(S)
check("wrong place -> low corr", s["face"]["corr"] < 0.2, f"corr {s['face']['corr']:.3f}")

# 5. a faint global change (what renderer_narrow produced): low ratio and low corr in the brows
S = base[None] + 0.004 * rng.standard_normal((N, 3, H, W)).astype(np.float32)
s = stats(S)
check("diffuse faint change -> fails transfer", s["brows"]["ratio"] < 0.2 and s["brows"]["corr"] < 0.2)

# 6. temporal: identical motion -> all ratios 1
win = [np.arange(N)]
t = G.temporal_stats(T, T, win, FACE)
check("temporal identical -> ratios 1", abs(t["energy_ratio"] - 1) < 1e-6 and abs(t["spike_ratio"] - 1) < 1e-6)

# 7. temporal: motion over time; a student that damps it (the loss must not do this)
phase = np.sin(np.linspace(0, 4 * np.pi, N))[:, None, None, None].astype(np.float32)
Tm = base[None] + pattern[None] * phase
Sd = base[None] + pattern[None] * phase * 0.4
t = G.temporal_stats(Sd, Tm, win, FACE)
check("damped movement -> energy ratio 0.4", abs(t["energy_ratio"] - 0.4) < 1e-4, f"{t['energy_ratio']:.3f}")

# 8. temporal: a single flicker frame -> spike + jerk detected
Sf = Tm.copy()
Sf[6] += 0.2
t = G.temporal_stats(Sf, Tm, win, FACE)
check("one flicker frame -> spike and jerk ratios > 1.5", t["max_ratio"] > 3 and t["jerk_ratio"] > 1.5,
      f"max {t['max_ratio']:.1f} jerk {t['jerk_ratio']:.1f}")

# 9. natural movement that the teacher also has is NOT a spike
t = G.temporal_stats(Tm * 1.0, Tm, win, FACE)
check("same natural movement is not a spike", t["spike_ratio"] <= 1.0 + 1e-6)

# 10. psnr
a = np.full((2, 3, H, W), 0.5, np.float32)
b = a + 0.01
check("psnr of a 0.01 offset is 40 dB", abs(G.psnr_np(a, b) - 40.0) < 0.01)

# 11. evaluate_frames + the gate: a good student passes, a faint one fails with the right cause
frames_T = np.concatenate([base[None], T, T[:4], T[:4]])          # 0 neutral ref, 1..12 emotion, base, nbase
n_all = frames_T.shape[0]
idx = {"neutral_ref": 0, "transfer": {"offset": {3: list(range(1, 1 + N))}},
       "windows": {"data": [list(range(1, 1 + N))], "base": [list(range(1 + N, 5 + N))]}}
good = frames_T.copy()
good[1:1 + N] += rng.normal(0, 0.002, good[1:1 + N].shape).astype(np.float32)
faint = frames_T.copy()
faint[1:1 + N] = base[None] + (frames_T[1:1 + N] - base[None]) * 0.25
orig = frames_T.copy()
orig += rng.normal(0, 0.003, orig.shape).astype(np.float32)
m_good = G.evaluate_frames(good, frames_T, idx, REG)
m_faint = G.evaluate_frames(faint, frames_T, idx, REG)
m_orig = G.evaluate_frames(orig, frames_T, idx, REG)
g1 = G.check_gate(m_good, m_orig)
g2 = G.check_gate(m_faint, m_orig)
check("gate passes a good student", g1["pass"], "; ".join(c["name"] for c in g1["failures"]))
check("gate fails a faint student", not g2["pass"] and any(c["name"].startswith("transfer/") for c in g2["failures"]))
txt = G.format_gate(g2, "test")
check("failure text names the actual cause", "under-fit on emotional motion" in txt)

# 12. neutral-quality regression is detected
bad_neutral = frames_T.copy() + rng.normal(0, 0.03, frames_T.shape).astype(np.float32)
m_bad = G.evaluate_frames(bad_neutral, frames_T, idx, REG)
g3 = G.check_gate(m_bad, m_orig)
check("neutral quality loss is detected", any(c["name"].startswith("neutral_quality") for c in g3["failures"]))

# 13. selection score prefers the better transfer
check("selection score ranks good > faint",
      G.selection_score(m_good, ("offset",)) > G.selection_score(m_faint, ("offset",)))

print(f"\nALL {ok_count} RENDERER-GATE CHECKS PASSED")
