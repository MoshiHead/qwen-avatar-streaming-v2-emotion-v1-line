"""Lip-sync / motion-fidelity metrics for the renderer-diagnosis notebooks (numpy only, unit-tested on CPU).

Everything here is READ-ONLY measurement: nothing in this module touches an adapter, a renderer or a dataset.

Conventions
    fps            25 (two motion frames per 80 ms audio step)
    lag            in 25 fps frames; lag > 0 means the VIDEO / MOTION is LATE relative to the reference
                   (signal[t] ~ reference[t - lag]), the sign convention of qwen_avatar.preview.sync_lag
    audio envelope RMS of each 40 ms of speech (a crude but renderer-independent proxy for mouth opening)

These are proxies, not ground truth: a mouth that follows speech loudness is necessary for good lip-sync, not
sufficient (visemes are not measured). The numbers are meant for COMPARING the same audio through different
motion sources / renderers, never as an absolute quality score.
"""
from __future__ import annotations

import numpy as np

FPS = 25
SR = 24_000


# ---------------------------------------------------------------- basic signals

def audio_envelope(pcm, n_frames: int, sr: int = SR, fps: int = FPS) -> np.ndarray:
    """pcm (int16 or float, mono) -> RMS per video frame [n_frames] (zero-padded past the end)."""
    x = np.asarray(pcm)
    if x.dtype.kind in "iu":
        x = x.astype(np.float32) / 32768.0
    x = x.astype(np.float64)
    hop = int(round(sr / fps))
    out = np.zeros(int(n_frames), np.float64)
    for i in range(int(n_frames)):
        seg = x[i * hop:(i + 1) * hop]
        if seg.size:
            out[i] = float(np.sqrt(np.mean(seg * seg)))
    return out


def moving_mean(x, win: int) -> np.ndarray:
    """Centered moving average with edge replication (win in frames)."""
    x = np.asarray(x, np.float64)
    if win <= 1 or x.size == 0:
        return x.copy()
    k = int(win)
    pad_l, pad_r = k // 2, k - 1 - k // 2
    xp = np.concatenate([np.full(pad_l, x[0]), x, np.full(pad_r, x[-1])])
    c = np.cumsum(np.concatenate([[0.0], xp]))
    return (c[k:] - c[:-k]) / k


def highpass(x, win: int = 25) -> np.ndarray:
    """x minus its centered moving average: removes the held pose, keeps the articulation."""
    x = np.asarray(x, np.float64)
    return x - moving_mean(x, win)


def pearson(a, b) -> float:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    n = min(a.size, b.size)
    if n < 3:
        return float("nan")
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-12 else float("nan")


def lag_scan(sig, ref, max_lag: int = 8):
    """Best lag (frames) of `sig` against `ref`, searching +-max_lag.

    corr(lag) = pearson(sig[t], ref[t - lag]) over the overlap. Returns (best_lag, best_corr, corr_at_0,
    {lag: corr}). lag > 0: sig is LATE.
    """
    sig = np.asarray(sig, np.float64)
    ref = np.asarray(ref, np.float64)
    n = min(sig.size, ref.size)
    sig, ref = sig[:n], ref[:n]
    table = {}
    for lag in range(-int(max_lag), int(max_lag) + 1):
        if lag >= 0:
            a, b = sig[lag:], ref[:n - lag]
        else:
            a, b = sig[:n + lag], ref[-lag:]
        table[lag] = pearson(a, b)
    finite = {k: v for k, v in table.items() if np.isfinite(v)}
    if not finite:
        return 0, float("nan"), float("nan"), table
    best = max(finite, key=finite.get)
    return int(best), float(finite[best]), float(table.get(0, float("nan"))), table


MOTIONLESS_STD = 1e-6


def lipsync_report(mouth_signal, envelope, max_lag: int = 8, hp_win: int = 25) -> dict:
    """Mouth-opening proxy against the audio envelope: raw and high-passed (articulation only).

    A mouth that never moves has no variance, so its correlation is undefined (NaN). That is the WORST lip-sync, not a
    missing measurement: it is reported as correlation 0 with `motionless: True`, so it can never be skipped by the
    NaN-safe aggregation (which would silently hide a frozen mouth). A flat AUDIO envelope is a different problem
    (nothing to correlate with) and stays NaN.
    """
    sig = np.asarray(mouth_signal, np.float64)
    lag, best, c0, _ = lag_scan(sig, envelope, max_lag)
    hp_lag, hp_best, hp_c0, _ = lag_scan(highpass(sig, hp_win), highpass(envelope, hp_win), max_lag)
    rep = {"corr0": c0, "best_lag_frames": lag, "best_lag_ms": lag * 1000.0 / FPS, "best_corr": best,
           "hp_corr0": hp_c0, "hp_best_lag_frames": hp_lag, "hp_best_corr": hp_best, "motionless": False}
    env_alive = float(np.std(np.asarray(envelope, np.float64))) > MOTIONLESS_STD
    if env_alive and (sig.size < 3 or float(np.std(sig)) < MOTIONLESS_STD
                      or float(np.std(highpass(sig, hp_win))) < MOTIONLESS_STD):
        rep.update(corr0=0.0, best_corr=0.0, hp_corr0=0.0, hp_best_corr=0.0, best_lag_frames=0, best_lag_ms=0.0,
                   hp_best_lag_frames=0, motionless=True)
    return rep


# ---------------------------------------------------------------- motion-space fidelity

def motion_similarity(pred, gt, max_lag: int = 8) -> dict:
    """pred, gt [F, 32] motion in the SAME units (avatar space). Variance-weighted per-dimension comparison.

    best_lag_frames  one global lag (pred late > 0) maximising the variance-weighted correlation
    corr / corr0     that weighted correlation at the best lag / at lag 0
    amp_ratio        sum(std_pred) / sum(std_gt) over dimensions (1 = same articulation size)
    nmse             mean((pred-gt)^2 / var_gt) at the best lag
    """
    p = np.asarray(pred, np.float64)
    g = np.asarray(gt, np.float64)
    p = p.reshape(-1, p.shape[-1])
    g = g.reshape(-1, g.shape[-1])
    n = min(len(p), len(g))
    p, g = p[:n], g[:n]
    var_g = g.var(0)
    w = var_g / max(float(var_g.sum()), 1e-12)

    def at(lag):
        if lag >= 0:
            a, b = p[lag:], g[:n - lag]
        else:
            a, b = p[:n + lag], g[-lag:]
        if len(a) < 3:
            return float("nan"), float("nan")
        cs = np.array([pearson(a[:, d], b[:, d]) for d in range(a.shape[1])])
        ok = np.isfinite(cs)
        c = float((cs[ok] * w[ok]).sum() / max(float(w[ok].sum()), 1e-12)) if ok.any() else float("nan")
        mse = float(np.mean((a - b) ** 2 / np.maximum(var_g, 1e-8)))
        return c, mse

    table = {lag: at(lag) for lag in range(-int(max_lag), int(max_lag) + 1)}
    finite = {k: v for k, v in table.items() if np.isfinite(v[0])}
    best = max(finite, key=lambda k: finite[k][0]) if finite else 0
    return {"best_lag_frames": int(best), "best_lag_ms": best * 1000.0 / FPS,
            "corr": finite[best][0] if finite else float("nan"),
            "corr0": table[0][0], "nmse": finite[best][1] if finite else float("nan"),
            "amp_ratio": float(p.std(0).sum() / max(float(g.std(0).sum()), 1e-12))}


# ---------------------------------------------------------------- aggregation + verdict

def _mean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def summarize(clips: list[dict]) -> dict:
    """clips: per-clip dicts with lipsync.{gt_full, adapter_full, adapter_narrow, gt_narrow} (each a lipsync_report)
    and motion (a motion_similarity). -> means over clips (NaN-safe)."""
    out = {"n_clips": len(clips)}
    for k in ("gt_full", "adapter_full", "adapter_narrow", "gt_narrow"):
        rs = [c["lipsync"][k] for c in clips if k in c.get("lipsync", {})]
        out[k] = {"n": len(rs), "corr0": _mean([r["corr0"] for r in rs]),
                  "best_corr": _mean([r["best_corr"] for r in rs]),
                  "hp_corr0": _mean([r["hp_corr0"] for r in rs]),
                  "hp_best_corr": _mean([r["hp_best_corr"] for r in rs]),
                  "best_lag_frames": _mean([r["best_lag_frames"] for r in rs])}
    ms = [c["motion"] for c in clips if c.get("motion")]
    out["motion"] = {"n": len(ms), "corr": _mean([m["corr"] for m in ms]), "corr0": _mean([m["corr0"] for m in ms]),
                     "best_lag_frames": _mean([m["best_lag_frames"] for m in ms]),
                     "amp_ratio": _mean([m["amp_ratio"] for m in ms]), "nmse": _mean([m["nmse"] for m in ms])}
    return out



# Thresholds are HEURISTICS, chosen to separate the cases the diagnosis must tell apart. They are written into the
# report so a reader can see exactly which numbers a finding rests on and change them.
CEILING_LOW = 0.50      # real motion through the full renderer correlates with speech below this: weak proxy / ceiling
NEAR_CEILING = 0.85     # adapter / ceiling ratio at or above this: the adapter is not the weak link
FALLS_SHORT = 0.70      # below this the adapter clearly loses lip-sync the real motion has
LAG_FLAG = 1.0          # frames (40 ms)
RENDERER_DIFF = 0.05    # |corr(full) - corr(narrow)| below this: the renderer does not change the lip-sync
MOTION_LOW = 0.70       # variance-weighted corr of adapter vs real motion below this: the motion itself differs
AMP_LOW, AMP_HIGH = 0.85, 1.20


def _verdict_lipsync(s: dict, f: list, rec: list) -> None:
    key = "hp_best_corr"
    A, B, C, D = (s[k][key] for k in ("gt_full", "adapter_full", "adapter_narrow", "gt_narrow"))
    if s["gt_full"]["n"] > 0 and np.isfinite(A):
        if A < CEILING_LOW:
            f.append(f"CEILING: the REAL motion latents of the dataset, driven through the FULL renderer, follow the speech "
                     f"envelope only weakly (articulation corr {A:.2f} < {CEILING_LOW}). A weak mouth-to-audio correlation "
                     f"is then a property of the proxy / the audio / the renderer, not of the adapter: no adapter can be "
                     f"expected to beat the labels it is trained on.")
        else:
            f.append(f"CEILING: real motion through the full renderer follows the speech envelope (articulation corr "
                     f"{A:.2f}). That is the reference the adapter is judged against.")
        if np.isfinite(B) and A > 1e-6:
            r = B / A
            if r >= NEAR_CEILING:
                f.append(f"ADAPTER vs CEILING: the existing adapter reaches {r:.0%} of the real-motion lip-sync on the full "
                         f"renderer ({B:.2f} vs {A:.2f}). On this speech it is NOT the weak link.")
                rec.append("Do not retrain the adapter for lip-sync: it is at the ceiling of the real labels. Improve the "
                           "renderer side (teacher / student renderer) or the audio the adapter hears.")
            elif r < FALLS_SHORT:
                f.append(f"ADAPTER vs CEILING: the adapter keeps only {r:.0%} of the real-motion lip-sync on the full "
                         f"renderer ({B:.2f} vs {A:.2f}). There is headroom a better-trained adapter could recover.")
                rec.append("A new adapter trained on real speech-to-motion pairs (dataset design B) is justified.")
            else:
                f.append(f"ADAPTER vs CEILING: the adapter reaches {r:.0%} of the real-motion lip-sync ({B:.2f} vs {A:.2f}): "
                         f"between 'at the ceiling' and 'clear headroom'.")
                rec.append("Marginal headroom: retrain only together with another change (labels or features).")
    else:
        f.append("No ground-truth clips were available: the ceiling comparison was skipped.")
    if np.isfinite(B) and np.isfinite(C):
        d = B - C
        if abs(d) < RENDERER_DIFF:
            f.append(f"RENDERER: the same adapter motion lip-syncs equally on the full ({B:.2f}) and the narrow ({C:.2f}) "
                     f"renderer. The renderer is not what loosens the mouth.")
        else:
            better = "full" if d > 0 else "narrow"
            f.append(f"RENDERER: the same adapter motion lip-syncs differently ({B:.2f} full vs {C:.2f} narrow; {better} is "
                     f"better). The renderer changes the mouth.")
            rec.append(f"The {better} renderer shows the adapter's mouth better: inspect the other one's mouth region first.")
    if s["gt_full"]["n"] > 0 and np.isfinite(D) and np.isfinite(A) and abs(A - D) >= RENDERER_DIFF:
        f.append(f"REAL MOTION on both renderers: full {A:.2f} vs narrow {D:.2f}.")



def _verdict_motion(s: dict, f: list, rec: list) -> None:
    m = s["motion"]
    if not (m["n"] and np.isfinite(m["corr"])):
        return
    lag = m["best_lag_frames"]
    if abs(lag) >= LAG_FLAG:
        f.append(f"TIMING: the adapter's motion is best aligned with the real motion at a lag of {lag:+.1f} frames "
                 f"({lag * 40:+.0f} ms; + = late).")
        rec.append("Timing offset between adapter and real motion: check the lookahead / alignment before retraining.")
    else:
        f.append(f"TIMING: adapter motion is aligned with the real motion (best lag {lag:+.1f} frames).")
    if m["corr"] < MOTION_LOW:
        f.append(f"MOTION: the adapter's motion matches the real motion only partly (variance-weighted corr "
                 f"{m['corr']:.2f} < {MOTION_LOW}); the dataset speakers differ from the voice the adapter was trained "
                 f"on, so this is expected to be imperfect, but it bounds what the labels can teach.")
    else:
        f.append(f"MOTION: adapter motion matches the real motion (variance-weighted corr {m['corr']:.2f}).")
    if m["amp_ratio"] < AMP_LOW:
        f.append(f"AMPLITUDE: the adapter articulates at {m['amp_ratio']:.0%} of the real motion's size (damped).")
        rec.append("Damped articulation: retrain with a loss that rewards amplitude, or raise the runtime gain.")
    elif m["amp_ratio"] > AMP_HIGH:
        f.append(f"AMPLITUDE: the adapter articulates at {m['amp_ratio']:.0%} of the real motion's size (exaggerated).")
    else:
        f.append(f"AMPLITUDE: articulation size matches the real motion ({m['amp_ratio']:.0%}).")


def verdict(s: dict) -> dict:
    """Findings + a recommendation from `summarize`. Every finding quotes the numbers it rests on."""
    f, rec = [], []
    _verdict_lipsync(s, f, rec)
    _verdict_motion(s, f, rec)
    if not rec:
        rec.append("No single weak link was isolated by these metrics; review the videos before deciding.")
    return {"findings": f, "recommendation": rec,
            "thresholds": {"ceiling_low": CEILING_LOW, "near_ceiling": NEAR_CEILING, "falls_short": FALLS_SHORT,
                           "lag_flag": LAG_FLAG, "renderer_diff": RENDERER_DIFF, "motion_low": MOTION_LOW,
                           "amp_low": AMP_LOW, "amp_high": AMP_HIGH}}

