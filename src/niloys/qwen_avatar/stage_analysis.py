"""Pixel-level quality metrics of the stage test videos (numpy + cv2; unit-tested on CPU).

Everything here is READ-ONLY measurement of rendered frames and is built on the repository's own metric modules:
diagnose_renderers (mouth-box darkening signal), lipsync_metrics (audio envelope, lag scan, articulation correlation),
face_metrics (68-point landmarks, temporal statistics, sharpness). All numbers are PROXIES, never ground truth.

Per video:
    emotion visibility   mean |frame - reference frame| (0-255) in the brows / eyes / mouth boxes, late half of the clip
                         (the offset eases in over ~1 s). Reference = the same renderer's render of the original adapter /
                         neutral motion on the same audio, so the change is the expression alone.
    emotion distinctness smallest pairwise difference between the emotions' videos
    lip-sync             landmark mouth opening (when face-alignment is available and confident) else the mouth-box darkening
                         signal, against the audio envelope: high-passed articulation correlation + lag
    facial movement      RMS frame-to-frame change per box; roughness = RMS 2nd difference / RMS 1st difference
                         (0 = smooth, ~1.7 = white noise); p95 spike; outlier ("pop") frames
    blank / frozen       frames without contrast, runs of identical frames, non-finite renders
    other                sharpness (Laplacian variance), mean colour, A-vs-B difference / PSNR / colour shift
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_NILOYS = Path(__file__).resolve().parent.parent
if str(_NILOYS) not in sys.path:
    sys.path.insert(0, str(_NILOYS))

from qwen_avatar import diagnose_renderers as DR          # noqa: E402
from qwen_avatar import face_metrics as FM                # noqa: E402
from qwen_avatar import lipsync_metrics as LM             # noqa: E402
from qwen_avatar.stage_common import FACE_BOX, REGIONS, SMALL, isfin, longest_run  # noqa: E402


def build_masks(size: int = SMALL, regions=None, face_box=None) -> dict:
    regions = REGIONS if regions is None else regions
    m = {k: FM.box_mask(size, b) for k, b in regions.items()}
    m["face"] = FM.box_mask(size, FACE_BOX if face_box is None else face_box)
    m["expr"] = np.logical_or.reduce([m[k] for k in regions])
    return m


def region_change(small, ref_small, masks, regions=None, late_from: float = 0.5) -> dict:
    """mean |frame - reference| * 255 per region (all frames / late half / p90 over frames) + 'overall' (mean of the late-half values).
    Frames are aligned from 0 and truncated to the shorter clip."""
    regions = REGIONS if regions is None else regions
    n = int(min(len(small), len(ref_small)))
    if n == 0:
        return {**{k: {"mean": float("nan"), "late": float("nan"), "p90": float("nan")} for k in regions}, "overall": float("nan")}
    d = np.abs(small[:n] - ref_small[:n]).mean(1) * 255.0
    h = min(int(n * late_from), n - 1)
    out = {}
    for k in regions:
        pf = d[:, masks[k]].mean(1)
        out[k] = {"mean": float(pf.mean()), "late": float(pf[h:].mean()), "p90": float(np.percentile(pf, 90))}
    out["overall"] = float(np.mean([out[k]["late"] for k in regions]))
    return out


def landmark_metrics(u8, pcm16, extractor, box_px, conf_min: float = 0.6) -> dict:
    """68-point landmark lip-sync / stability of one video. extractor.frames(frames, box) -> (landmarks [N,68,2], confidence [N], redo)."""
    lms, conf, redo = extractor.frames(u8, box_px)
    scale = FM.face_scale(lms)
    opening = FM.mouth_opening(lms, scale)
    art = FM.articulation_report(opening, LM.audio_envelope(pcm16, len(u8)))
    brow = FM.brow_height(lms, scale)
    cm = float(np.mean(conf))
    return {"conf_mean": cm, "reliable": bool(cm >= conf_min), "redetections": int(redo), "articulation": art,
            "head": FM.head_stability(lms, scale), "brow_range": float(np.percentile(brow, 95) - np.percentile(brow, 5)),
            "blink_per_min": FM.blink_rate(FM.eye_aspect(lms))}


def lip_primary(m: dict) -> dict:
    """The lip-sync number used for comparisons: landmark articulation correlation when reliable, else the mouth-box proxy."""
    lmk = m.get("landmarks") or {}
    if lmk and lmk.get("reliable") and not lmk.get("error"):
        c = lmk["articulation"]["corr"]
        return {"source": "landmarks", "corr": c["hp_best_corr"], "lag_frames": c["hp_best_lag_frames"],
                "motionless": bool(c.get("motionless")), "open_range": lmk["articulation"]["open_range"]}
    p = m["lipsync"]["proxy"]
    return {"source": "mouth-box proxy", "corr": p["hp_best_corr"], "lag_frames": p["hp_best_lag_frames"],
            "motionless": bool(p.get("motionless")), "open_range": m["lipsync"]["signal_range"]}


def pop_frames(small, mask, th) -> np.ndarray:
    """Indices of isolated 'pop' frames: frame t differs from BOTH neighbours while the neighbours resemble each other, i.e. a one-frame
    glitch. A legitimate onset / offset (speech, an expression easing in) changes monotonically, so the frames around it do NOT
    resemble each other and it is not reported. All distances are mean |difference| (0-255) over the face box."""
    if small.shape[0] < 3:
        return np.zeros(0, int)
    x = small[:, :, mask]                                                    # [F,3,P]
    d1 = np.abs(np.diff(x, axis=0)).mean(axis=(1, 2)) * 255.0                # t -> t+1
    skip = np.abs(x[2:] - x[:-2]).mean(axis=(1, 2)) * 255.0                  # t-1 -> t+1 (frame t is the middle one)
    both = np.minimum(d1[:-1], d1[1:])                                       # distance of frame t+1... aligned to t = 1..F-2
    med = float(np.median(d1))
    hit = (both >= th["pop_ratio"] * skip + th["pop_abs"]) & (both >= th["pop_med_k"] * max(med, 1e-3))
    return np.flatnonzero(hit) + 1


def video_metrics(u8, small, pcm16, masks, boxes, th, finite: bool = True) -> dict:
    """All per-video metrics of ONE rendered video: uint8 [F,T,T,3] and its small float copy [F,3,s,s] (0..1)."""
    n = int(small.shape[0])
    fstd = small.std(axis=(1, 2, 3)) * 255.0
    blank = fstd < th["blank_std"]
    d_full = np.abs(np.diff(small, axis=0)).mean(axis=(1, 2, 3)) * 255.0 if n > 1 else np.zeros(0)
    frozen = d_full < th["frozen_diff"]
    pops = pop_frames(small, masks["face"], th)
    m = {"frames": n, "finite": bool(finite), "blank_frames": int(blank.sum()),
         "blank_fraction": float(blank.mean()) if n else 1.0, "frame_std_min": float(fstd.min()) if n else 0.0,
         "frozen_pairs": int(frozen.sum()), "frozen_fraction": float(frozen.mean()) if frozen.size else 0.0,
         "longest_frozen_run": longest_run(frozen) + (1 if frozen.any() else 0),
         "spikes": int(len(pops)), "spike_frames": [int(i) for i in pops[:12]]}
    for name in ("face", "mouth", "brows", "eyes"):
        t = FM.temporal_abs(small, masks[name])
        t["roughness"] = float(t["jerk"] / t["energy"]) if isfin(t["energy"]) and t["energy"] > 1e-9 else float("nan")
        m[name] = t
    env = LM.audio_envelope(pcm16, n)
    sig = DR.mouth_signal(DR.frames_box_luma(u8, boxes["mouth"]))
    p05, p95 = (float(np.percentile(sig, 5)), float(np.percentile(sig, 95))) if sig.size else (float("nan"),) * 2
    m["lipsync"] = {"proxy": LM.lipsync_report(sig, env), "signal_std": float(sig.std()) if sig.size else float("nan"),
                    "signal_range": p95 - p05, "audio_alive": bool(float(np.std(env)) > LM.MOTIONLESS_STD)}
    m["sharpness"] = FM.sharpness(u8, boxes["face"])
    m["mean_rgb"] = (small.mean(axis=(0, 2, 3)) * 255.0).tolist()
    return m


def distinctness(smalls: dict, masks) -> dict:
    """Pairwise mean |difference| (0-255, expression boxes, late half) between the emotions' videos."""
    keys = list(smalls)
    mat = {a: {} for a in keys}
    worst = None
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            n = min(len(smalls[a]), len(smalls[b]))
            d = np.abs(smalls[a][n // 2:n] - smalls[b][n // 2:n]).mean(1) * 255.0
            v = float(d[:, masks["expr"]].mean()) if d.size else float("nan")
            mat[a][b] = mat[b][a] = v
            if isfin(v) and (worst is None or v < worst[2]):
                worst = (a, b, v)
    return {"matrix": mat, "min_pair": list(worst) if worst else None}


def pair_metrics(sa, sb) -> dict:
    """A-vs-B on the SAME input: mean |difference| (0-255), PSNR (dB) and the mean RGB shift B - A (0-255)."""
    n = int(min(len(sa), len(sb)))
    if n == 0:
        return {"frames": 0, "diff": float("nan"), "psnr": float("nan"), "tone_shift": [float("nan")] * 3}
    a, b = sa[:n], sb[:n]
    mse = float(((a - b) ** 2).mean())
    return {"frames": n, "diff": float(np.abs(a - b).mean() * 255.0), "psnr": float(10.0 * np.log10(1.0 / max(mse, 1e-12))),
            "tone_shift": ((b.mean(axis=(0, 2, 3)) - a.mean(axis=(0, 2, 3))) * 255.0).tolist()}


def analyze_variant(frames: dict, pcm16, ref, th, masks, boxes, finite=None, extractor=None, box_px=None, size: int = SMALL,
                    regions=None, distinct_keys=None):
    """frames {key: uint8 [F,T,T,3]} -> ({key: metrics}, {key: small frames}, distinctness). `ref` = uint8 reference render or None."""
    ref_small = FM.downsample_rgb(ref, size) if ref is not None else None
    res, smalls = {}, {}
    for key, u8 in frames.items():
        sm = FM.downsample_rgb(u8, size)
        smalls[key] = sm
        m = video_metrics(u8, sm, pcm16, masks, boxes, th, (finite or {}).get(key, True))
        m["visibility"] = region_change(sm, ref_small, masks, regions) if ref_small is not None else None
        if extractor is not None and box_px is not None:
            try:
                m["landmarks"] = landmark_metrics(u8, pcm16, extractor, box_px, th["landmark_conf_min"])
            except Exception as e:                                 # noqa: BLE001  (a measurement must never kill the run)
                m["landmarks"] = {"error": f"{type(e).__name__}: {e}"}
        m["primary_lipsync"] = lip_primary(m)
        res[key] = m
    dk = [k for k in (distinct_keys if distinct_keys is not None else smalls) if k in smalls]
    return res, smalls, (distinctness({k: smalls[k] for k in dict.fromkeys(dk)}, masks) if len(set(dk)) > 1 else None)


def analyze_clip(a_frames: dict, b_frames: dict, pairs: list, pcm16, th: dict, *, a_ref=None, b_ref=None, a_finite=None,
                 b_finite=None, extractor=None, box_px=None, regions=None, face_box=None) -> dict:
    """pairs = [(emotion, a_key, b_key)] -> {"A": {key: m}, "B": {key: m}, "pairs": {emotion: {...}}, "distinct": {"A", "B"}}.
    a_ref / b_ref: the reference render (uint8) each side's visibility is measured against."""
    regions = dict(REGIONS if regions is None else regions)
    face_box = FACE_BOX if face_box is None else face_box
    boxes = {**regions, "face": face_box}
    masks = build_masks(SMALL, regions, face_box)
    # distinctness is judged between the compared videos only (one per emotion), never against a helper reference render
    A, sA, dA = analyze_variant(a_frames, pcm16, a_ref, th, masks, boxes, a_finite, extractor, box_px, regions=regions,
                                distinct_keys=[ka for _, ka, _kb in pairs])
    B, sB, dB = analyze_variant(b_frames, pcm16, b_ref, th, masks, boxes, b_finite, extractor, box_px, regions=regions,
                                distinct_keys=[kb for _, _ka, kb in pairs])
    pr = {}
    for emo, ka, kb in pairs:
        if ka in sA and kb in sB:
            pr[emo] = {"a_key": ka, "b_key": kb, **pair_metrics(sA[ka], sB[kb])}
    return {"A": A, "B": B, "pairs": pr, "distinct": {"A": dA, "B": dB}}

