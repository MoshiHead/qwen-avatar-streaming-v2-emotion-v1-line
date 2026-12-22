"""Facial-landmark lip-sync, facial-stability and frame-quality metrics for the F0b gain sweep. READ-ONLY measurement.

Why landmarks: the F0 proxy (darkening of a fixed mouth box against speech loudness) cannot tell a mouth that opens
from a shadow that moves. The 68-point iBUG landmarks (face-alignment, already a dependency of this repo: 05a uses it
for the loss masks) give the lip geometry directly:

    opening   mean distance of the three inner-lip pairs (61,67) (62,66) (63,65), divided by the clip's median
              inter-ocular distance (outer eye corners 36, 45)  ->  invariant to translation, rotation and scale
    width     distance of the mouth corners (48, 54), same normalisation
    EAR       eye aspect ratio (blinks), brow height (expression activity)
    head      centroid of the rigid points (nose ridge/tip, eye corners): speech does not move them, so their
              jitter / drift is facial INSTABILITY

Conventions are those of qwen_avatar.lipsync_metrics: 25 fps, lag > 0 = the mouth is LATE relative to the audio.
Pure numpy except LandmarkExtractor (face_alignment, imported lazily) and the cv2 sharpness measure.
Landmark detection is a proxy too (it can be fooled by a garbled face): its heat-map confidence is reported next to
every number so a bad render shows up as low confidence instead of as a believable curve.
"""
from __future__ import annotations

import numpy as np

from qwen_avatar import lipsync_metrics as LM

FPS = LM.FPS
INNER_PAIRS = ((61, 67), (62, 66), (63, 65))
MOUTH_CORNERS = (48, 54)
OUTER_EYE = (36, 45)
RIGID = (27, 28, 29, 30, 33, 36, 39, 42, 45)
BROWS = tuple(range(17, 27))
EYE_PTS = tuple(range(36, 48))
MOUTH_PTS = tuple(range(48, 68))
SPEECH_HI, SILENCE_LO = 0.15, 0.05            # fractions of the clip's p95 loudness: speech / silence frames


def _lm(lm) -> np.ndarray:
    a = np.asarray(lm, np.float64)
    if a.ndim != 3 or a.shape[1] < 68 or a.shape[2] < 2:
        raise ValueError(f"landmarks must be [N,68,2], got {a.shape}")
    return a[:, :68, :2]


def face_scale(lm) -> float:
    """Median inter-ocular distance (px) over the clip: ONE fixed normaliser, so a jittery per-frame value cannot
    leak into the opening signal."""
    a = _lm(lm)
    d = np.linalg.norm(a[:, OUTER_EYE[1]] - a[:, OUTER_EYE[0]], axis=-1)
    s = float(np.nanmedian(d))
    if not np.isfinite(s) or s <= 1e-6:
        raise ValueError("degenerate face scale (eye corners coincide)")
    return s


def mouth_opening(lm, scale: float | None = None) -> np.ndarray:
    a = _lm(lm)
    s = scale or face_scale(a)
    return np.mean([np.linalg.norm(a[:, i] - a[:, j], axis=-1) for i, j in INNER_PAIRS], axis=0) / s


def mouth_width(lm, scale: float | None = None) -> np.ndarray:
    a = _lm(lm)
    s = scale or face_scale(a)
    return np.linalg.norm(a[:, MOUTH_CORNERS[1]] - a[:, MOUTH_CORNERS[0]], axis=-1) / s


def eye_aspect(lm) -> np.ndarray:
    """Mean eye aspect ratio of both eyes [N]: ~0.3 open, towards 0 closed."""
    a = _lm(lm)

    def one(o):
        v = np.linalg.norm(a[:, o + 1] - a[:, o + 5], axis=-1) + np.linalg.norm(a[:, o + 2] - a[:, o + 4], axis=-1)
        return v / (2.0 * np.maximum(np.linalg.norm(a[:, o + 3] - a[:, o], axis=-1), 1e-6))
    return 0.5 * (one(36) + one(42))


def brow_height(lm, scale: float | None = None) -> np.ndarray:
    """Mean vertical distance eyes - brows in inter-ocular units [N] (larger = brows raised)."""
    a = _lm(lm)
    s = scale or face_scale(a)
    return (a[:, list(EYE_PTS), 1].mean(1) - a[:, list(BROWS), 1].mean(1)) / s


def blink_rate(ear, fps: int = FPS, rel: float = 0.6, min_len: int = 2, max_len: int = 10) -> float:
    """Blinks per minute: runs of 2..10 frames with EAR below 60 % of the clip's median EAR."""
    e = np.asarray(ear, np.float64)
    if e.size < 10 or not np.isfinite(e).all():
        return float("nan")
    low = e < rel * np.median(e)
    n, i = 0, 0
    while i < low.size:
        if low[i]:
            j = i
            while j < low.size and low[j]:
                j += 1
            n += int(min_len <= j - i <= max_len)
            i = j
        else:
            i += 1
    return float(n * 60.0 * fps / e.size)


def speech_masks(env, hi: float = SPEECH_HI, lo: float = SILENCE_LO, smooth: int = 3):
    """(speech, silence) boolean masks of the audio envelope; thresholds are fractions of the clip's p95 loudness, so
    they do not depend on the recording level. Frames between the two thresholds belong to neither."""
    e = LM.moving_mean(np.asarray(env, np.float64), smooth)
    ref = float(np.percentile(e, 95)) if e.size else 0.0
    if ref <= 1e-9:
        z = np.zeros(e.shape, bool)
        return z, z.copy()
    return e >= hi * ref, e <= lo * ref


def articulation_report(open_sig, env, max_lag: int = 8, hp_win: int = 25) -> dict:
    """How the mouth opening relates to the speech: correlation (raw / high-passed) + lag, the size of the movement and
    how well speech frames are told from silent ones (d' = difference of the means over the pooled spread)."""
    s = np.asarray(open_sig, np.float64)
    env = np.asarray(env, np.float64)[: s.size]
    rep = LM.lipsync_report(s, env, max_lag, hp_win)
    sp, si = speech_masks(env)
    sp, si = sp[: s.size], si[: s.size]
    ok_sp, ok_si = int(sp.sum()) >= 5, int(si.sum()) >= 5
    sp_m = float(s[sp].mean()) if ok_sp else float("nan")
    si_m = float(s[si].mean()) if ok_si else float("nan")
    dprime = float("nan")
    if ok_sp and ok_si:
        pooled = float(np.sqrt(0.5 * (s[sp].var() + s[si].var())))
        dprime = (sp_m - si_m) / max(pooled, 1e-6)
    p05, p95 = (float(np.percentile(s, 5)), float(np.percentile(s, 95))) if s.size else (float("nan"),) * 2
    return {"corr": rep, "open_mean": float(s.mean()) if s.size else float("nan"), "open_p05": p05, "open_p95": p95,
            "open_range": p95 - p05, "open_std": float(s.std()) if s.size else float("nan"),
            "speech_open": sp_m, "silence_open": si_m, "dprime": dprime,
            "n_speech": int(sp.sum()), "n_silence": int(si.sum())}


def head_stability(lm, scale: float | None = None, hp_win: int = 25) -> dict:
    """Rigid-point centroid in inter-ocular units: jitter = RMS of its frame-to-frame change (speech must not shake the
    head), wobble = RMS of its high-passed track, drift = peak-to-peak of the slow part. Also the same for the whole
    face outline (jaw 0-16) so a face that 'breathes' with the mouth is visible."""
    a = _lm(lm)
    s = scale or face_scale(a)
    c = a[:, list(RIGID), :].mean(1) / s                                  # [N,2]
    jaw = a[:, 0:17, :].mean(1) / s
    out = {}
    for name, tr in (("head", c), ("jaw", jaw)):
        d = np.diff(tr, axis=0)
        hp = np.stack([LM.highpass(tr[:, k], hp_win) for k in range(2)], 1)
        slow = tr - hp
        out[f"{name}_jitter"] = float(np.sqrt((d ** 2).sum(1).mean())) if len(d) else float("nan")
        out[f"{name}_wobble"] = float(np.sqrt((hp ** 2).sum(1).mean())) if len(hp) else float("nan")
        out[f"{name}_drift"] = float(np.linalg.norm(np.ptp(slow, axis=0))) if len(slow) else float("nan")
    return out



# ---------------------------------------------------------------- frame quality (no reference image needed)

def downsample_rgb(frames, size: int = 128) -> np.ndarray:
    """uint8 [N,H,W,3] -> float32 [N,3,size,size] in 0..1 (area-averaged): the memory-light copy the temporal
    statistics run on."""
    import cv2
    fr = np.asarray(frames)
    out = np.empty((fr.shape[0], 3, size, size), np.float32)
    for i in range(fr.shape[0]):
        out[i] = cv2.resize(fr[i], (size, size), interpolation=cv2.INTER_AREA).transpose(2, 0, 1) / 255.0
    return out


def sharpness(frames, box_frac) -> dict:
    """Variance of the Laplacian (a standard focus measure) of the luminance inside `box_frac` = (x0,y0,x1,y1) as
    fractions of the frame: the mean over frames and the 5th percentile (the blurriest frames)."""
    import cv2
    fr = np.asarray(frames)
    H = fr.shape[1]
    x0, y0, x1, y1 = box_frac
    ys, ye, xs, xe = int(round(y0 * H)), int(round(y1 * H)), int(round(x0 * H)), int(round(x1 * H))
    v = np.asarray([float(cv2.Laplacian(cv2.cvtColor(np.ascontiguousarray(f[ys:ye, xs:xe]), cv2.COLOR_RGB2GRAY),
                                        cv2.CV_64F).var()) for f in fr])
    if not v.size:
        return {"mean": float("nan"), "p05": float("nan")}
    return {"mean": float(v.mean()), "p05": float(np.percentile(v, 5))}


def temporal_abs(frames_small, mask) -> dict:
    """Frame-to-frame behaviour of float frames [N,3,h,w] (0..1) over the boolean pixel `mask` [h,w], in 0..1 units:
    energy = RMS of the change, spike = p95 over time of the mean |change| (the same definition as
    renderer_gate.temporal_stats), jerk = RMS of the 2nd difference (flicker). Ratios against a reference render are
    formed by the caller, so a clip without a reference still has absolute numbers."""
    s = np.asarray(frames_small, np.float32)[:, :, mask]
    if s.shape[0] < 3 or s.shape[2] == 0:
        return {"energy": float("nan"), "spike": float("nan"), "jerk": float("nan")}
    d1, d2 = np.diff(s, axis=0), np.diff(s, 2, axis=0)
    return {"energy": float(np.sqrt((d1.astype(np.float64) ** 2).mean())),
            "spike": float(np.percentile(np.abs(d1).mean(axis=(1, 2)), 95)),
            "jerk": float(np.sqrt((d2.astype(np.float64) ** 2).mean()))}


def box_mask(size: int, box_frac) -> np.ndarray:
    x0, y0, x1, y1 = box_frac
    m = np.zeros((size, size), bool)
    m[int(round(y0 * size)):int(round(y1 * size)), int(round(x0 * size)):int(round(x1 * size))] = True
    return m


def motion_range_violation(motion, lo, hi) -> float:
    """Fraction of (frame, dimension) values of a motion [.., 32] outside [lo, hi] (the real motion's range)."""
    m = np.asarray(motion, np.float64).reshape(-1, 32)
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    return float(((m < lo) | (m > hi)).mean()) if m.size else float("nan")


# ---------------------------------------------------------------- landmark extraction (face-alignment, lazy)

class LandmarkExtractor:
    """68-point 2D landmarks with the repository's own dependency (face_alignment, FAN-2D + S3FD).

    The face box is found ONCE on a reference image and reused for every frame (the avatar's face stays in place), so
    only the landmark network runs per frame. A frame whose heat-map confidence is low is re-detected."""

    def __init__(self, device="cpu", low_conf: float = 0.55):
        import face_alignment
        lt = getattr(face_alignment.LandmarksType, "TWO_D", None) or face_alignment.LandmarksType._2D
        self.fa = face_alignment.FaceAlignment(lt, device=str(device), flip_input=False)
        self.low_conf = float(low_conf)
        self.box = None

    def detect_box(self, img_rgb) -> np.ndarray:
        """-> [x1,y1,x2,y2] of the most confident face of an RGB uint8 image (RuntimeError if none)."""
        det = self.fa.face_detector.detect_from_image(np.ascontiguousarray(img_rgb).copy())
        if det is None or len(det) == 0:
            raise RuntimeError("no face found in the reference image: pass FACE_BOX or check the avatar image")
        best = max(det, key=lambda d: float(d[4]) if len(d) > 4 else 1.0)
        self.box = np.asarray(best[:4], np.float64)
        return self.box

    def _one(self, f, box):
        res = self.fa.get_landmarks_from_image(f, detected_faces=[box], return_landmark_score=True)
        return np.asarray(res[0][0], np.float64)[:68, :2], float(np.mean(np.asarray(res[1][0])))

    def frames(self, frames_rgb, box=None):
        """uint8 [N,H,W,3] -> (landmarks [N,68,2] px, confidence [N], number of frames that needed a re-detection)."""
        box = self.box if box is None else np.asarray(box, np.float64)
        if box is None:
            raise RuntimeError("call detect_box(reference) first or pass box=")
        lms, conf, redo = [], [], 0
        for f in frames_rgb:
            f = np.ascontiguousarray(f)
            lm, sc = self._one(f, box)
            if sc < self.low_conf:                                   # the face moved out of the box: look again
                det = self.fa.face_detector.detect_from_image(f.copy())
                if det is not None and len(det) > 0:
                    b = np.asarray(max(det, key=lambda d: float(d[4]))[:4], np.float64)
                    lm2, sc2 = self._one(f, b)
                    if sc2 > sc:
                        lm, sc, redo = lm2, sc2, redo + 1
            lms.append(lm)
            conf.append(sc)
        return np.stack(lms), np.asarray(conf), redo

