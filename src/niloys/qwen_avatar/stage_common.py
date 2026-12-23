"""Shared definitions of the automatic stage tests of notebooks 05a / 05b / 05c (torch-free).

    stage_common.py       this file: stage descriptions, measurement boxes, thresholds, small helpers
    stage_analysis.py     pixel-level metrics of the rendered videos (numpy + cv2)
    stage_issues.py       issue detection: severity, evidence, possible causes, recommended fixes
    stage_report.py       the structured test_analysis.md
    stage_test_videos.py  generation (the existing adapter / emotion / renderer code) + orchestration + CLI

Every stage compares a BASELINE (A) with the TRAINED model (B) on the SAME test audio:

    05a  A = original full IMTRenderer            B = stage A fine-tuned full renderer      identical motion
    05b  A = original adapter (no emotion)        B = trained emotion adapter, 6 emotions   identical audio and renderer
    05c  A = previous renderer (B1)               B = final narrow renderer (B2)            identical motion, 6 emotions
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

EMOTION_ORDER = ["neutral", "happy", "sad", "angry", "surprise", "disgust"]
SEVERITIES = ("critical", "high", "medium", "low", "info")
SEV_RANK = {s: i for i, s in enumerate(SEVERITIES)}
SMALL = 128                                  # the temporal statistics run on 128 px copies of the frames

# Fractions (x0, y0, x1, y1) of the 512 px avatar frame, measured for THIS avatar's framing (the mouth box is
# diagnose_renderers.MOUTH_BOX, the eye box is the teacher's blink ellipse area). Override with --regions / --face_box.
FACE_BOX = (0.15, 0.10, 0.85, 0.90)
REGIONS = {"brows": (0.22, 0.22, 0.78, 0.34), "eyes": (0.22, 0.34, 0.78, 0.475), "mouth": (0.34, 0.535, 0.645, 0.74)}

STAGES = {
    "05a": {
        "title": "Stage A: full IMTRenderer fine-tune (05a)",
        "a_label": "ORIGINAL full renderer (weights/renderer.ckpt)",
        "b_label": "FINE-TUNED full renderer (stage A)",
        "slug": "original_vs_finetuned", "a_has_emotions": True, "neutral_psnr_min": 20.0,
        "a_tag": "ORIGINAL", "b_tag": "FINE-TUNED (stage A)",
        "what": "Same test audio -> the existing adapter once -> identical talking motion, plus each emotion's data-driven expression "
                "offset eased in like the live engine -> drawn by the original and by the fine-tuned FULL renderer. Every visible "
                "difference comes from the renderer weights alone.",
        "expect": "The fine-tuned renderer should draw the expressions at least as visibly as the original, keep the mouth moving with "
                  "the speech and add no flicker, blur or colour drift.",
        "files": ["src/imtalker/renderer/train_renderer_avatar.py (stage A training: losses, masks, lr, EMA)",
                  "src/niloys/qwen_avatar/renderer_teacher_check.py (stage A gate)",
                  "tools/dev/nbparts/nb05a_stage_a.py and nb05a.py (A1-A5 cells, STAGE_A_* settings)"],
    },
    "05b": {
        "title": "Emotion LoRA (05b)",
        "a_label": "ORIGINAL adapter (no emotion)",
        "b_label": "TRAINED emotion adapter",
        "slug": "original_adapter_vs_trained_adapter", "a_has_emotions": False, "neutral_psnr_min": 25.0,
        "a_tag": "ORIGINAL adapter", "b_tag": "TRAINED adapter",
        "what": "Same test audio -> Mimi features -> the original adapter (null row) and the trained emotion adapter (each of the six "
                "emotions at the pack's default guidance / offset) through the exact runtime path (emotion_preview.motions_for_feats), "
                "all drawn by the SAME renderer (the gated B1 renderer).",
        "expect": "Each non-neutral emotion should be clearly visible against the original adapter, the neutral row should stay close to "
                  "it, and lip-sync / smoothness must not degrade.",
        "files": ["src/niloys/qwen_avatar/train_emotion.py (LoRA training, losses, evaluation)",
                  "src/niloys/qwen_avatar/emotion.py (conditioner, guidance, offsets, runtime step)",
                  "src/niloys/qwen_avatar/reselect_emotion.py, diagnose_emotion.py, test_emotion.py (pack selection / stability)",
                  "tools/dev/nbparts/nb05b_cfg.py (LoRA settings)"],
    },
    "05c": {
        "title": "Final narrow renderer (05c)",
        "a_label": "PREVIOUS renderer (B1, renderer_early.pt)",
        "b_label": "FINAL narrow renderer (B2, renderer_emotion_final.pt)",
        "slug": "previous_vs_final", "a_has_emotions": True, "neutral_psnr_min": 28.0,
        "a_tag": "PREVIOUS (B1)", "b_tag": "FINAL (B2)",
        "what": "Same test audio -> the trained (tuned) emotion pack -> identical motion for all six emotions (exact runtime path) drawn by "
                "the previous renderer and by the final one. Visibility is measured against each renderer's own render of the original "
                "adapter on the same audio.",
        "expect": "The final renderer should show the expressions at least as clearly as B1, with equal or smoother motion, and keep "
                  "neutral talking quality and lip-sync.",
        "files": ["src/niloys/qwen_avatar/train_emotion_renderer.py (--stage final: bank, losses, gate, range guard)",
                  "src/niloys/qwen_avatar/renderer_gate.py (gate metrics / thresholds)",
                  "src/niloys/qwen_avatar/renderer_videos.py (video gate against the teacher)",
                  "tools/dev/nbparts/nb05c_cfg.py and nb05c_b2.py (B2_* settings)"],
    },
}


def default_thresholds(stage: str = "05a") -> dict:
    """Heuristics (written into every report so a reader can see what a finding rests on)."""
    return {
        "vis_min": 2.0,                # expression visible: mean |change| (0-255) over brows / eyes / mouth (= renderer_gate vis_min)
        "vis_rel_min": 0.80,           # trained visibility must stay >= 80 % of the baseline's
        "vis_gain_rel": 1.20,          # ... and >= 120 % (and +0.5) to count as an improvement
        "blank_std": 2.0,              # frame std (0-255) below this = no contrast = blank
        "blank_frac_high": 0.05,
        "frozen_diff": 0.02,           # mean |frame t+1 - frame t| (0-255) below this = identical frames
        "frozen_run_medium": 10, "frozen_run_high": 50, "dup_fraction": 0.30,
        "pop_ratio": 2.0, "pop_abs": 1.0, "pop_med_k": 3.0, "spike_extra": 3,   # a pop: differs from both neighbours, which resemble each other
        "jerk_ratio_max": 1.5, "jerk_ratio_high": 2.0, "spike_ratio_max": 1.5, "roughness_abs": 1.6,
        "lip_drop_medium": 0.10, "lip_drop_high": 0.20, "lip_weak": 0.20, "lag_frames": 2.0, "lip_gain": 0.05,
        "energy_min": 0.80, "energy_max": 1.25, "face_dead": 1e-4,
        "sharp_min": 0.70, "tone_max": 4.0,
        "distinct_min": 1.0, "identical_diff": 0.30, "landmark_conf_min": 0.60,
        "neutral_psnr_min": float(STAGES.get(stage, STAGES["05a"])["neutral_psnr_min"]),
    }


def fnum(x, nd: int = 2) -> str:
    if x is None:
        return "n/a"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "n/a" if not math.isfinite(v) else f"{v:.{nd}f}"


def isfin(x) -> bool:
    return x is not None and isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(float(x))


def nanmean(xs) -> float:
    xs = [float(x) for x in xs if isfin(x)]
    return float(np.mean(xs)) if xs else float("nan")


def longest_run(mask) -> int:
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return int(best)


def clean(o):
    """json-safe copy: NaN / inf -> None, numpy scalars / arrays / Paths -> python."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return o


def parse_boxes(text: str) -> dict:
    """'brows=0.2,0.2,0.8,0.3;eyes=...' -> {name: (x0,y0,x1,y1)}; '' -> {}. ValueError on a malformed box."""
    out = {}
    for part in [p for p in str(text or "").split(";") if p.strip()]:
        name, _, val = part.partition("=")
        v = tuple(float(x) for x in val.split(","))
        if not name.strip() or len(v) != 4 or not (0 <= v[0] < v[2] <= 1 and 0 <= v[1] < v[3] <= 1):
            raise ValueError(f"bad box {part!r}: use name=x0,y0,x1,y1 with 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
        out[name.strip()] = v
    return out
