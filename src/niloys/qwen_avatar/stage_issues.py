"""Comparison rows, improved / regressed verdicts and issue detection for the stage tests (numpy only, unit-tested on CPU).

Input = the dict returned by stage_analysis.analyze_clip for every test clip:
    {"A": {key: metrics}, "B": {key: metrics}, "pairs": {emotion: {a_key, b_key, diff, psnr, tone_shift}}, "distinct": {...}}
A = baseline, B = trained model. Every issue carries a severity, its evidence (value / limit), possible causes and fixes
(the advice itself lives in stage_kb.KB).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_NILOYS = Path(__file__).resolve().parent.parent
if str(_NILOYS) not in sys.path:
    sys.path.insert(0, str(_NILOYS))

from qwen_avatar.stage_common import EMOTION_ORDER, REGIONS, SEV_RANK, STAGES, fnum, isfin, nanmean   # noqa: E402
from qwen_avatar.stage_kb import KB                                                                     # noqa: E402

_ROW_KEYS = ("visA", "visB", "lipA", "lipB", "lagA", "lagB", "enA", "enB", "roughA", "roughB", "jerkA", "jerkB", "spikeA",
             "spikeB", "nspA", "nspB", "sharpA", "sharpB", "psnr", "diff", "tone")


def emotion_rows(analysis: dict) -> list:
    """One row per emotion: baseline (A) / trained (B) values, mean over the test clips."""
    emos = []
    for c in analysis.values():
        for e in c["pairs"]:
            if e not in emos:
                emos.append(e)
    emos.sort(key=lambda e: EMOTION_ORDER.index(e) if e in EMOTION_ORDER else 99)
    rows = []
    for e in emos:
        vals = {k: [] for k in _ROW_KEYS}
        regB = {r: [] for r in REGIONS}
        for c in analysis.values():
            p = c["pairs"].get(e)
            if not p:
                continue
            a, b = c["A"][p["a_key"]], c["B"][p["b_key"]]
            if a.get("visibility"):
                vals["visA"].append(a["visibility"]["overall"])
            if b.get("visibility"):
                vals["visB"].append(b["visibility"]["overall"])
                for r in b["visibility"]:
                    if r in regB:
                        regB[r].append(b["visibility"][r]["late"])
            for tag, m in (("A", a), ("B", b)):
                vals["lip" + tag].append(m["primary_lipsync"]["corr"])
                vals["lag" + tag].append(m["primary_lipsync"]["lag_frames"])
                vals["en" + tag].append(m["face"]["energy"])
                vals["rough" + tag].append(m["face"]["roughness"])
                vals["jerk" + tag].append(m["face"]["jerk"])
                vals["spike" + tag].append(m["face"]["spike"])
                vals["nsp" + tag].append(m["spikes"])
                vals["sharp" + tag].append(m["sharpness"]["mean"])
            vals["psnr"].append(p["psnr"])
            vals["diff"].append(p["diff"])
            ts = p["tone_shift"]
            vals["tone"].append(float(np.max(np.abs(ts))) if ts and all(isfin(x) for x in ts) else float("nan"))
        row = {k: nanmean(v) for k, v in vals.items()}
        row["emotion"] = e
        row["regB"] = {k: nanmean(v) for k, v in regB.items()}
        rows.append(row)
    return rows


def classify(row: dict, th: dict, stage: str) -> dict:
    """improved / regressed / same / changed / n/a per dimension (baseline A -> trained B)."""
    st = STAGES[stage]
    out = {}
    if row["emotion"] == "neutral":
        out["visibility"] = "n/a"
    elif not st["a_has_emotions"]:
        out["visibility"] = "improved" if isfin(row["visB"]) and row["visB"] >= th["vis_min"] else "regressed"
    elif isfin(row["visA"]) and isfin(row["visB"]):
        if row["visB"] >= max(th["vis_min"], row["visA"] * th["vis_gain_rel"]) and row["visB"] - row["visA"] >= 0.5:
            out["visibility"] = "improved"
        elif row["visB"] < row["visA"] * th["vis_rel_min"] and row["visA"] - row["visB"] >= 0.5:
            out["visibility"] = "regressed"
        else:
            out["visibility"] = "same"
    else:
        out["visibility"] = "n/a"
    d = row["lipB"] - row["lipA"] if isfin(row["lipA"]) and isfin(row["lipB"]) else float("nan")
    out["lip_sync"] = ("n/a" if not isfin(d) else "improved" if d >= th["lip_gain"] else "regressed" if d <= -th["lip_gain"] else "same")
    q = row["enB"] / row["enA"] if isfin(row["enA"]) and row["enA"] > 1e-9 and isfin(row["enB"]) else float("nan")
    out["movement"] = "n/a" if not isfin(q) else ("same" if th["energy_min"] <= q <= th["energy_max"] else "changed")
    dj = row["roughB"] - row["roughA"] if isfin(row["roughA"]) and isfin(row["roughB"]) else float("nan")
    out["smoothness"] = ("n/a" if not isfin(dj) else "improved" if dj <= -0.10 else "regressed" if dj >= 0.10 else "same")
    return out


def _issue(stage: str, code: str, severity=None, *, clip=None, emotion=None, value=None, limit=None, detail="", video=None) -> dict:
    title, sev0, causes, fixes = KB[code]
    return {"code": code, "severity": severity or sev0, "title": title, "clip": clip, "emotion": emotion, "value": value,
            "limit": limit, "detail": detail, "video": video, "causes": list(causes), "fixes": list(fixes), "stage": stage}


def _health_issues(add, m: dict, tag: str, th: dict, ev: dict) -> None:
    """Problems of ONE video on its own (blank / frozen / noisy / dead). tag = 'trained' | 'baseline'."""
    if not m["finite"]:
        add("NONFINITE", detail=f"the {tag} render contains non-finite values", **ev)
    if m["blank_fraction"] >= 1.0 - 1e-9:
        add("BLANK", "critical", value=m["blank_frames"], limit=f"frame std >= {th['blank_std']}",
            detail=f"every frame of the {tag} video is blank", **ev)
    elif m["blank_frames"] > 0:
        add("BLANK", "high" if m["blank_fraction"] >= th["blank_frac_high"] else "medium", value=m["blank_frames"],
            limit=f"frame std >= {th['blank_std']}", detail=f"{m['blank_frames']} / {m['frames']} {tag} frames have no contrast", **ev)
    if m["frozen_fraction"] >= 0.98 and m["frames"] > 10:
        add("FROZEN", "high", value=fnum(m["frozen_fraction"]), limit=f"mean frame change > {th['frozen_diff']}",
            detail=f"the {tag} video is frozen (identical frames)", **ev)
    elif m["longest_frozen_run"] >= th["frozen_run_medium"]:
        add("FROZEN", "high" if m["longest_frozen_run"] >= th["frozen_run_high"] else "medium", value=m["longest_frozen_run"],
            limit=f"< {th['frozen_run_medium']} identical frames in a row",
            detail=f"the {tag} video has a run of {m['longest_frozen_run']} identical frames", **ev)
    elif m["frozen_fraction"] >= th["dup_fraction"]:
        add("DUP", value=fnum(m["frozen_fraction"]), limit=f"< {th['dup_fraction']}",
            detail=f"{m['frozen_fraction']:.0%} of the {tag} frame pairs are identical", **ev)
    if isfin(m["face"]["energy"]) and m["face"]["energy"] < th["face_dead"] and m["frames"] > 10:
        add("FACE_DEAD", value=f"{m['face']['energy']:.2e}", limit=f">= {th['face_dead']:.0e}",
            detail=f"the face box of the {tag} video does not change", **ev)
    if isfin(m["face"]["roughness"]) and m["face"]["roughness"] >= th["roughness_abs"]:
        add("FLICKER_ABS", value=fnum(m["face"]["roughness"]), limit=f"< {th['roughness_abs']}",
            detail=f"{tag} face roughness {m['face']['roughness']:.2f} (white noise = 1.73)", **ev)
    if m["lipsync"]["audio_alive"] and m["primary_lipsync"]["motionless"]:
        add("LIP_MOTIONLESS", value="no mouth variance", limit="mouth moves with the speech",
            detail=f"the mouth of the {tag} video does not move ({m['primary_lipsync']['source']})", **ev)


def _ratio(a, b) -> float:
    return b / a if isfin(a) and isfin(b) and a > 1e-9 else float("nan")



def _compare_issues(add, a: dict, b: dict, emo: str, th: dict, ev: dict) -> None:
    """Trained (b) against baseline (a) for the SAME input."""
    r = _ratio(a["face"]["jerk"], b["face"]["jerk"])
    if isfin(r) and r >= th["jerk_ratio_max"]:
        add("FLICKER_REG", "high" if r >= th["jerk_ratio_high"] else "medium", value=fnum(r), limit=f"<= {th['jerk_ratio_max']}",
            detail=f"face second-difference RMS: trained / baseline = {r:.2f}", **ev)
    r = _ratio(a["face"]["spike"], b["face"]["spike"])
    if isfin(r) and r >= th["spike_ratio_max"]:
        add("FLICKER_REG", "medium", value=fnum(r), limit=f"<= {th['spike_ratio_max']}",
            detail=f"p95 frame-to-frame change: trained / baseline = {r:.2f}", **ev)
    if b["spikes"] >= a["spikes"] + th["spike_extra"]:
        add("SPIKES", value=b["spikes"], limit=f"baseline has {a['spikes']}",
            detail=f"{b['spikes']} jump frames in the trained video (frames {b['spike_frames']}); baseline {a['spikes']}", **ev)
    la, lb = a["primary_lipsync"], b["primary_lipsync"]
    if isfin(la["corr"]) and isfin(lb["corr"]) and not lb["motionless"]:
        drop = la["corr"] - lb["corr"]
        if drop >= th["lip_drop_medium"]:
            add("LIP_REG", "high" if drop >= th["lip_drop_high"] else "medium", value=fnum(lb["corr"]),
                limit=f">= {la['corr'] - th['lip_drop_medium']:.2f} (baseline {la['corr']:.2f})",
                detail=f"articulation correlation {la['corr']:.2f} -> {lb['corr']:.2f} ({lb['source']})", **ev)
    if isfin(lb["corr"]) and lb["corr"] < th["lip_weak"] and not lb["motionless"] and b["lipsync"]["audio_alive"]:
        add("LIP_WEAK", value=fnum(lb["corr"]), limit=f">= {th['lip_weak']}",
            detail=f"articulation correlation {lb['corr']:.2f} (baseline {fnum(la['corr'])})", **ev)
    if (abs(lb["lag_frames"]) >= th["lag_frames"] and isfin(lb["corr"]) and lb["corr"] >= th["lip_weak"]
            and abs(lb["lag_frames"] - la["lag_frames"]) >= th["lag_frames"] - 1):
        add("LIP_LAG", value=f"{lb['lag_frames']:+.0f} frames ({lb['lag_frames'] * 40:+.0f} ms)",
            limit=f"|lag| < {th['lag_frames']:.0f} frames (baseline {la['lag_frames']:+.0f})",
            detail="positive = the mouth is late relative to the audio", **ev)
    q = _ratio(a["face"]["energy"], b["face"]["energy"])
    if isfin(q) and q < th["energy_min"]:
        add("MOVE_DAMPED", value=fnum(q), limit=f">= {th['energy_min']}", detail=f"face energy trained / baseline = {q:.2f}", **ev)
    elif isfin(q) and q > th["energy_max"]:
        add("MOVE_AMPL", value=fnum(q), limit=f"<= {th['energy_max']}", detail=f"face energy trained / baseline = {q:.2f}", **ev)
    q = _ratio(a["sharpness"]["mean"], b["sharpness"]["mean"])
    if isfin(q) and q < th["sharp_min"]:
        add("SHARP", value=fnum(q), limit=f">= {th['sharp_min']}", detail=f"Laplacian variance of the face: trained / baseline = {q:.2f}", **ev)
    if emo != "neutral" and b.get("visibility"):
        vb = b["visibility"]["overall"]
        va = a["visibility"]["overall"] if a.get("visibility") else float("nan")
        regs = ", ".join(f"{k} {b['visibility'][k]['late']:.2f}" for k in REGIONS if k in b["visibility"])
        if isfin(vb) and vb < th["vis_min"]:
            add("VIS_LOW", value=fnum(vb), limit=f">= {th['vis_min']}",
                detail=f"trained visibility {vb:.2f} / 255 (regions: {regs})" + (f"; baseline {va:.2f}" if isfin(va) else ""), **ev)
        elif isfin(va) and isfin(vb) and va >= th["vis_min"] and vb < va * th["vis_rel_min"]:
            add("VIS_REG", value=fnum(vb), limit=f">= {va * th['vis_rel_min']:.2f} (baseline {va:.2f})",
                detail=f"visibility {va:.2f} -> {vb:.2f} (regions trained: {regs})", **ev)



def detect_issues(stage: str, analysis: dict, th: dict, videos: dict | None = None, failures: list | None = None,
                  extra: list | None = None) -> list:
    """Every problem found, sorted by severity, each with evidence, possible causes and fixes.
    videos = {(clip, emotion): relative video path}; failures = [{clip, emotion, error}]; extra = ready-made issue dicts."""
    videos = videos or {}
    issues = list(extra or [])

    def add(code, severity=None, **kw):
        issues.append(_issue(stage, code, severity, **kw))

    for f in failures or []:
        add("GEN_FAILED", clip=f.get("clip"), emotion=f.get("emotion"), detail=str(f.get("error", ""))[:400])
    for clip, c in analysis.items():
        diffs = [p["diff"] for p in c["pairs"].values() if isfin(p["diff"])]
        if diffs and max(diffs) < th["identical_diff"]:
            add("IDENTICAL", clip=clip, value=round(max(diffs), 3), limit=f">= {th['identical_diff']}",
                detail=f"mean |A - B| over all {len(diffs)} compared videos is at most {max(diffs):.3f} / 255")
        seen_a = set()                                 # a baseline video shared by several pairs (05b) is checked once
        for emo, p in c["pairs"].items():
            a, b = c["A"][p["a_key"]], c["B"][p["b_key"]]
            ev = dict(clip=clip, emotion=emo, video=videos.get((clip, emo)))
            _health_issues(add, b, "trained", th, ev)
            if p["a_key"] not in seen_a:
                seen_a.add(p["a_key"])
                _health_issues(add, a, "baseline", th, dict(ev, emotion=p["a_key"]))
            _compare_issues(add, a, b, emo, th, ev)
        n = c["pairs"].get("original") or c["pairs"].get("neutral")
        if n:
            nk = "original" if c["pairs"].get("original") else "neutral"
            ev = dict(clip=clip, emotion=nk, video=videos.get((clip, nk)))
            ts = n["tone_shift"]
            tone = float(np.max(np.abs(ts))) if ts and all(isfin(x) for x in ts) else float("nan")
            if isfin(tone) and tone > th["tone_max"]:
                add("TONE", value=fnum(tone, 1), limit=f"<= {th['tone_max']}",
                    detail=f"mean RGB shift trained - baseline = {[round(x, 1) for x in ts]} (0-255)", **ev)
            if isfin(n["psnr"]) and n["psnr"] < th["neutral_psnr_min"]:
                add("NEUTRAL_DRIFT", value=fnum(n["psnr"], 1), limit=f">= {th['neutral_psnr_min']} dB",
                    detail=f"PSNR(baseline neutral, trained neutral) = {n['psnr']:.1f} dB", **ev)
        d = (c.get("distinct") or {}).get("B")
        if d and d.get("min_pair") and isfin(d["min_pair"][2]) and d["min_pair"][2] < th["distinct_min"]:
            e1, e2, v = d["min_pair"]
            add("DISTINCT", clip=clip, emotion=f"{e1} / {e2}", value=fnum(v), limit=f">= {th['distinct_min']}", video=videos.get((clip, e1)),
                detail=f"mean |difference| of the trained '{e1}' and '{e2}' videos in the face boxes = {v:.2f} / 255")
        for tag in ("A", "B"):
            for key, m in c[tag].items():
                lmk = m.get("landmarks")
                if lmk and (lmk.get("error") or not lmk.get("reliable")):
                    add("LANDMARKS", clip=clip, emotion=key, value="error" if lmk.get("error") else fnum(lmk.get("conf_mean")),
                        limit=f"confidence >= {th['landmark_conf_min']}", detail=lmk.get("error") or "low landmark confidence; proxy used")
                    break
    seen, out = set(), []
    for i in issues:                                              # exact duplicates (same code / place / evidence) once
        k = (i["code"], i["clip"], i["emotion"], i["detail"])
        if k not in seen:
            seen.add(k)
            out.append(i)
    out.sort(key=lambda i: (SEV_RANK[i["severity"]], i["code"], str(i["clip"]), str(i["emotion"])))
    for n, i in enumerate(out, 1):
        i["id"] = f"{stage.upper()}-{n:03d}"
    return out


def make_issue(stage: str, code: str, severity=None, **kw) -> dict:
    """Public builder for issues found outside the pixel analysis (e.g. a raw-motion range violation)."""
    return _issue(stage, code, severity, **kw)

