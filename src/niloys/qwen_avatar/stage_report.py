"""The structured Markdown report (test_analysis.md) of a stage test. Pure text generation (no torch, no numpy needed).

Section layout (fixed, so a later tool or Claude Code can navigate it):
    1 Summary   2 Test configuration   3 Results   4 Detected issues   5 Improvements / regressions
    6 Run log   7 Output files         8 Hand-off for debugging
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_NILOYS = Path(__file__).resolve().parent.parent
if str(_NILOYS) not in sys.path:
    sys.path.insert(0, str(_NILOYS))

from qwen_avatar.stage_common import (FACE_BOX, REGIONS, SEV_RANK, SEVERITIES, STAGES, clean, fnum, isfin)  # noqa: E402
from qwen_avatar.stage_issues import classify                                                              # noqa: E402

_MARK = {"improved": "improved", "regressed": "**REGRESSED**", "same": "same", "changed": "**changed**", "n/a": "n/a"}


def table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows]
    return "\n".join(out)


def new_report(stage: str, out_dir, config: dict, th: dict, command: str = "") -> dict:
    return {"stage": stage, "status": "RUNNING", "status_note": "", "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": 0.0,
            "out_dir": str(out_dir), "config": config, "thresholds": th, "regions": {k: list(v) for k, v in REGIONS.items()},
            "face_box": list(FACE_BOX), "clips": {}, "rows": [], "issues": [], "failures": [], "notes": [], "video_paths": {},
            "grids": [], "command": command, "traceback": ""}


def _delta(dim: str, r: dict) -> str:
    if dim == "visibility":
        return f"(A {fnum(r['visA'])} -> B {fnum(r['visB'])} / 255)"
    if dim == "lip_sync":
        return f"(articulation corr {fnum(r['lipA'])} -> {fnum(r['lipB'])})"
    if dim == "smoothness":
        return f"(roughness {fnum(r['roughA'])} -> {fnum(r['roughB'])}; lower = smoother)"
    q = r["enB"] / r["enA"] if isfin(r["enA"]) and r["enA"] > 1e-9 and isfin(r["enB"]) else None
    return f"(face energy x{fnum(q)})"


def _summary(rep, L) -> None:
    th, issues, rows = rep["thresholds"], rep["issues"], rep["rows"]
    counts = {s: sum(1 for i in issues if i["severity"] == s) for s in SEVERITIES}
    L.append("**Issues by severity:** " + ", ".join(f"{s} {counts[s]}" for s in SEVERITIES) + f" (total {len(issues)}).")
    L.append("")
    if rep["status"] in ("FAILED", "SKIPPED"):
        L += [f"**No comparison was produced ({rep['status']}).** See section 4 and the run log (section 6); nothing about the model "
              "quality can be concluded from this run.", ""]
    top = [i for i in issues if SEV_RANK[i["severity"]] <= SEV_RANK["high"]]
    if top:
        L += ["**Most important findings** (one line per problem type; the full evidence per video is in section 4):", ""]
        groups = {}
        for i in top:                                                        # already sorted most severe first
            groups.setdefault((i["code"], i["severity"]), []).append(i)
        for (_code, sev), g in groups.items():
            where = sorted({x["emotion"] for x in g if x["emotion"]})
            L.append(f"- **{sev.upper()}** {g[0]['title']} - {len(g)} case(s)" + (f" in: {', '.join(where)}" if where else "")
                     + f" (ids {g[0]['id']}" + (f" .. {g[-1]['id']}" if len(g) > 1 else "") + f"). Example: {g[0]['detail']}")
        L.append("")
    elif rep["status"] in ("COMPLETED", "PARTIAL"):
        L += ["No critical or high-severity issue was detected by the automatic checks.", ""]
    if rows:
        L += ["**Verdict per emotion (B = trained, A = baseline):**", ""]
        trs, imp, reg = [], 0, 0
        for r in rows:
            v = classify(r, th, rep["stage"])
            imp += sum(1 for x in v.values() if x == "improved")
            reg += sum(1 for x in v.values() if x == "regressed")
            trs.append([r["emotion"]] + [_MARK[v[k]] for k in ("visibility", "lip_sync", "movement", "smoothness")])
        L += [table(["emotion", "emotion visibility", "lip-sync", "facial movement", "smoothness / flicker"], trs), "",
              f"Improvements: {imp} | regressions: {reg} (dimension x emotion, mean over the test clips).", ""]


def _config(rep, L) -> None:
    st, cfg = STAGES[rep["stage"]], rep["config"]
    L += [f"**What is tested.** {st['what']}", "", f"**What is expected.** {st['expect']}", "", "**Settings:**", ""]
    for k in ("seconds", "fps", "tile", "emotions", "cfg", "offset", "gain", "device", "landmarks", "blink_mode", "settings_note"):
        if cfg.get(k) is not None:
            L.append(f"- {k}: `{cfg[k]}`")
    L.append("")
    if cfg.get("inputs"):
        L += ["**Model inputs (checkpoints):**", "",
              table(["role", "path", "size", "modified", "sha256 (first 16)"],
                    [[i["role"], f"`{i['path']}`", i.get("size", "n/a"), i.get("mtime", "n/a"), i.get("sha256", "n/a")]
                     for i in cfg["inputs"]]), ""]
    if cfg.get("audio"):
        L += ["**Test audio (identical for A and B):**", "",
              table(["clip", "file", "seconds used", "frames", "sha256 (first 16)"],
                    [[a["stem"], f"`{a['path']}`", fnum(a["seconds"], 1), a["frames"], a.get("sha256", "n/a")] for a in cfg["audio"]]), ""]
    if cfg.get("identical_inputs"):
        L += ["**Identical-input verification:**", ""] + [f"- {x}" for x in cfg["identical_inputs"]] + [""]
    boxes = {**rep["regions"], "face": rep["face_box"]}
    L += ["**Measurement boxes** (fractions of the frame x0,y0,x1,y1): " + ", ".join(
        f"{k} {tuple(round(x, 3) for x in v)}" for k, v in boxes.items()), ""]


def _results(rep, L) -> None:
    rows = rep["rows"]
    if not rows:
        L += ["_No comparable videos were produced._", ""]
        return
    L += ["Values are the mean over the test clips. **visibility** = mean |frame - reference| in the brows / eyes / mouth boxes, late "
          "half of the clip, 0-255 (reference = the same renderer's render of the original adapter / neutral motion). **lip-sync** = "
          "articulation correlation with the audio envelope (high-passed, best lag within +-8 frames). **energy** = RMS "
          "frame-to-frame change of the face box x1000. **roughness** = RMS 2nd difference / RMS 1st difference (lower = smoother).", ""]
    hdr = ["emotion", "visibility A", "visibility B", "brows B", "eyes B", "mouth B", "lip-sync A", "lip-sync B", "lag A/B (frames)",
           "energy A", "energy B", "roughness A", "roughness B", "spikes A/B", "sharp B/A", "PSNR A-B (dB)", "mean abs A-B"]
    trs = []
    for r in rows:
        sh = r["sharpB"] / r["sharpA"] if isfin(r["sharpA"]) and r["sharpA"] > 1e-9 and isfin(r["sharpB"]) else None
        rg = r["regB"]
        trs.append([r["emotion"], fnum(r["visA"]), fnum(r["visB"]), fnum(rg.get("brows")), fnum(rg.get("eyes")), fnum(rg.get("mouth")),
                    fnum(r["lipA"]), fnum(r["lipB"]), f"{fnum(r['lagA'], 1)} / {fnum(r['lagB'], 1)}",
                    fnum(r["enA"] * 1000 if isfin(r["enA"]) else None), fnum(r["enB"] * 1000 if isfin(r["enB"]) else None),
                    fnum(r["roughA"]), fnum(r["roughB"]), f"{fnum(r['nspA'], 1)} / {fnum(r['nspB'], 1)}", fnum(sh),
                    fnum(r["psnr"], 1), fnum(r["diff"])])
    L += [table(hdr, trs), ""]
    if not STAGES[rep["stage"]]["a_has_emotions"]:
        L += ["_Baseline visibility is n/a for emotions: the original adapter has no emotion, so it is the reference the trained "
              "emotions are measured against._", ""]
    L += ["**Per clip and video (B = trained):**", ""]
    hr = []
    for clip, c in rep["clips"].items():
        for emo, p in c["pairs"].items():
            a, b = c["A"][p["a_key"]], c["B"][p["b_key"]]
            hr.append([clip, emo, b["frames"], b["blank_frames"], b["longest_frozen_run"], b["spikes"], b["primary_lipsync"]["source"],
                       fnum(a["primary_lipsync"]["corr"]), fnum(b["primary_lipsync"]["corr"]),
                       fnum(b["visibility"]["overall"]) if b.get("visibility") else "n/a",
                       f"`{rep['video_paths'].get(clip + '|' + emo, 'n/a')}`"])
    L += [table(["clip", "emotion", "frames", "blank frames", "longest frozen run", "spikes", "lip source", "lip corr A", "lip corr B",
                 "visibility B", "video"], hr), ""]
    for clip, c in rep["clips"].items():
        d = (c.get("distinct") or {}).get("B")
        if d and d.get("min_pair"):
            L.append(f"- Emotion distinctness ({clip}, trained): the two most similar emotions are **{d['min_pair'][0]} / "
                     f"{d['min_pair'][1]}** (mean |difference| {d['min_pair'][2]:.2f} / 255 in the expression boxes).")
    L.append("")


def _issues(rep, L) -> None:
    if not rep["issues"]:
        L += ["_None detected by the automatic checks._", ""]
    for i in rep["issues"]:
        L += [f"### {i['id']} [{i['severity'].upper()}] {i['title']}", ""]
        scope = ", ".join(x for x in (f"clip `{i['clip']}`" if i["clip"] else "", f"emotion `{i['emotion']}`" if i["emotion"] else "") if x)
        L.append(f"- **Where:** {scope or 'whole stage'}" + (f" | video `{i['video']}`" if i["video"] else ""))
        L.append(f"- **Evidence:** {i['detail']}" + (f" (value {i['value']}, limit {i['limit']})" if i["value"] is not None else ""))
        L.append("- **Possible causes:**")
        L += [f"  - {c}" for c in i["causes"]]
        L.append("- **Recommended fixes:**")
        L += [f"  - {f}" for f in i["fixes"]]
        L.append("")


def _changes(rep, L) -> None:
    imp, reg = [], []
    for r in rep["rows"]:
        v = classify(r, rep["thresholds"], rep["stage"])
        for dim, label in (("visibility", "emotion visibility"), ("lip_sync", "lip-sync"), ("smoothness", "smoothness"),
                           ("movement", "facial movement")):
            if v[dim] == "improved":
                imp.append(f"- **{r['emotion']}**: {label} improved {_delta(dim, r)}")
            elif v[dim] == "regressed":
                reg.append(f"- **{r['emotion']}**: {label} REGRESSED {_delta(dim, r)}")
            elif v[dim] == "changed":
                reg.append(f"- **{r['emotion']}**: {label} changed {_delta(dim, r)}")
    L += ["**Improvements:**", ""] + (imp or ["- none measurable"]) + ["", "**Regressions / changes to check:**", ""] \
        + (reg or ["- none measurable"]) + [""]



def _files(rep, L) -> None:
    st = STAGES[rep["stage"]]
    L += [f"All paths are relative to `{rep['out_dir']}`.", "", "```text",
          "test_analysis.md                       this report",
          "test_config.json                       exact configuration + checkpoint fingerprints",
          "metrics/metrics.json                   every metric of every video (machine readable)",
          "metrics/issues.json                    the issues of section 4 (machine readable)",
          f"videos/<clip>_<emotion>_{st['slug']}.mp4   left = A (baseline) | right = B (trained), same audio",
          "grids/<clip>_contact_sheet.png         rows = emotions; columns = A | B | |A-B| x4 (frame at 60 % of the clip)",
          "```", ""]
    if rep["video_paths"]:
        L += [table(["clip", "emotion", "video"], [[k.split("|")[0], k.split("|")[1], f"`{v}`"] for k, v in sorted(rep["video_paths"].items())]), ""]
    L += [f"- grid: `{g}`" for g in rep["grids"]] + [""]


def _handoff(rep, L) -> None:
    st = STAGES[rep["stage"]]
    L += ["**Files most likely involved:**", ""] + [f"- `{f}`" for f in st["files"]]
    L += ["- `src/niloys/qwen_avatar/stage_analysis.py`, `stage_issues.py`, `stage_kb.py` (measurements, thresholds, advice of this report) and "
          "`src/niloys/qwen_avatar/stage_test_videos.py` (how the videos were generated)", "",
          "**Reproduce this test** (project folder, `scripts/env.sh` sourced; training is not repeated):", "", "```bash",
          rep.get("command") or "n/a", "```", "",
          "**Suggested order:** fix critical / high issues first (they often share one cause, e.g. one bad checkpoint), re-run only the "
          "test cell of the notebook, then compare the new `test_analysis.md` with this one.", "",
          "**Limitations.** Visibility, lip-sync and flicker are pixel-level proxies: lip-sync uses facial landmarks when face-alignment is "
          "available and confident, otherwise the darkening of a fixed mouth box, against speech loudness (not visemes); the boxes are tuned "
          "to this avatar's framing; thresholds are heuristics. A finding is a lead to verify on the video, not a verdict.", "",
          "<details><summary>Thresholds used</summary>", "", table(["name", "value"], [[k, v] for k, v in sorted(rep["thresholds"].items())]),
          "", "</details>", ""]


def render_markdown(rep: dict) -> str:
    st = STAGES[rep["stage"]]
    L = [f"# Test analysis: {st['title']}", "",
         f"- **Status:** {rep['status']}" + (f" ({rep['status_note']})" if rep.get("status_note") else ""),
         f"- **Generated:** {rep['generated']} | **Run time:** {fnum(rep.get('seconds'), 0)} s | **Device:** {rep['config'].get('device')}",
         f"- **Compared:** A = {st['a_label']}  vs  B = {st['b_label']}",
         f"- **Output folder:** `{rep['out_dir']}`",
         "- **Read this first:** every number is a proxy computed from the rendered pixels (see section 8), not a ground truth. Look at "
         "the videos listed in section 7 before acting on a finding.", ""]
    for title, fn in (("1. Summary", _summary), ("2. Test configuration", _config), ("3. Results", _results),
                      ("4. Detected issues", _issues), ("5. Improvements and regressions (trained vs baseline)", _changes)):
        L += [f"## {title}", ""]
        fn(rep, L)
    L += ["## 6. Run log (failures, GPU-memory handling, notes)", ""]
    L += [f"- FAILED `{f.get('clip')}` / `{f.get('emotion')}`: {str(f.get('error', ''))[:600]}" for f in rep["failures"]]
    L += [f"- {n}" for n in rep["notes"]]
    if not rep["failures"] and not rep["notes"]:
        L.append("- no failures, no GPU-memory retries")
    if rep.get("traceback"):
        L += ["", "```text", rep["traceback"][-2500:], "```"]
    L += ["", "## 7. Output files", ""]
    _files(rep, L)
    L += ["## 8. Hand-off for debugging (give this file to Claude Code)", ""]
    _handoff(rep, L)
    return "\n".join(L)


def write_report(out_dir, rep: dict) -> Path:
    """test_analysis.md + metrics/metrics.json + metrics/issues.json (each written atomically enough: tmp + replace)."""
    import os
    out_dir = Path(out_dir)
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)

    def put(p: Path, text: str) -> None:
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, p)

    put(out_dir / "metrics" / "metrics.json", json.dumps(clean(rep), indent=1))
    put(out_dir / "metrics" / "issues.json", json.dumps(clean(rep["issues"]), indent=1))
    put(out_dir / "test_analysis.md", render_markdown(rep))
    return out_dir / "test_analysis.md"

