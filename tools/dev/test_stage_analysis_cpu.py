"""CPU tests of the stage-test MEASUREMENT code (qwen_avatar.stage_analysis / stage_issues / stage_report / stage_common).

    python tools/dev/test_stage_analysis_cpu.py

REAL: every metric, the issue detection, the verdict logic and the Markdown / JSON report, on synthetic uint8 videos whose
properties are known by construction (a mouth whose darkening follows the audio envelope, a frozen video, a blank video,
a noisy video, a video with a pop frame, NaN flags ...). Each defect must be FOUND and a healthy pair must stay clean.
NOT tested here: real renderers, real faces, landmark-detection quality - see test_stage_videos_cpu.py for the generation
plumbing and the README for what needs real weights.
"""
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "niloys"))
from qwen_avatar import stage_analysis as SA                                    # noqa: E402
from qwen_avatar import stage_issues as SI                                      # noqa: E402
from qwen_avatar import stage_report as SR                                      # noqa: E402
from qwen_avatar.stage_common import (REGIONS, SEV_RANK, STAGES, clean, default_thresholds, fnum, parse_boxes)  # noqa: E402
from qwen_avatar.stage_kb import KB                                             # noqa: E402

n_ok = 0
T, N = 64, 100                                                                  # frame size / frames per video


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


t = np.arange(N * 960) / 24000.0
gate = np.repeat((np.sin(np.arange(N) / 3.0) > -0.2).astype(np.float32), 960)
PCM = (0.3 * np.sin(2 * np.pi * 180 * t) * gate * 32767).astype(np.int16)
ENV = np.sqrt(np.mean(PCM.astype(np.float64).reshape(N, 960) ** 2, axis=1)) / 32768.0
ENV = np.convolve(ENV / ENV.max(), np.ones(5) / 5.0, mode="same")           # a real mouth opens / closes over ~100-200 ms, not in one frame
BOXES = {**REGIONS, "face": SA.FACE_BOX}
masks = SA.build_masks(SA.SMALL)


def sl(frac):
    x0, y0, x1, y1 = frac
    return slice(int(round(y0 * T)), int(round(y1 * T))), slice(int(round(x0 * T)), int(round(x1 * T)))


def base_video(speech=True, brow=0.0, eyes=0.0, noise=0.0, seed=1):
    """Face-like video: the mouth box darkens with the audio envelope (the signal diagnose_renderers reads); the brow / eye boxes can
    be shifted (an 'expression'); optional frame noise."""
    v = np.full((N, T, T, 3), 170.0, np.float32)
    yy, xx = np.mgrid[0:T, 0:T]
    v += ((yy // 4 + xx // 4) % 2 * 20)[None, :, :, None]
    my, mx = sl(REGIONS["mouth"])
    v[:, my, mx, :] -= ((ENV if speech else np.zeros(N)) * 70.0)[:, None, None, None]
    # a live face is never bit-identical from frame to frame (head micro-motion, blinks): a continuous drift of the UPPER face (outside
    # the mouth box, so a motionless mouth stays motionless), identical in every video so A / B differences stay the expression alone
    v[:, : int(REGIONS["mouth"][1] * T) - 2] += (12.0 * np.sin(np.arange(N) / 5.0))[:, None, None, None]
    if brow:
        v[:, sl(REGIONS["brows"])[0], sl(REGIONS["brows"])[1], :] += brow
    if eyes:
        v[:, sl(REGIONS["eyes"])[0], sl(REGIONS["eyes"])[1], :] -= eyes
    if noise:
        v += np.random.default_rng(seed).normal(0, noise, v.shape).astype(np.float32)
    return np.clip(v, 0, 255).astype(np.uint8)


def small(u8):
    return SA.FM.downsample_rgb(u8, SA.SMALL)


def vm(u8, th):
    return SA.video_metrics(u8, small(u8), PCM, masks, BOXES, th)


def analyse(a_frames, b_frames, pairs, **kw):
    th = default_thresholds("05b")
    return SA.analyze_clip(a_frames, b_frames, pairs, PCM, th, **kw), th


def codes(issues, **where):
    return {i["code"] for i in issues if all(i.get(k) == v for k, v in where.items())}


# ---------------------------------------------------------------- 1. helpers
check("parse_boxes reads named boxes", parse_boxes("brows=0.1,0.2,0.9,0.3;eyes=0.2,0.3,0.8,0.4")["eyes"] == (0.2, 0.3, 0.8, 0.4) and parse_boxes("") == {})
refused = 0
for bad in ("a=0.5,0.5,0.4,0.9", "a=0.1,0.1,0.2", "=0,0,1,1", "a=0,0,1.5,1"):
    try:
        parse_boxes(bad)
    except ValueError:
        refused += 1
check("parse_boxes refuses inverted / short / unnamed / out-of-range boxes", refused == 4)
check("fnum formats NaN / None / numbers safely", fnum(None) == "n/a" and fnum(float("nan")) == "n/a" and fnum(1.234, 1) == "1.2")
check("every issue code used by the detector has a catalogue entry",
      {"NONFINITE", "BLANK", "FROZEN", "DUP", "FLICKER_ABS", "FLICKER_REG", "SPIKES", "VIS_LOW", "VIS_REG", "DISTINCT", "IDENTICAL",
       "LIP_MOTIONLESS", "LIP_REG", "LIP_WEAK", "LIP_LAG", "MOVE_DAMPED", "MOVE_AMPL", "FACE_DEAD", "SHARP", "TONE", "NEUTRAL_DRIFT",
       "MOTION_RANGE", "GEN_FAILED", "LANDMARKS"} <= set(KB))
check("every catalogue entry has a severity, causes and fixes", all(v[1] in SEV_RANK and v[2] and v[3] for v in KB.values()))

# ---------------------------------------------------------------- 2. region visibility
ref = base_video()
vis = SA.region_change(small(base_video(brow=30.0, eyes=25.0)), small(ref), masks)
check("visibility: a brow / eye shift is measured in those boxes and not in the mouth",
      vis["brows"]["late"] > 20 and vis["eyes"]["late"] > 15 and vis["mouth"]["late"] < 1.0,
      f"brows {vis['brows']['late']:.1f} eyes {vis['eyes']['late']:.1f} mouth {vis['mouth']['late']:.2f}")
check("visibility of identical videos is exactly 0", SA.region_change(small(ref), small(ref), masks)["overall"] == 0.0)
check("visibility handles empty input without raising", np.isnan(SA.region_change(np.zeros((0, 3, 8, 8)), np.zeros((0, 3, 8, 8)), masks)["overall"]))

# ---------------------------------------------------------------- 3. per-video metrics
th = default_thresholds("05b")
good = base_video()
m_good = vm(good, th)
check("lip-sync: a mouth that follows the audio correlates strongly with it",
      m_good["lipsync"]["proxy"]["hp_best_corr"] > 0.6 and not m_good["lipsync"]["proxy"]["motionless"], f"corr {m_good['lipsync']['proxy']['hp_best_corr']:.2f}")
m_sil = vm(base_video(speech=False), th)
check("lip-sync: a motionless mouth under live audio is reported as motionless (never silently skipped)",
      m_sil["lipsync"]["proxy"]["motionless"] and m_sil["lipsync"]["audio_alive"])
m_bl = vm(np.full((N, T, T, 3), 128, np.uint8), th)
check("a flat video is blank (all frames) and frozen", m_bl["blank_fraction"] == 1.0 and m_bl["frozen_fraction"] > 0.98)
m_fr = vm(np.repeat(good[:1], N, axis=0), th)
check("a repeated frame is frozen with a run covering the whole video", m_fr["frozen_fraction"] > 0.98 and m_fr["longest_frozen_run"] >= N - 1)
pop = good.copy()
pop[50] = 255 - pop[50]
m_pop = vm(pop, th)
check("a single inverted frame is found as a pop next to frame 50", m_pop["spikes"] >= 1 and any(abs(f - 50) <= 1 for f in m_pop["spike_frames"]), str(m_pop["spike_frames"]))
check("a healthy video has no pop", m_good["spikes"] == 0)
m_no = vm(base_video(noise=25.0), th)
check("roughness: noise-like flicker is above the absolute limit, a smoothly speaking video is below it",
      m_no["face"]["roughness"] >= th["roughness_abs"] > m_good["face"]["roughness"] + 0.3,
      f"noisy {m_no['face']['roughness']:.2f} vs smooth {m_good['face']['roughness']:.2f} (limit {th['roughness_abs']})")
blurred = np.stack([cv2.GaussianBlur(f, (0, 0), 2.0) for f in good])
check("sharpness of a blurred video is lower than the sharp one",
      SA.FM.sharpness(blurred, SA.FACE_BOX)["mean"] < SA.FM.sharpness(good, SA.FACE_BOX)["mean"])

# ---------------------------------------------------------------- 4. pair metrics + distinctness
pm = SA.pair_metrics(small(good), small(np.clip(good.astype(int) + 10, 0, 255).astype(np.uint8)))
check("pair metrics: a +10 brightness shift gives a difference of 10 and a +10 mean RGB shift",
      abs(pm["diff"] - 10) < 0.6 and all(abs(x - 10) < 0.6 for x in pm["tone_shift"]), f"diff {pm['diff']:.2f} tone {pm['tone_shift']}")
check("pair metrics of identical videos: difference 0", SA.pair_metrics(small(good), small(good))["diff"] == 0.0)
sm = {k: small(v) for k, v in {"happy": base_video(brow=30), "sad": base_video(eyes=30), "angry": base_video(brow=30)}.items()}
d = SA.distinctness(sm, masks)
check("distinctness finds the two identical emotions as the closest pair", set(d["min_pair"][:2]) == {"happy", "angry"} and d["min_pair"][2] < 0.01)


# ---------------------------------------------------------------- 5. full pipeline: a healthy 05b pair is clean
EMOS = {"happy": dict(brow=30.0), "sad": dict(eyes=30.0, brow=-25.0), "angry": dict(brow=-30.0, eyes=-20.0)}
A5 = {"original": ref}
B5 = {"neutral": base_video(seed=2), **{k: base_video(seed=3, **v) for k, v in EMOS.items()}}
PAIRS = [(e, "original", e) for e in ("neutral", *EMOS)]
res, th5 = analyse(A5, B5, PAIRS, b_ref=ref)
issues = SI.detect_issues("05b", {"clip": res}, th5, {("clip", "happy"): "videos/x.mp4"})
bad_codes = {i["code"] for i in issues if i["severity"] in ("critical", "high", "medium")}
check("a healthy trained-vs-original 05b set raises no critical / high / medium issue", not bad_codes, str(bad_codes))
rows = SI.emotion_rows({"clip": res})
check("rows: one per emotion, neutral first, baseline visibility n/a (the original adapter has no emotion)",
      [r["emotion"] for r in rows] == ["neutral", "happy", "sad", "angry"] and not np.isfinite(rows[1]["visA"]) and rows[1]["visB"] > 5)
v_happy = SI.classify(rows[1], th5, "05b")
check("05b verdict: a clearly visible emotion is 'improved', unchanged lip-sync is 'same'",
      v_happy["visibility"] == "improved" and v_happy["lip_sync"] == "same", str(v_happy))
check("neutral has no visibility verdict", SI.classify(rows[0], th5, "05b")["visibility"] == "n/a")
check("clean() makes NaN / numpy values json-safe", bool(json.dumps(clean({"x": float("nan"), "y": np.float32(1.5), "z": np.arange(3)}))))

# ---------------------------------------------------------------- 6. defects are detected with the right severity
Bbad = dict(B5)
Bbad["sad"] = np.full((N, T, T, 3), 128, np.uint8)                                  # blank + frozen
Bbad["angry"] = base_video(seed=3, brow=-30.0, noise=30.0)                          # flicker
Bbad["happy"] = base_video(speech=False, seed=3, brow=30.0)                         # the mouth does not move
res2, th6 = analyse(A5, Bbad, PAIRS, b_ref=ref, b_finite={"happy": True, "sad": False})
iss2 = SI.detect_issues("05b", {"clip": res2}, th6)
check("blank video -> BLANK critical; frozen -> FROZEN; non-finite flag -> NONFINITE",
      any(i["code"] == "BLANK" and i["severity"] == "critical" and i["emotion"] == "sad" for i in iss2)
      and {"FROZEN", "NONFINITE"} <= codes(iss2, emotion="sad"))
check("noise on the angry video -> a flicker issue", {"FLICKER_ABS", "FLICKER_REG"} & codes(iss2, emotion="angry"), str(codes(iss2, emotion="angry")))
check("a mouth that stopped moving under speech -> LIP_MOTIONLESS (high)",
      any(i["code"] == "LIP_MOTIONLESS" and i["severity"] == "high" and i["emotion"] == "happy" for i in iss2))
check("issues are sorted most severe first and get stable ids",
      [SEV_RANK[i["severity"]] for i in iss2] == sorted(SEV_RANK[i["severity"]] for i in iss2) and iss2[0]["id"] == "05B-001")
check("every issue carries causes and fixes", all(i["causes"] and i["fixes"] for i in iss2))
Bsame = {k: ref.copy() for k in ("neutral", "happy", "sad", "angry")}
res3, th7 = analyse(A5, Bsame, PAIRS, b_ref=ref)
iss3 = SI.detect_issues("05b", {"clip": res3}, th7)
check("emotions identical to the original adapter -> VIS_LOW, DISTINCT and IDENTICAL", {"VIS_LOW", "IDENTICAL", "DISTINCT"} <= codes(iss3), str(codes(iss3)))
iss_f = SI.detect_issues("05b", {}, th7, {}, [{"clip": "c", "emotion": "happy", "error": "CUDA out of memory"}], [])
check("a generation failure becomes a GEN_FAILED issue with the error text", iss_f[0]["code"] == "GEN_FAILED" and "out of memory" in iss_f[0]["detail"])


# ---------------------------------------------------------------- 7. 05a / 05c semantics: both sides have emotions; regressions are flagged
exp_a = {e: base_video(seed=4, **v) for e, v in EMOS.items()}
exp_b = {e: base_video(seed=4, brow=v.get("brow", 0) * 0.2, eyes=v.get("eyes", 0) * 0.2) for e, v in EMOS.items()}   # 5x weaker
PAIRS_C = [(e, e, e) for e in EMOS]
res4, th8 = analyse(exp_a, exp_b, PAIRS_C, a_ref=ref, b_ref=ref)
cls = SI.classify(SI.emotion_rows({"c": res4})[0], th8, "05c")
iss4 = SI.detect_issues("05c", {"c": res4}, th8)
check("05c: a renderer that draws the expression 5x weaker is 'regressed' and raises VIS_REG or VIS_LOW",
      cls["visibility"] == "regressed" and {"VIS_REG", "VIS_LOW"} & codes(iss4), f"{cls} {codes(iss4)}")
exp_c = {e: base_video(seed=4, brow=v.get("brow", 0) * 2, eyes=v.get("eyes", 0) * 2) for e, v in EMOS.items()}
res5, th9 = analyse(exp_a, exp_c, PAIRS_C, a_ref=ref, b_ref=ref)
check("05a: a renderer that draws it 2x stronger is 'improved'", SI.classify(SI.emotion_rows({"c": res5})[0], th9, "05a")["visibility"] == "improved")
tone_b = {e: np.clip(v.astype(int) + 15, 0, 255).astype(np.uint8) for e, v in {"neutral": base_video(), **exp_a}.items()}
tone_a = {e: v for e, v in {"neutral": base_video(), **exp_a}.items()}
res6, th10 = analyse(tone_a, tone_b, [(e, e, e) for e in tone_a], a_ref=tone_a["neutral"], b_ref=tone_b["neutral"])
check("05a: a global +15 colour drift of the trained renderer on the neutral video -> TONE",
      "TONE" in codes(SI.detect_issues("05a", {"c": res6}, th10), emotion="neutral"))

# ---------------------------------------------------------------- 8. the report
rep = SR.new_report("05b", "/tmp/out", {"device": "cpu", "seconds": 10, "inputs": [], "audio": [], "identical_inputs": ["same audio"]}, th6, "python -m x")
rep.update(status="COMPLETED", clips={"clip": res2}, rows=SI.emotion_rows({"clip": res2}), issues=iss2,
           video_paths={"clip|happy": "videos/clip_happy.mp4"}, grids=["grids/clip_contact_sheet.png"], notes=["GPU out of memory (chunk 32); retried"])
md = SR.render_markdown(rep)
heads = [md.index(f"## {n}") for n in ("1. Summary", "2. Test configuration", "3. Results", "4. Detected issues", "5. Improvements", "6. Run log",
                                       "7. Output files", "8. Hand-off")]
check("the report has all eight sections in order", heads == sorted(heads))
check("the report lists every issue with severity, evidence, causes and fixes",
      all(i["id"] in md for i in iss2) and "Possible causes" in md and "Recommended fixes" in md and "[CRITICAL]" in md)
check("the report names the files to investigate and the reproduce command", "train_emotion.py" in md and "python -m x" in md)
check("the report states the limitations, the thresholds and the run-log note", "Limitations" in md and "vis_min" in md and "retried" in md)
tmpd = Path(tempfile.mkdtemp(prefix="stage_report_"))
p = SR.write_report(tmpd, rep)
check("write_report writes test_analysis.md + metrics.json + issues.json (valid json, NaN-safe)",
      p.exists() and json.loads((tmpd / "metrics" / "metrics.json").read_text())["stage"] == "05b"
      and len(json.loads((tmpd / "metrics" / "issues.json").read_text())) == len(iss2))
rep_f = SR.new_report("05c", "/tmp/o", {"device": "cpu"}, default_thresholds("05c"))
rep_f.update(status="SKIPPED", status_note="missing input(s): final renderer")
md_f = SR.render_markdown(rep_f)
check("a SKIPPED report is still complete and says nothing could be concluded",
      "SKIPPED" in md_f and "No comparison was produced" in md_f and "## 8." in md_f)
check("all three stages define a title, labels, slug and files to inspect",
      all(STAGES[s].get("title") and STAGES[s]["slug"] and STAGES[s]["files"] and STAGES[s]["a_label"] for s in ("05a", "05b", "05c")))

print(f"\nALL {n_ok} STAGE-ANALYSIS CHECKS PASSED")

