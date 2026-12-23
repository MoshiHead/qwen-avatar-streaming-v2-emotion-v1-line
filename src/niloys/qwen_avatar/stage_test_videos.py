"""Automatic test videos + quality analysis + test_analysis.md for notebooks 05a / 05b / 05c.

    05a  --stage 05a   original full IMTRenderer   vs  stage A fine-tuned full renderer     identical motion (existing adapter)
    05b  --stage 05b   original adapter            vs  trained emotion adapter, 6 emotions  identical audio, same B1 renderer
    05c  --stage 05c   previous renderer (B1)      vs  final narrow renderer (B2), 6 emotions   identical motion (tuned pack)

Everything is REUSED from the pipeline: the adapter path (qwen_avatar.engine / teacher_videos), the emotion runtime path
(emotion_preview.motions_for_feats), the renderers (train_emotion_renderer.Teacher, emotion_preview.load_renderer /
render_motion incl. the range guard), preview.write_video. This module only orchestrates, renders, and calls the measurement
code (stage_analysis / stage_issues / stage_report).

Read-only and NON-BLOCKING: it writes only <out>/, never raises (a failure becomes a report with status FAILED / SKIPPED), and
exits 0 unless nothing at all could be produced. A missing checkpoint, a failing video or a GPU out-of-memory only reduces the
report (retry with a smaller chunk, other videos continue).

    python -u -m qwen_avatar.stage_test_videos --stage 05b --base final.pt --mimi mimi.safetensors --pack emotion_adapter.pt \\
        --renderer renderer_early.pt --ref ref.jpeg --wav tools/test_question.wav --out <dir>
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shlex
import sys
import time
import traceback
from pathlib import Path

import numpy as np

_NILOYS = Path(__file__).resolve().parent.parent
if str(_NILOYS) not in sys.path:
    sys.path.insert(0, str(_NILOYS))

from qwen_avatar import stage_analysis as SA                       # noqa: E402
from qwen_avatar import stage_issues as SI                         # noqa: E402
from qwen_avatar import stage_report as SR                         # noqa: E402
from qwen_avatar.stage_common import (EMOTION_ORDER, FACE_BOX, REGIONS, STAGES, clean, default_thresholds,  # noqa: E402
                                      parse_boxes)

STEP, FPS, SAMPLES_PER_FRAME = 1920, 25, 960
RAW_SANITY_MAX = 30.0                       # = emotion_preview.RAW_SANITY_MAX (raw motion the renderer can take)
FULL_CHUNKS, NARROW_CHUNKS = (8, 4, 2, 1), (32, 16, 8, 4, 2, 1)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=sorted(STAGES))
    ap.add_argument("--out", required=True, help="stage output folder (videos/, grids/, metrics/, test_analysis.md)")
    ap.add_argument("--wav", action="append", required=True, help="test speech (repeatable); the SAME audio is used for A and B")
    ap.add_argument("--base", required=True, help="the EXISTING adapter (final.pt)")
    ap.add_argument("--mimi", required=True)
    ap.add_argument("--ref", required=True, help="weights/ref.jpeg")
    ap.add_argument("--blink", default="", help="weights/blink_motion.pt (05a: blink composite of the full renderers)")
    ap.add_argument("--blink_mode", default="delta")
    ap.add_argument("--narrow", default="", help="05a: weights/renderer_narrow.pt (only to build the adapter engine)")
    ap.add_argument("--orig", default="", help="05a: ORIGINAL full renderer (weights/renderer.ckpt)")
    ap.add_argument("--ft", default="", help="05a: stage A fine-tune (renderer_avatar_ft.ckpt)")
    ap.add_argument("--emotion_data", default="", help="05a: emotion data folder (index.json has the expression offsets)")
    ap.add_argument("--pack", default="", help="05b / 05c: the trained emotion pack")
    ap.add_argument("--renderer", default="", help="05b: the renderer both videos are drawn with (B1)")
    ap.add_argument("--prev", default="", help="05c: the PREVIOUS renderer (renderer_early.pt)")
    ap.add_argument("--final", default="", help="05c: the FINAL renderer (renderer_emotion_final.pt)")
    ap.add_argument("--emotions", default=",".join(EMOTION_ORDER))
    ap.add_argument("--cfg", type=float, default=None, help="05b / 05c: guidance (default: the pack's)")
    ap.add_argument("--offset", type=float, default=None, help="05a: expression offset scale (1.0); 05b / 05c: display offset (pack's)")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--tile", type=int, default=384)
    ap.add_argument("--landmarks", default="auto", choices=["auto", "on", "off"])
    ap.add_argument("--face_box", default="", help="x0,y0,x1,y1 frame fractions of the face (default: this avatar)")
    ap.add_argument("--regions", default="", help="'brows=x0,y0,x1,y1;eyes=...;mouth=...' frame fractions (default: this avatar)")
    ap.add_argument("--imtalker_dir", default=str(_NILOYS.parent / "imtalker"))
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def fingerprint(path, full_limit: int = 256 << 20, edge: int = 4 << 20) -> str:
    """sha256 prefix of a file; checkpoints above 256 MB hash their size + first and last 4 MB only (marked '*')."""
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha256(str(size).encode())
    partial = size > full_limit
    with open(p, "rb") as fh:
        if partial:
            h.update(fh.read(edge))
            fh.seek(-edge, 2)
            h.update(fh.read(edge))
        else:
            for c in iter(lambda: fh.read(1 << 24), b""):
                h.update(c)
    return h.hexdigest()[:16] + ("*" if partial else "")


def describe_input(role: str, path) -> dict:
    p = Path(path) if path else None
    if p is None or not p.exists():
        return {"role": role, "path": str(path or ""), "size": "MISSING", "mtime": "n/a", "sha256": "n/a"}
    st = p.stat()
    return {"role": role, "path": str(p), "size": f"{st.st_size / 1e6:.1f} MB",
            "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)), "sha256": fingerprint(p)}


def array_hash(x) -> str:
    return hashlib.sha256(np.ascontiguousarray(x, np.float32).tobytes()).hexdigest()[:12]


def required_inputs(a) -> list:
    """[(role, path)] that must exist for this stage."""
    common = [("adapter", a.base), ("mimi", a.mimi), ("avatar image", a.ref)]
    if a.stage == "05a":
        idx = str(Path(a.emotion_data) / "index.json") if a.emotion_data else ""
        return common + [("original full renderer", a.orig), ("fine-tuned full renderer", a.ft),
                         ("narrow renderer (adapter engine)", a.narrow), ("emotion data index.json", idx)]
    if a.stage == "05b":
        return common + [("trained emotion pack", a.pack), ("renderer (B1)", a.renderer)]
    return common + [("trained emotion pack", a.pack), ("previous renderer (B1)", a.prev), ("final renderer (B2)", a.final)]


def selected_emotions(text: str) -> list:
    want = [e.strip().lower() for e in str(text).split(",") if e.strip()]
    bad = [e for e in want if e not in EMOTION_ORDER]
    if bad:
        raise ValueError(f"unknown emotion(s) {bad}; use {EMOTION_ORDER}")
    return [e for e in EMOTION_ORDER if e in want]


def is_oom(e: BaseException) -> bool:
    return "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError"


def free_gpu() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:                                                # noqa: BLE001
        pass


def with_oom_retry(fn, chunks, notes: list, what: str):
    """fn(chunk) with a smaller chunk after every GPU out-of-memory; other errors propagate. -> (result, chunk used)."""
    last = None
    for ch in chunks:
        try:
            return fn(ch), ch
        except Exception as e:                                       # noqa: BLE001
            if not is_oom(e):
                raise
            last = e
            notes.append(f"GPU out of memory while {what} (chunk {ch}); retrying with a smaller chunk")
            free_gpu()
    raise last


def finite_u8(frames, tile: int):
    """float [F,3,H,W] (torch, cpu) -> (uint8 [F,tile,tile,3], all finite?). The resize is teacher_videos.to_tile (the same as the
    existing comparison videos)."""
    import torch
    from qwen_avatar import teacher_videos as TV
    ok = bool(torch.isfinite(frames).all())
    return TV.to_tile(torch.nan_to_num(frames.float(), 0.0, 1.0, 0.0), tile), ok


def load_pcm(wav, seconds: float):
    """-> (float32 pcm trimmed to whole 80 ms steps, int16 copy, steps) or None when unusable (missing / shorter than 0.8 s)."""
    from qwen_avatar.features import load_audio
    if not Path(wav).exists():
        return None
    pcm = load_audio(wav)[: int(seconds * 24000)]
    n = pcm.size // STEP
    if n < 10:
        return None
    pcm = pcm[: n * STEP]
    return pcm, (np.clip(pcm, -1, 1) * 32767).astype(np.int16), n


def new_clip(stem, pcm16, n_frames) -> dict:
    return {"stem": stem, "pcm16": pcm16[: n_frames * SAMPLES_PER_FRAME], "a": {}, "b": {}, "a_finite": {}, "b_finite": {}, "pairs": [],
            "a_ref": None, "b_ref": None, "motion_hash": {}, "raw_max": {}, "frames": n_frames}


def render_side_05a(a, dev, rep, clips, side, tag, ckpt, Teacher, TV) -> None:
    """Render every (clip, emotion) motion with ONE full renderer (only one is in memory at a time: each is several GB).
    A renderer that cannot be loaded, or a video that fails, is recorded in rep['failures'] and the rest continues."""
    teacher = None
    try:
        try:
            teacher = Teacher(ckpt, a.ref, a.blink or None, dev, a.imtalker_dir, a.blink_mode if a.blink else "none")
        except Exception as ex:                                              # noqa: BLE001
            rep["failures"].append({"clip": None, "emotion": None,
                                    "error": f"could not load the {tag} renderer {ckpt}: {type(ex).__name__}: {ex}"})
            return
        blink_len = int(getattr(teacher, "blink_len", 0) or 0)
        for c in clips:
            for e, mo in c["motions"].items():
                try:
                    fr, _used = with_oom_retry(lambda ch, t=teacher, m=mo: TV.render_seq(t, m, blink_len, dev, ch), FULL_CHUNKS,
                                               rep["notes"], f"rendering {tag}/{c['stem']}/{e}")
                    c[side][e], c[side + "_finite"][e] = finite_u8(fr, a.tile)
                except Exception as ex:                                      # noqa: BLE001  (one video failing must not stop the rest)
                    rep["failures"].append({"clip": c["stem"], "emotion": e, "error": f"{tag} renderer: {type(ex).__name__}: {ex}"})
                    free_gpu()
        print(f"[stage-test] rendered with the {tag} renderer", flush=True)
    finally:
        del teacher
        free_gpu()


def gen_05a(a, dev, rep, th) -> list:
    """Original vs fine-tuned FULL renderer on the SAME motion (the existing adapter run once; stage A teacher_videos code)."""
    from types import SimpleNamespace
    from qwen_avatar import teacher_videos as TV
    from qwen_avatar.emotion_data import load_index
    from qwen_avatar.train_emotion_renderer import Teacher
    offs = (load_index(a.emotion_data).get("offsets") or {}).get("peak")
    if offs is None:
        raise RuntimeError("the emotion data has no expression offsets (run 05a Section 7 first)")
    scale = 1.0 if a.offset is None else float(a.offset)
    rep["config"]["offset"] = scale
    jobs = TV._talking_motions(SimpleNamespace(base=a.base, narrow=a.narrow, mimi=a.mimi, wav=a.wav, seconds=a.seconds, offset=scale),
                               dev, offs)
    if dev.type == "cuda":
        free_gpu()
    want = selected_emotions(a.emotions)
    clips = []
    for stem, motions, pcm16 in jobs:
        n = next(iter(motions.values())).shape[0]
        c = new_clip(stem, pcm16, n)
        c["motions"] = {e: motions[e] for e in want if e in motions}
        c["motion_hash"] = {e: array_hash(m) for e, m in c["motions"].items()}
        c["pairs"] = [(e, e, e) for e in c["motions"]]
        clips.append(c)
    for side, tag, ckpt in (("a", "original", a.orig), ("b", "finetuned", a.ft)):
        render_side_05a(a, dev, rep, clips, side, tag, ckpt, Teacher, TV)
    for c in clips:
        c["a_ref"], c["b_ref"] = c["a"].get("neutral"), c["b"].get("neutral")
        c["pairs"] = [(e, e, e) for e in EMOTION_ORDER if e in c["a"] and e in c["b"]]   # only emotions rendered by BOTH renderers
        c.pop("motions", None)
    return clips




def render_narrow(D, mo, tile: int, notes: list, what: str):
    """Narrow renderer (range guard + learned blink phase, exactly emotion_preview.render_motion) with an OOM-safe chunk."""
    from qwen_avatar.emotion_preview import render_motion
    fr, _ = with_oom_retry(lambda ch: render_motion(D, mo, 0, ch), NARROW_CHUNKS, notes, what)
    return finite_u8(fr, tile)


def motions_for_clip(model, base_pack, mimi, pcm, a, pack_defaults, emotions, dev):
    """The runtime motion of the ORIGINAL adapter (null row, id 6) and of every requested emotion for ONE audio clip, in one batched
    pass through emotion_preview.motions_for_feats (= what the service produces). -> (raw [E+1,F,32] cpu, order, cfg, offset)."""
    from qwen_avatar.emotion import NULL_IDX, emotion_index, offset_table
    from qwen_avatar.emotion_preview import audio_features, motions_for_feats
    af = base_pack["audio_features"]
    k, L = int(af["context"]), int(af["lookahead"])
    cfg = float(a.cfg if a.cfg is not None else pack_defaults.get("cfg_scale", 1.5))
    off = float(a.offset if a.offset is not None else pack_defaults.get("offset", 0.0))
    gain = float(base_pack.get("suggested_gain", 1.0))
    order = [NULL_IDX] + [emotion_index(e) for e in emotions if e != "neutral"]
    if "neutral" in emotions:
        order.insert(1, emotion_index("neutral"))
    feats = audio_features(mimi, pcm, L, dev)
    raw = motions_for_feats(model, feats, k, L, af["pad"], order, cfg, 1.0, gain, off, offset_table(model)).cpu()
    del feats
    return raw, order, cfg, off


def emotion_label(i: int) -> str:
    from qwen_avatar.emotion import NULL_IDX, emotion_name
    return "original" if int(i) == NULL_IDX else emotion_name(i)


def gen_05b(a, dev, rep, th) -> list:
    """ORIGINAL adapter vs TRAINED emotion adapter: same audio, same renderer (B1), exact runtime path."""
    from qwen_avatar.emotion import load_emotion_student
    from qwen_avatar.emotion_preview import load_renderer
    from qwen_avatar.features import load_mimi_encoder
    model, _cfg, base_pack, epack = load_emotion_student(a.base, a.pack, dev, verbose=False)
    D, _rp = load_renderer(a.renderer, dev)
    mimi = load_mimi_encoder(a.mimi, dev)
    defaults = epack.get("defaults") or {}
    emotions = selected_emotions(a.emotions)
    clips = []
    for wav in a.wav:
        got = load_pcm(wav, a.seconds)
        if got is None:
            rep["notes"].append(f"test audio {wav} is missing or shorter than 0.8 s: skipped")
            continue
        pcm, pcm16, _n = got
        raw, order, cfg, off = motions_for_clip(model, base_pack, mimi, pcm, a, defaults, emotions, dev)
        rep["config"]["cfg"], rep["config"]["offset"] = cfg, off
        n = raw.shape[1]
        c = new_clip(Path(wav).stem, pcm16, n)
        a_label = "original"
        for row, e_id in enumerate(order):
            name = emotion_label(e_id)
            c["raw_max"][name] = float(raw[row].abs().max())
            c["motion_hash"][name] = array_hash(raw[row].numpy())
            try:
                u8, ok = render_narrow(D, raw[row], a.tile, rep["notes"], f"rendering {c['stem']}/{name}")
            except Exception as ex:                                      # noqa: BLE001
                rep["failures"].append({"clip": c["stem"], "emotion": name, "error": f"{type(ex).__name__}: {ex}"})
                free_gpu()
                continue
            side = "a" if name == a_label else "b"
            c[side][name], c[side + "_finite"][name] = u8, ok
        if a_label in c["a"]:
            c["a_ref"], c["b_ref"] = None, c["a"][a_label]        # the baseline has no emotion: nothing to measure its visibility against
            c["pairs"] = [(e, a_label, e) for e in EMOTION_ORDER if e in c["b"]]    # every emotion is compared to the ONE original render
        clips.append(c)
    del model, D, mimi
    free_gpu()
    return clips



def gen_05c(a, dev, rep, th) -> list:
    """PREVIOUS (B1) vs FINAL (B2) narrow renderer on the SAME motion of the trained pack (all emotions + the original adapter)."""
    from qwen_avatar.emotion import load_emotion_student
    from qwen_avatar.emotion_preview import load_renderer
    from qwen_avatar.features import load_mimi_encoder
    model, _cfg, base_pack, epack = load_emotion_student(a.base, a.pack, dev, verbose=False)
    mimi = load_mimi_encoder(a.mimi, dev)
    defaults = epack.get("defaults") or {}
    emotions = selected_emotions(a.emotions)
    clips = []
    for wav in a.wav:
        got = load_pcm(wav, a.seconds)
        if got is None:
            rep["notes"].append(f"test audio {wav} is missing or shorter than 0.8 s: skipped")
            continue
        pcm, pcm16, _n = got
        raw, order, cfg, off = motions_for_clip(model, base_pack, mimi, pcm, a, defaults, emotions, dev)
        rep["config"]["cfg"], rep["config"]["offset"] = cfg, off
        c = new_clip(Path(wav).stem, pcm16, raw.shape[1])
        c["motions"] = {emotion_label(e): raw[i] for i, e in enumerate(order)}
        for nm, mo in c["motions"].items():
            c["raw_max"][nm] = float(mo.abs().max())
            c["motion_hash"][nm] = array_hash(mo.numpy())
        clips.append(c)
    del model, mimi
    free_gpu()
    for side, tag, path in (("a", "previous", a.prev), ("b", "final", a.final)):
        D = None
        try:
            D, _rp = load_renderer(path, dev)
            for c in clips:
                for nm, mo in c["motions"].items():
                    try:
                        c[side][nm], c[side + "_finite"][nm] = render_narrow(D, mo, a.tile, rep["notes"], f"rendering {tag}/{c['stem']}/{nm}")
                    except Exception as ex:                                  # noqa: BLE001
                        rep["failures"].append({"clip": c["stem"], "emotion": nm, "error": f"{tag} renderer: {type(ex).__name__}: {ex}"})
                        free_gpu()
            print(f"[stage-test] rendered with the {tag} renderer", flush=True)
        except Exception as ex:                                              # noqa: BLE001
            rep["failures"].append({"clip": None, "emotion": None,
                                    "error": f"could not load the {tag} renderer {path}: {type(ex).__name__}: {ex}"})
        finally:
            del D
            free_gpu()
    for c in clips:
        c["a_ref"], c["b_ref"] = c["a"].get("original"), c["b"].get("original")      # each renderer's own render of the original adapter
        c["pairs"] = [(e, e, e) for e in EMOTION_ORDER if e in c["a"] and e in c["b"]]
        c.pop("motions", None)
    return clips



GENERATORS = {"05a": gen_05a, "05b": gen_05b, "05c": gen_05c}


def _put_label(img: np.ndarray, text: str) -> np.ndarray:
    """Burn a label into a frame (the look of emotion_preview._label; cv2 only so the module stays importable without the model code)."""
    try:
        import cv2
    except Exception:                                                        # noqa: BLE001
        return img
    img = np.ascontiguousarray(img)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def side_by_side(left: np.ndarray, right: np.ndarray, l_label: str, r_label: str) -> np.ndarray:
    """two uint8 [F,T,T,3] -> [F,T,2T,3] (A on the left, B on the right, labels burnt in); trimmed to the shorter video."""
    n = min(len(left), len(right))
    lo = np.stack([_put_label(left[i].copy(), l_label) for i in range(n)])
    ro = np.stack([_put_label(right[i].copy(), r_label) for i in range(n)])
    return np.concatenate([lo, ro], axis=2)


def contact_sheet(rows: list, path: Path, half: int = 192) -> bool:
    """rows = [(label, a_u8, b_u8)] -> PNG, one row per emotion: A | B | |A-B| x4 at 60 % of the clip. False if nothing was written."""
    try:
        import cv2
    except Exception:                                                        # noqa: BLE001
        return False
    out = []
    for label, ua, ub in rows:
        n = min(len(ua), len(ub))
        if n == 0:
            continue
        j = int(n * 0.6)
        fa, fb = ua[j], ub[j]
        diff = np.clip(np.abs(fa.astype(np.int16) - fb.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
        tiles = [cv2.resize(np.ascontiguousarray(x), (half, half), interpolation=cv2.INTER_AREA) for x in (fa, fb, diff)]
        tiles[0] = _put_label(tiles[0], label)
        out.append(np.concatenate(tiles, axis=1))
    if not out:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(path), cv2.cvtColor(np.concatenate(out, axis=0), cv2.COLOR_RGB2BGR)))


def make_extractor(a, dev, rep):
    """-> (LandmarkExtractor, face box in the pixels of the test videos) or (None, None); a missing face-alignment only costs the landmark
    lip-sync (the mouth-box proxy is used instead)."""
    if a.landmarks == "off":
        rep["config"]["landmarks"] = "off (mouth-box proxy)"
        return None, None
    try:
        from PIL import Image
        from qwen_avatar.face_metrics import LandmarkExtractor
        ex = LandmarkExtractor(device=str(dev))
        img = np.asarray(Image.open(a.ref).convert("RGB").resize((512, 512)))
        box = np.asarray(ex.detect_box(img), np.float64) * (a.tile / 512.0)
        rep["config"]["landmarks"] = "face-alignment 68 points (mouth-box proxy as fallback)"
        return ex, box
    except Exception as e:                                                   # noqa: BLE001
        rep["config"]["landmarks"] = "mouth-box proxy only"
        rep["notes"].append(f"landmark analysis unavailable ({type(e).__name__}: {e}); the mouth-box proxy is used")
        return None, None


def process_clip(c, a, rep, out: Path, th, regions, face_box, extractor, box_px, write_video, extra_issues) -> dict | None:
    """Write the videos + contact sheet of one clip, analyse it, release its frames. -> the analysis dict or None."""
    st = STAGES[a.stage]
    if not c["pairs"]:
        rep["notes"].append(f"clip {c['stem']}: no comparable A/B video pair was produced")
        return None
    sheet = []
    (out / "videos").mkdir(parents=True, exist_ok=True)                      # preview.write_video does not create folders
    for emo, ka, kb in c["pairs"]:
        try:
            vid = side_by_side(c["a"][ka], c["b"][kb], f"{st['a_tag']} | {emo}", f"{st['b_tag']} | {emo}")
            pcm = c["pcm16"][: len(vid) * SAMPLES_PER_FRAME]
            p = write_video(out / "videos" / f"{c['stem']}_{emo}_{st['slug']}.mp4", vid, pcm)
            rep["video_paths"][f"{c['stem']}|{emo}"] = str(Path(p).relative_to(out)).replace("\\", "/")
            sheet.append((emo, c["a"][ka], c["b"][kb]))
        except Exception as ex:                                              # noqa: BLE001
            rep["failures"].append({"clip": c["stem"], "emotion": emo, "error": f"writing the video: {type(ex).__name__}: {ex}"})
    if sheet and contact_sheet(sheet, out / "grids" / f"{c['stem']}_contact_sheet.png", max(64, a.tile // 2)):
        rep["grids"].append(f"grids/{c['stem']}_contact_sheet.png")
    for nm, mx in c["raw_max"].items():
        if mx > RAW_SANITY_MAX or not np.isfinite(mx):
            extra_issues.append(SI.make_issue(a.stage, "MOTION_RANGE", clip=c["stem"], emotion=nm, value=f"{mx:.1f}",
                                              limit=f"<= {RAW_SANITY_MAX:g}", detail=f"max |raw motion| of the '{nm}' video is {mx:.1f}"))
    if len({len(c["a"][ka]) for _, ka, _ in c["pairs"]} | {len(c["b"][kb]) for _, _, kb in c["pairs"]}) > 1:
        rep["notes"].append(f"clip {c['stem']}: A and B videos have different lengths; compared on the common frames")
    try:
        res = SA.analyze_clip(c["a"], c["b"], c["pairs"], c["pcm16"], th, a_ref=c["a_ref"], b_ref=c["b_ref"], a_finite=c["a_finite"],
                              b_finite=c["b_finite"], extractor=extractor, box_px=box_px, regions=regions, face_box=face_box)
    except Exception as ex:                                                  # noqa: BLE001
        rep["failures"].append({"clip": c["stem"], "emotion": None, "error": f"analysis: {type(ex).__name__}: {ex}"})
        res = None
    finally:
        c["a"].clear(), c["b"].clear()                                       # release the frames (~100 MB per video)
        gc.collect()
    return res



def build_config(a, dev, emotions) -> dict:
    """The exact test configuration written to test_config.json and section 2 of the report."""
    cfg = {"stage": a.stage, "seconds": a.seconds, "fps": FPS, "tile": a.tile, "emotions": emotions, "device": str(dev),
           "cfg": a.cfg, "offset": a.offset, "gain": "the adapter pack's suggested_gain", "blink_mode": (a.blink_mode if a.blink else None),
           "landmarks": a.landmarks, "inputs": [describe_input(r, p) for r, p in required_inputs(a)],
           "audio": [], "identical_inputs": []}
    if a.stage == "05a":
        cfg["settings_note"] = "motion = existing adapter once; expression offsets from the emotion data index.json, eased in like the live engine"
    else:
        cfg["settings_note"] = "motion = emotion_preview.motions_for_feats (the live runtime path); renderers apply their range guard"
    return cfg


def finish_config(rep, clips, wavs) -> None:
    """Audio fingerprints + the identical-input verification (the same motion / audio is fed to A and to B)."""
    cfg = rep["config"]
    by_stem = {Path(w).stem: str(w) for w in wavs}
    for c in clips:
        cfg["audio"].append({"stem": c["stem"], "path": by_stem.get(c["stem"], ""), "seconds": c["frames"] / FPS, "frames": c["frames"],
                             "sha256": hashlib.sha256(np.ascontiguousarray(c["pcm16"]).tobytes()).hexdigest()[:16]})
    if rep["stage"] == "05b":
        cfg["identical_inputs"] = [f"A and B videos of every emotion come from the SAME audio samples ({len(clips)} clip(s), hashes above) "
                                   "and the SAME renderer; they differ only in the adapter (original null row vs trained emotion row).",
                                   "Motion hashes (original / per emotion) are in metrics/metrics.json -> clips -> motion_hash."]
    else:
        what = "renderer weights" if rep["stage"] == "05a" else "renderer"
        cfg["identical_inputs"] = [f"A and B are drawn from ONE motion array per (clip, emotion) (hash in metrics/metrics.json), so every "
                                   f"difference comes from the {what} alone.",
                                   f"Audio, tile {cfg['tile']} px, {FPS} fps, seconds {cfg['seconds']}, blink phase and range guard are "
                                   "identical for A and B."]


def skip_if_missing(a, rep) -> bool:
    missing = [(r, p) for r, p in required_inputs(a) if not p or not Path(p).exists()]
    if missing:
        rep["status"] = "SKIPPED"
        rep["status_note"] = "missing input(s): " + "; ".join(f"{r} ({p or 'not given'})" for r, p in missing)
        rep["notes"].append("The test needs every listed checkpoint; run the earlier cells of the notebook first, then re-run this cell.")
    return bool(missing)



def run(a, out: Path, rep: dict) -> None:
    """Everything between 'inputs checked' and 'report written'. main() catches whatever escapes."""
    import torch
    dev = torch.device(a.device if (torch.cuda.is_available() or a.device == "cpu") else "cpu")
    emotions = selected_emotions(a.emotions)
    th = default_thresholds(a.stage)
    rep["thresholds"] = th
    rep["config"].update(build_config(a, dev, emotions))
    regions = {**REGIONS, **parse_boxes(a.regions)}
    face_box = tuple(float(x) for x in a.face_box.split(",")) if a.face_box else FACE_BOX
    rep["regions"], rep["face_box"] = {k: list(v) for k, v in regions.items()}, list(face_box)
    if skip_if_missing(a, rep):
        return
    from qwen_avatar.preview import write_video
    clips = GENERATORS[a.stage](a, dev, rep, th)
    finish_config(rep, clips, a.wav)
    if not any(c["pairs"] for c in clips):
        rep["status"] = "FAILED"
        rep["status_note"] = "no A/B video pair could be generated"
        rep["issues"] = SI.detect_issues(a.stage, {}, th, {}, rep["failures"], [])      # the load / render errors, with causes and fixes
        return
    extractor, box_px = make_extractor(a, dev, rep)
    extra, analysis = [], {}
    for c in clips:
        r = process_clip(c, a, rep, out, th, regions, face_box, extractor, box_px, write_video, extra)
        if r is not None:
            analysis[c["stem"]] = r
            rep["clips"][c["stem"]] = {**r, "motion_hash": c["motion_hash"], "raw_motion_max": c["raw_max"]}
    rep["rows"] = SI.emotion_rows(analysis) if analysis else []
    videos = {(k.split("|")[0], k.split("|")[1]): v for k, v in rep["video_paths"].items()}
    rep["issues"] = SI.detect_issues(a.stage, analysis, th, videos, rep["failures"], extra)
    rep["status"] = "COMPLETED" if analysis and not rep["failures"] else ("PARTIAL" if analysis else "FAILED")
    if rep["status"] == "PARTIAL":
        rep["status_note"] = f"{len(rep['failures'])} video(s) / step(s) failed; the rest was analysed"
    elif rep["status"] == "FAILED":
        rep["status_note"] = "videos were produced but no analysis could be computed" if rep["video_paths"] else "no video was produced"
    print(f"[stage-test] {a.stage}: {len(rep['video_paths'])} videos, {len(rep['issues'])} issue(s), status {rep['status']}", flush=True)


def fail_report(a, rep, e: BaseException) -> None:
    rep["status"] = "FAILED"
    rep["status_note"] = f"{type(e).__name__}: {e}"[:300]
    rep["traceback"] = traceback.format_exc()
    rep["failures"].append({"clip": None, "emotion": None, "error": f"{type(e).__name__}: {e}"[:600]})
    rep["issues"] = SI.detect_issues(a.stage, {}, rep["thresholds"], {}, rep["failures"], [])
    print(f"[stage-test] FAILED: {type(e).__name__}: {e}", flush=True)


def main(argv=None) -> int:
    """Never raises for a model / data / GPU problem: it becomes a report (status FAILED / SKIPPED) so the notebook is not blocked.
    Exit code 0 when a report was written, 1 only when the report itself could not be written. Ctrl-C writes the report, then stops."""
    a = parse_args(argv)
    out = Path(a.out)
    t0 = time.time()
    cmd = "python -u -m qwen_avatar.stage_test_videos " + " ".join(shlex.quote(x) for x in (argv if argv is not None else sys.argv[1:]))
    rep = SR.new_report(a.stage, out, {}, default_thresholds(a.stage), cmd)
    interrupted = None
    try:
        out.mkdir(parents=True, exist_ok=True)
        run(a, out, rep)
    except KeyboardInterrupt as e:
        interrupted = e
        fail_report(a, rep, e)
    except Exception as e:                                                   # noqa: BLE001
        fail_report(a, rep, e)
    rep["seconds"] = round(time.time() - t0, 1)
    try:
        (out / "test_config.json").write_text(json.dumps(clean(rep["config"]), indent=1), encoding="utf-8")
        p = SR.write_report(out, rep)
        print(f"[stage-test] report: {p} (status {rep['status']}, {rep['seconds']:.0f} s)", flush=True)
    except Exception as e:                                                   # noqa: BLE001
        print(f"[stage-test] could not write the report: {type(e).__name__}: {e}", flush=True)
        return 1
    if interrupted is not None:
        raise interrupted
    return 0


if __name__ == "__main__":
    sys.exit(main())

