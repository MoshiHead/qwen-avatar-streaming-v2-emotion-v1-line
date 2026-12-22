"""F0b - READ-ONLY gain sweep + landmark / SyncNet lip-sync evaluation of the EXISTING adapter.

F0 showed the renderer is not the cause of the loose mouth, but its metric (darkening of a fixed mouth box against
loudness) cannot tell a mouth that opens from a shadow that moves, and its "ceiling" was misleading (a smoothed
loudness follower beats a real mouth on that metric). F0b measures the mouth itself and tests the one runtime knob
that is cheap to test, the motion gain (qwen_avatar.engine: AudioMotionEngine(motion_gain=...), --motion_gain of the service):

  motion   the EXISTING adapter through the exact runtime path (AudioMotionEngine.run_clip) once per gain; the real
           motion of the dataset (positive control) when notebook 05a's data is present
  render   every motion on BOTH renderers: the original full IMTalker renderer and the shipped narrow one
  measure  68-point landmarks (qwen_avatar.face_metrics): mouth opening vs speech, head / jaw stability; frame quality;
           SyncNet LSE-D / LSE-C / offset (qwen_avatar.syncnet_eval) with a mismatched-audio negative control;
           the F0 proxy next to it so the two runs can be compared
  report   paired statistics with bootstrap intervals, validity gates, one comparison video per clip showing EVERY
           configuration (renderer x {real, each gain}), curve plots, a landmark check image

Nothing is trained, nothing existing is modified: only <out>/ is written.

    python -m qwen_avatar.gain_sweep --base weights/adapter/.../final.pt --mimi weights/mimi.safetensors \\
        --narrow weights/renderer_narrow.pt --full weights/renderer.ckpt --ref weights/ref.jpeg \\
        --data /workspace/qwen_emotion/data --syncnet <syncnet_v2.model> --out /workspace/qwen_emotion/diagnosis_f0b
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

_NILOYS = Path(__file__).resolve().parent.parent
if str(_NILOYS) not in sys.path:
    sys.path.insert(0, str(_NILOYS))

from qwen_avatar import diagnose_renderers as DR      # noqa: E402
from qwen_avatar import face_metrics as FM            # noqa: E402
from qwen_avatar import lipsync_metrics as LM         # noqa: E402
from qwen_avatar import sweep_report as SR            # noqa: E402

STEP = DR.STEP
RENDERERS = ("full", "narrow")
SMALL = 128                      # side of the copy the temporal statistics run on
MIN_STEPS = 25                   # a clip shorter than 2 s is skipped (no stable statistics)
NEG_MIN_WINDOWS = 20             # the mismatched-audio control needs at least this many SyncNet windows


# ---------------------------------------------------------------- small helpers (CPU-testable)

def parse_gains(text, base) -> list:
    """'1.0,1.25,1.5' -> sorted unique floats; the base gain is always included (the paired statistics need it)."""
    try:
        g = sorted({round(float(x), 4) for x in str(text).replace(";", ",").split(",") if x.strip()})
    except ValueError:
        raise SystemExit(f"--gains must be numbers separated by commas, got {text!r}")
    if not g or any(x <= 0 or x > 4 for x in g):
        raise SystemExit(f"--gains must be in (0, 4], got {text!r}")
    b = round(float(base), 4)
    return g if b in g else sorted(g + [b])


def parse_box(text, name="box"):
    """'x0,y0,x1,y1' -> tuple of 4 floats, or None for ''."""
    if not text:
        return None
    try:
        v = tuple(float(x) for x in str(text).split(","))
    except ValueError:
        raise SystemExit(f"--{name} must be four numbers 'x0,y0,x1,y1', got {text!r}")
    if len(v) != 4 or not (v[2] > v[0] and v[3] > v[1]):
        raise SystemExit(f"--{name} must be x0,y0,x1,y1 with x1 > x0 and y1 > y0, got {text!r}")
    return v


def pick_video_clips(groups: list, n: int) -> list:
    """Indices of the clips that get a video: round-robin over the groups (emotions), so the videos cover the emotions
    instead of the first N clips of one or two of them (F0 wrote neutral and happy only)."""
    by = {}
    for i, g in enumerate(groups):
        by.setdefault(g, []).append(i)
    out, k = [], 0
    want = min(int(n), len(groups))
    while len(out) < want:
        for g in by:
            if k < len(by[g]) and len(out) < want:
                out.append(by[g][k])
        k += 1
    return out


def real_range(gts, pad: float = 0.05):
    """(lo, hi) per motion dimension over all real motions given, widened by `pad` of the span; (None, None) without data."""
    arr = [np.asarray(g, np.float64).reshape(-1, 32) for g in gts if g is not None and len(g)]
    if not arr:
        return None, None
    a = np.concatenate(arr)
    lo, hi = a.min(0), a.max(0)
    span = hi - lo
    return lo - pad * span, hi + pad * span


def motion_info(motion, lo, hi, guard) -> dict:
    """Fraction of the motion outside the real-motion range, and outside the renderer's own guard (narrow only)."""
    out = {"range_violation": float("nan"), "guard_clip": float("nan")}
    if lo is not None:
        out["range_violation"] = FM.motion_range_violation(motion, lo, hi)
    if guard is not None:
        out["guard_clip"] = FM.motion_range_violation(motion, guard[0], guard[1])
    return out


def json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")



# ---------------------------------------------------------------- one clip's audio (shared by all of its panels)

class ClipAudio:
    """int16 24 kHz speech of one clip: envelope per video frame, the 16 kHz copy SyncNet hears and its (cached) audio
    embeddings. The same audio is heard by every panel of the clip, so it is embedded once."""

    def __init__(self, pcm_i16, scorer=None):
        self.pcm = np.asarray(pcm_i16, np.int16)
        self.scorer = scorer
        self._a16 = None
        self._emb = {}

    @property
    def a16(self):
        if self._a16 is None:
            from qwen_avatar import syncnet_eval as SN
            self._a16 = SN.to_int16_16k(self.pcm, LM.SR)
        return self._a16

    def env(self, n_frames) -> np.ndarray:
        return LM.audio_envelope(self.pcm, n_frames)

    def embed(self, n_windows):
        if n_windows not in self._emb:
            self._emb[n_windows] = self.scorer.audio_embed(self.a16, n_windows)
        return self._emb[n_windows]


def _stats(a) -> dict:
    a = np.asarray(a, np.float64)
    return {"mean": float(a.mean()), "std": float(a.std())} if a.size else {"mean": float("nan"), "std": float("nan")}


def evaluate_panel(frames, audio: ClipAudio, ctx, motion=None):
    """One rendered panel (uint8 [F,H,W,3], 25 fps) against the clip's audio.

    -> (result dict for the JSON, extras with arrays for plots / the SyncNet negative control). A measurement that fails
    is recorded as such (its gate then fails) instead of raising, so one bad panel never hides the rest."""
    n = len(frames)
    env = audio.env(n)
    res = {"n_frames": int(n), "motion": motion or {}}
    extras = {"env": env}
    try:
        lms, conf, redo = ctx.extractor.frames(frames, ctx.box_px)
        res["lm"] = {"conf_mean": float(conf.mean()), "conf_min": float(conf.min()),
                     "low_conf_frac": float((conf < ctx.extractor.low_conf).mean()), "redetected": int(redo)}
        scale = FM.face_scale(lms)
        opening = FM.mouth_opening(lms, scale)
        res["art"] = FM.articulation_report(opening, env)
        res["stab"] = FM.head_stability(lms, scale)
        ear = FM.eye_aspect(lms)
        res["face"] = {"width": _stats(FM.mouth_width(lms, scale)), "ear": _stats(ear),
                       "blink_per_min": FM.blink_rate(ear), "brow": _stats(FM.brow_height(lms, scale)),
                       "scale_px": scale}
        extras.update(lms=lms, conf=conf, opening=opening)
    except Exception as e:                                               # noqa: BLE001
        res["lm"] = {"conf_mean": float("nan"), "low_conf_frac": float("nan"), "error": repr(e)[:300]}
    try:                                                                 # the F0 proxy, for comparison with that run
        res["proxy"] = LM.lipsync_report(DR.mouth_signal(DR.frames_box_luma(frames, ctx.proxy_box)), env)
        small = FM.downsample_rgb(frames, SMALL)
        res["quality"] = {**{f"sharp_{k}": v for k, v in FM.sharpness(frames, ctx.mouth_frac).items()},
                          "mouth": FM.temporal_abs(small, ctx.mouth_mask), "face": FM.temporal_abs(small, ctx.face_mask)}
    except Exception as e:                                               # noqa: BLE001
        res["quality"] = {"error": repr(e)[:300]}
    if ctx.scorer is not None:
        try:
            from qwen_avatar import syncnet_eval as SN
            crops = SN.crop_faces(frames, ctx.box_px)
            nw = SN.n_windows_for(len(crops), len(audio.a16))
            v = ctx.scorer.video_embed(crops, nw)
            s = ctx.scorer.score(v, audio.embed(nw))
            res["sync"] = {k: s[k] for k in ("offset", "min_dist", "conf", "n", "curve")}
            extras["v_emb"] = v
        except Exception as e:                                           # noqa: BLE001
            res["sync"] = {"error": repr(e)[:300]}
    return res, extras


def negative_control(extras_panel, partner_audio: ClipAudio, ctx):
    """SyncNet score of a panel's video against ANOTHER clip's audio: the matched pair must beat it, otherwise SyncNet
    cannot tell sync from no-sync on this avatar and its numbers carry no information."""
    v = extras_panel.get("v_emb")
    if v is None or ctx.scorer is None or len(v) < NEG_MIN_WINDOWS:
        return None
    nw = min(len(v), len(partner_audio.a16) // 640 - 5)
    if nw < NEG_MIN_WINDOWS:
        return None
    s = ctx.scorer.score(v[:nw], partner_audio.embed(nw))
    return {k: s[k] for k in ("offset", "min_dist", "conf", "n")}


# ---------------------------------------------------------------- tiles and videos

def make_tile(frames, label: str, tile: int) -> np.ndarray:
    """uint8 [F,H,W,3] -> uint8 [F,tile,tile,3] with a label burnt in (area-averaged, one frame at a time)."""
    import cv2
    out = np.empty((len(frames), tile, tile, 3), np.uint8)
    for i, f in enumerate(frames):
        out[i] = cv2.resize(np.ascontiguousarray(f), (tile, tile), interpolation=cv2.INTER_AREA)
    try:
        from qwen_avatar.emotion_preview import _label
        for i in range(len(out)):
            out[i] = _label(out[i], label)
    except Exception:                                                    # noqa: BLE001
        for i in range(len(out)):
            cv2.putText(out[i], label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def grid_video(tiles: dict, renderers, sources) -> np.ndarray:
    """tiles {(renderer, source): [F,T,T,3]} -> [F, rows*T, cols*T, 3]; rows = renderers, columns = sources. A missing
    configuration (e.g. no real motion for an extra wav) leaves a grey tile, so the layout never shifts."""
    ref = next(iter(tiles.values()))
    F, T = ref.shape[0], ref.shape[1]
    rows = []
    for r in renderers:
        cols = [tiles.get((r, s), np.full((F, T, T, 3), 90, np.uint8)) for s in sources]
        rows.append(np.concatenate(cols, axis=2))
    return np.concatenate(rows, axis=1)


def free_cuda() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:                                                    # noqa: BLE001
        pass


# ---------------------------------------------------------------- the run context

class Ctx:
    """Everything a panel evaluation needs, built once per run."""

    def __init__(self, extractor, box_px, proxy_box, mouth_frac, scorer, size=512):
        self.extractor, self.box_px, self.proxy_box, self.scorer = extractor, np.asarray(box_px, np.float64), proxy_box, scorer
        self.mouth_frac = mouth_frac
        self.mouth_mask = FM.box_mask(SMALL, mouth_frac)
        x0, y0, x1, y1 = (np.asarray(box_px) / size).tolist()
        self.face_mask = FM.box_mask(SMALL, (x0, y0, x1, y1))
        self.size = size


def mouth_fraction_from_landmarks(lm_px, size=512, margin=0.35):
    """Box (x0,y0,x1,y1) as frame fractions around the lips and chin of the reference landmarks, padded by `margin` of the
    mouth's own size (used for the sharpness and the temporal statistics of the mouth region)."""
    m = np.asarray(lm_px, np.float64)[list(FM.MOUTH_PTS) + [8]]
    x0, y0 = m.min(0)
    x1, y1 = m.max(0)
    w, h = x1 - x0, y1 - y0
    return (max(0.0, (x0 - margin * w) / size), max(0.0, (y0 - margin * h) / size),
            min(1.0, (x1 + margin * w) / size), min(1.0, (y1 + margin * h) / size))


def check_reference_landmarks(lm_px, size=512) -> list:
    """Sanity checks of the landmarks of the avatar image itself; returns a list of problems (empty = fine)."""
    problems = []
    lm = np.asarray(lm_px, np.float64)
    if lm.shape[0] < 68:
        return [f"only {lm.shape[0]} landmarks"]
    if not (np.all(lm[:, 0] >= 0) and np.all(lm[:, 0] <= size) and np.all(lm[:, 1] >= 0) and np.all(lm[:, 1] <= size)):
        problems.append("landmarks outside the frame")
    if lm[48:68, 1].mean() <= lm[36:48, 1].mean():
        problems.append("the mouth is not below the eyes (wrong face or flipped image)")
    if lm[17:27, 1].mean() >= lm[36:48, 1].mean():
        problems.append("the brows are not above the eyes")
    if FM.mouth_width(lm[None]).item() < 0.3:
        problems.append("the mouth is implausibly narrow relative to the eye distance")
    return problems


def render_all(motion_by_source: dict, renderers: dict, dev, n_frames: int) -> dict:
    """{source: [F,32]} -> {(renderer, source): uint8 [F,512,512,3]}; one renderer at a time is the caller's job."""
    out = {}
    for name, fn in renderers.items():
        for src, mo in motion_by_source.items():
            out[(name, src)] = fn(np.ascontiguousarray(mo[:n_frames], np.float32))
    return out


def run_adapter_gains(engine, pcm_i16, gains) -> dict:
    """The EXISTING adapter at every gain, through the exact runtime path. -> {gain: motion [n,2,32]}.

    `engine.gain` / `engine.sampler` are the engine's own attributes; the sampler is rebuilt per gain with the engine's
    OWN factory arguments (nothing in the engine class is modified), and restored afterwards."""
    from qwen_avatar import engine as EN
    t19 = EN.t19
    saved = (engine.gain, engine.sampler)
    out = {}
    try:
        for g in gains:
            engine.gain = float(g)
            engine.sampler = t19.make_student_sampler(engine.model, engine.cfg, blend_frames=engine.blend_frames,
                                                      jump_thresh=float("inf"), mouth_close=0.0, ref_x=None,
                                                      motion_gain=float(g))
            engine.reset()
            out[float(g)] = engine.run_clip(pcm_i16.astype(np.float32) / 32768.0)
    finally:
        engine.gain, engine.sampler = saved
        engine.reset()
    return out



# ---------------------------------------------------------------- command line and jobs

def _parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="the EXISTING adapter pack (final.pt)")
    ap.add_argument("--mimi", required=True)
    ap.add_argument("--narrow", required=True, help="weights/renderer_narrow.pt")
    ap.add_argument("--full", required=True, help="weights/renderer.ckpt (original IMTalker renderer)")
    ap.add_argument("--ref", required=True, help="weights/ref.jpeg")
    ap.add_argument("--data", default="", help="emotion data of notebook 05a (real audio + real motion); '' = none")
    ap.add_argument("--wav", action="append", default=[], help="extra speech without ground truth (repeatable)")
    ap.add_argument("--syncnet", default="", help="syncnet_v2.model; '' = skip the SyncNet part")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gains", default="1.0,1.25,1.5", help="comma-separated motion gains to test")
    ap.add_argument("--base_gain", type=float, default=1.0, help="the reference the others are compared with")
    ap.add_argument("--per_emotion", type=int, default=3)
    ap.add_argument("--max_seconds", type=float, default=8.0)
    ap.add_argument("--videos", type=int, default=6, help="comparison videos to write (round-robin over the emotions)")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--face_box", default="", help="x0,y0,x1,y1 in 512-px pixels; '' = detected on the avatar image")
    ap.add_argument("--mouth_box", default="", help="F0 proxy box as frame fractions x0,y0,x1,y1; '' = F0 default")
    ap.add_argument("--imtalker_dir", default=str(_NILOYS.parent / "imtalker"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def collect_jobs(a):
    """-> [(name, group, pcm_i16 [n*1920], real_motion [n,2,32] | None)]; the same selection as F0 (held-out clips,
    balanced over the emotions) so the two runs see the same speech."""
    return DR._collect_jobs(a)


def partner_index(i: int, n: int, groups: list) -> int | None:
    """Clip whose audio is the mismatched control of clip i: the next clip of a DIFFERENT group when possible, else the
    next clip. None when there is only one clip."""
    if n < 2:
        return None
    for k in range(1, n):
        j = (i + k) % n
        if groups[j] != groups[i]:
            return j
    return (i + 1) % n


def panel_name(renderer, source) -> str:
    return f"{renderer}|{source}"


# ---------------------------------------------------------------- one clip

def process_clip(job, engine, renderers, dev, ctx, gains, lo, hi, guard, want_video, tile, log=print):
    """All panels of one clip: adapter motion per gain (+ the real motion), rendered on every renderer, measured at once
    so the frames of a panel are freed before the next one is drawn. -> (clip dict, extras per panel, tiles | None, pcm)."""
    name, group, pcm, gt = job
    audio = ClipAudio(pcm, ctx.scorer)
    ad = run_adapter_gains(engine, pcm, gains)
    n = min(min(len(m) for m in ad.values()), pcm.size // STEP, len(gt) if gt is not None else 10 ** 9)
    pcm = pcm[: n * STEP]
    audio = ClipAudio(pcm, ctx.scorer)
    sources = {SR.gain_key(g): ad[g][:n].reshape(-1, 32) for g in gains}
    if gt is not None:
        sources["real"] = np.asarray(gt[:n], np.float32).reshape(-1, 32)
    clip = {"name": name, "group": group, "n_frames": int(2 * n), "panels": {}, "sync_neg": {}}
    extras, tiles = {}, ({} if want_video else None)
    for rname, render in renderers.items():
        for src, mo in sources.items():
            key = panel_name(rname, src)
            try:
                frames = render(np.ascontiguousarray(mo, np.float32))
                info = motion_info(mo, lo, hi, guard if rname == "narrow" else None)
                res, ex = evaluate_panel(frames, audio, ctx, info)
                clip["panels"][key] = res
                extras[key] = ex
                if want_video and "opening" in ex:           # most closed / most open mouth, for the landmark check image
                    lo_i, hi_i = int(np.argmin(ex["opening"])), int(np.argmax(ex["opening"]))
                    ex["peaks"] = {"closed": (frames[lo_i].copy(), ex["lms"][lo_i]),
                                   "open": (frames[hi_i].copy(), ex["lms"][hi_i])}
                if want_video:
                    tiles[(rname, src)] = make_tile(frames, f"{rname} | " + ("REAL motion" if src == "real" else f"gain x{src[1:]}"),
                                                    tile)
                del frames
            except Exception as e:                                       # noqa: BLE001
                log(f"[F0b] {name} {key}: FAILED {e!r}")
                clip["panels"][key] = {"error": repr(e)[:300], "lm": {"conf_mean": float("nan")}}
                traceback.print_exc()
    return clip, extras, tiles, pcm, audio


def attach_negative_controls(clips, extras_all, audios, ctx, groups):
    """Mismatched-audio SyncNet score of every panel (needs all clips' audio, so it runs after the loop)."""
    if ctx.scorer is None:
        return
    for i, c in enumerate(clips):
        j = partner_index(i, len(clips), groups)
        if j is None:
            continue
        for key, ex in extras_all[i].items():
            neg = negative_control(ex, audios[j], ctx)
            if neg is not None:
                c["sync_neg"][key] = neg



# ---------------------------------------------------------------- plots and images (matplotlib, Agg)

def plot_clip(path, clip, extras, gains, base_gain, renderers=("full", "narrow")):
    """Mouth opening (landmarks) and the speech loudness of one clip: one row per renderer, one curve per source."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(renderers), 1, figsize=(11, 3.2 * len(renderers)), sharex=True, squeeze=False)
    for ax, r in zip(axes[:, 0], renderers):
        env = None
        for key, ex in extras.items():
            if not key.startswith(r + "|") or "opening" not in ex:
                continue
            src = key.split("|")[1]
            style = dict(lw=2.2, color="k") if src == "real" else dict(lw=1.2, alpha=0.9)
            ax.plot(ex["opening"], label=("REAL motion" if src == "real" else f"gain x{src[1:]}"), **style)
            env = ex["env"] if env is None else env
        if env is not None:
            ax2 = ax.twinx()
            ax2.fill_between(np.arange(len(env)), env, color="tab:gray", alpha=0.25, step="mid")
            ax2.set_yticks([])
        ax.set_ylabel(f"{r}: mouth opening\n(inter-ocular units)")
        ax.legend(loc="upper right", ncol=4, fontsize=8)
        ax.grid(alpha=0.25)
    axes[-1, 0].set_xlabel("video frame (25 fps); grey = speech loudness")
    fig.suptitle(f"{clip['name']} ({clip['group']})")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def landmark_check_image(path, extras, keys, size=384):
    """The most closed and the most open mouth of some panels with their 68 landmarks drawn: a human can see at a glance
    whether the detector found the lips (the whole landmark metric rests on it)."""
    import cv2
    tiles = []
    for key in keys:
        pk = (extras.get(key) or {}).get("peaks")
        if not pk:
            continue
        row = []
        for which in ("closed", "open"):
            fr, lm = pk[which]
            im = np.ascontiguousarray(fr.copy())
            for (x, y) in lm:
                cv2.circle(im, (int(round(x)), int(round(y))), 2, (0, 255, 0), -1, cv2.LINE_AA)
            im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
            cv2.putText(im, f"{key} {which}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
            row.append(im)
        tiles.append(np.concatenate(row, axis=1))
    if not tiles:
        return False
    cv2.imwrite(str(path), np.concatenate(tiles, axis=0)[..., ::-1])
    return True


def write_clip_video(path, tiles, renderers, sources, pcm):
    from qwen_avatar.preview import write_video
    write_video(path, grid_video(tiles, renderers, sources), pcm)


# ---------------------------------------------------------------- setup helpers

def reference_face(extractor, ref_path, face_box_text, size=512):
    """Landmarks of the avatar image itself -> (box_px, landmarks, problems). A given FACE_BOX is used for cropping
    but the landmarks of the reference are still computed inside it, so the sanity checks always run."""
    from PIL import Image
    img = np.asarray(Image.open(ref_path).convert("RGB").resize((size, size)))
    box = parse_box(face_box_text, "face_box") or tuple(extractor.detect_box(img).tolist())
    lm, conf, _ = extractor.frames(img[None], box)
    return np.asarray(box, np.float64), lm[0], check_reference_landmarks(lm[0], size) + (
        [f"low landmark confidence {conf[0]:.2f}"] if conf[0] < extractor.low_conf else [])


def fingerprints(paths) -> dict:
    from qwen_avatar.syncnet_eval import sha256_file
    return {str(p): (Path(p).stat().st_size, sha256_file(p)[:16]) for p in paths if p and Path(p).exists()}



# ---------------------------------------------------------------- main

def _load_models(a, dev):
    """The adapter engine (exactly as the service runs it), the full renderer, the narrow renderer -> render functions."""
    from qwen_avatar.emotion_preview import load_renderer
    from qwen_avatar.engine import AudioMotionEngine
    from qwen_avatar.train_emotion_renderer import Teacher
    engine = AudioMotionEngine(a.base, a.narrow, a.mimi, device=str(dev), warmup=False)
    teacher = Teacher(a.full, a.ref, None, dev, a.imtalker_dir, "none")          # full renderer, no blink composite
    D_narrow, _pack = load_renderer(a.narrow, dev)
    guard = None
    g = getattr(D_narrow, "range_guard", None)
    if g is not None:
        guard = (g[0].detach().cpu().numpy(), g[1].detach().cpu().numpy())
    renderers = {"full": lambda mo: DR._render_full(teacher, mo, dev),
                 "narrow": lambda mo: DR._render_narrow(D_narrow, mo)}
    return engine, renderers, guard


def _write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=json_default), encoding="utf-8")


def main(argv=None) -> int:
    a = _parse_args(argv)
    import torch
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    gains = parse_gains(a.gains, a.base_gain)
    watch = [a.base, a.narrow, a.full, a.ref, a.mimi, a.syncnet or None, str(Path(a.data) / "index.json") if a.data else None]
    before = fingerprints(watch)
    print(f"[F0b] gains {gains} (base {a.base_gain}) | adapter {Path(a.base).name} | device {dev}", flush=True)
    engine, renderers, guard = _load_models(a, dev)
    print(f"[F0b] engine gain at load {engine.gain:.3f} (the sweep overrides it per run and restores it)", flush=True)

    from qwen_avatar.face_metrics import LandmarkExtractor
    extractor = LandmarkExtractor(device=str(dev))
    box_px, ref_lm, problems = reference_face(extractor, a.ref, a.face_box)
    for p in problems:
        print(f"[F0b] WARNING reference landmarks: {p}", flush=True)
    mouth_frac = mouth_fraction_from_landmarks(ref_lm)
    proxy_box = parse_box(a.mouth_box, "mouth_box") or DR.MOUTH_BOX
    scorer = None
    if a.syncnet:
        try:
            from qwen_avatar.syncnet_eval import SyncNetScorer
            scorer = SyncNetScorer(a.syncnet, str(dev))
            print("[F0b] SyncNet loaded", flush=True)
        except Exception as e:                                           # noqa: BLE001
            print(f"[F0b] SyncNet unavailable ({e!r}): continuing WITHOUT it (the landmark part is unaffected)", flush=True)
    ctx = Ctx(extractor, box_px, proxy_box, mouth_frac, scorer)

    jobs = [j for j in collect_jobs(a) if j[2].size // STEP >= MIN_STEPS]
    if not jobs:
        raise SystemExit(f"[F0b] no clip with at least {MIN_STEPS} audio steps ({MIN_STEPS * 0.08:.0f} s)")
    lo, hi = real_range([j[3] for j in jobs])
    groups = [j[1] for j in jobs]
    video_ids = set(pick_video_clips(groups, a.videos))
    sources = [SR.gain_key(g) for g in gains] + ["real"]
    clips, extras_all, audios = [], [], []
    for i, job in enumerate(jobs):
        want = i in video_ids
        clip, extras, tiles, pcm, audio = process_clip(job, engine, renderers, dev, ctx, gains, lo, hi, guard, want, a.tile)
        clips.append(clip)
        extras_all.append(extras)
        audios.append(audio)
        s = {k: clip["panels"][k]["art"]["corr"]["hp_best_corr"] for k in clip["panels"]
             if isinstance(clip["panels"][k].get("art"), dict)}
        print(f"[F0b] {i + 1}/{len(jobs)} {clip['name']:30s} {clip['group']:11s} " + " ".join(
            f"{k.replace('|', ':')}={v:.2f}" for k, v in sorted(s.items())), flush=True)
        if want and tiles:
            write_clip_video(out / f"f0b_{i:02d}_{clip['group']}_{clip['name']}.mp4", tiles, RENDERERS, sources, pcm)
            plot_clip(out / f"f0b_{i:02d}_{clip['group']}_{clip['name']}_curves.png", clip, extras, gains, a.base_gain)
            if i == min(video_ids):
                landmark_check_image(out / "f0b_landmark_check.png", extras,
                                     [panel_name(r, s_) for r in RENDERERS for s_ in (SR.gain_key(a.base_gain), "real")])
        for ex in extras.values():                      # the big arrays are not needed after the plots
            ex.pop("peaks", None)
        free_cuda()
    attach_negative_controls(clips, extras_all, audios, ctx, groups)
    meta = {"adapter": str(a.base), "full": str(a.full), "narrow": str(a.narrow), "gains": gains, "base_gain": a.base_gain,
            "n_clips": len(clips), "device": str(dev), "syncnet": scorer is not None, "face_box_px": box_px.tolist(),
            "mouth_frac": list(mouth_frac), "proxy_box": list(proxy_box), "reference_problems": problems,
            "adapter_gain_at_load": engine.gain, "seconds": round(time.time() - t0, 1)}
    rep = SR.build_report(clips, meta, gains, a.base_gain)
    after = fingerprints(watch)
    rep["read_only"] = {"files": len(before), "unchanged": before == after}
    _write_json(out / "f0b_report.json", rep)
    (out / "f0b_report.md").write_text(SR.report_markdown(rep), encoding="utf-8")
    print("\n" + SR.report_markdown(rep), flush=True)
    if before != after:
        print("[F0b] ERROR: an input file changed during the run (it must not)", flush=True)
        return 2
    print(f"[F0b] report -> {out / 'f0b_report.json'} ({time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

