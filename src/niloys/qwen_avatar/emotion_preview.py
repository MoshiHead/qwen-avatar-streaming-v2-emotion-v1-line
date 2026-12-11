"""Emotion test grids through the exact runtime path (QWEN_EMOTION_V1).

    audio -> Mimi features (features.encode_clips == the runtime MimiFeatureStream)
          -> context stack -> EmotionMotionStudent (2 rows [null, emotion], guidance)
          -> motion gain (the sampler's running-mean gain) -> + optional display offset
          -> DistilledRenderer (learned blink phase) -> 2x3 grid MP4 with the audio

The same as PersonaPlex's test grids (one panel per emotion, all driven by the SAME audio), so a
neutral test sentence shows whether the emotion comes from the label and not from the voice.

    python -m qwen_avatar.emotion_preview --base weights/adapter/final.pt \
        --emotion runs/emotion/emotion_adapter.pt --renderer weights/renderer_narrow.pt \
        --mimi weights/mimi.safetensors --wav test.wav --out grid.mp4 [--cfg 1.5 --strength 1 --offset 0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

_NILOYS = str(Path(__file__).resolve().parent.parent)
if _NILOYS not in sys.path:
    sys.path.insert(0, _NILOYS)

from qwen_avatar.emotion import (EMOTION_NAMES, NULL_IDX, emotion_index, emotion_name,  # noqa: E402
                                 load_emotion_student, offset_table, eased_offset)
from qwen_avatar.features import STEP, encode_clips, load_audio, load_mimi_encoder, stack_context  # noqa: E402

GRID_EMOTIONS = [0, 1, 2, 3, 4, 5]


def load_renderer(path, device):
    from student.renderer import build as build_renderer
    pack = torch.load(str(path), map_location="cpu", weights_only=False)
    D = build_renderer(**pack["cfg"])
    D.load_state_dict(pack["model"])
    D = D.to(device).float().eval()
    for p in D.parameters():
        p.requires_grad_(False)
    g = (pack.get("emotion_renderer") or {}).get("range_guard")      # QWEN_EMOTION_V4: the runtime applies it too
    D.range_guard = tuple(torch.tensor(x, dtype=torch.float32, device=device) for x in g) if g else None
    return D, pack


def apply_gain(pred_n: torch.Tensor, gain: float) -> torch.Tensor:
    """The try19 sampler's motion gain, step by step: mu <- 0.99 mu + 0.01 x_t,
    x_t <- mu + (x_t - mu) * gain. pred_n [B, n, 2, 32] (normalized)."""
    if gain == 1.0:
        return pred_n
    out = torch.empty_like(pred_n)
    mu = None
    for t in range(pred_n.shape[1]):
        cur = pred_n[:, t:t + 1].mean(dim=1, keepdim=True)
        mu = cur if mu is None else 0.99 * mu + 0.01 * cur
        out[:, t:t + 1] = mu + (pred_n[:, t:t + 1] - mu) * gain
    return out


@torch.no_grad()
def audio_features(mimi, pcm: np.ndarray, L: int, device) -> torch.Tensor:
    """pcm float32 24 kHz -> [n + L, 520] features: the clip plus L steps of silence (the
    lookahead flush of AudioMotionEngine.run_clip)."""
    n = pcm.size // STEP
    x = np.concatenate([pcm[: n * STEP].astype(np.float32), np.zeros(L * STEP, np.float32)])
    return encode_clips(mimi, torch.from_numpy(x).to(device)[None])[0]


@torch.no_grad()
def motions_for_feats(model, feats: torch.Tensor, k: int, L: int, pad, emotions, cfg: float = 1.0,
                      strength: float = 1.0, gain: float = 1.0, offset: float = 0.0,
                      offsets: torch.Tensor | None = None) -> torch.Tensor:
    """feats [n+L, 520] -> raw motion [E, 2n, 32] for every emotion id (6 = original adapter)."""
    device = feats.device
    x = stack_context(feats.float(), k, [float(v) for v in pad])                # [n+L, F*(k+1)]
    E = len(emotions)
    ids = torch.tensor([int(e) for e in emotions], device=device)
    st = model.init_state(E, device, torch.float32)
    outs = []
    for t in range(x.shape[0]):
        outs.append(model.step_ids(x[t:t + 1].expand(E, -1), st, ids, cfg=cfg, strength=strength))
    # The live sampler's running-mean gain starts at the FIRST step (the L warm-up steps included) and
    # the first L outputs are dropped afterwards, so do the same here: gain over the whole run, then [L:].
    pred = apply_gain(torch.stack(outs, 1), gain)[:, L:]                 # [E, n, 2, 32] normalized
    raw = model.denorm_motion(pred).reshape(E, -1, 32)
    if offset and offsets is not None:
        tgt = float(offset) * offsets.to(device)[ids]                      # [E,32]
        raw = raw + eased_offset(tgt, raw.shape[1] // 2)[:, :raw.shape[1]].to(raw.dtype)
    return raw


@torch.no_grad()
def render_motion(D, motion: torch.Tensor, start: int = 0, chunk: int = 32) -> torch.Tensor:
    """[F, 32] raw motion -> [F, 3, 512, 512] float [0,1] (with the learned blink phase)."""
    blink = int(getattr(D.cfg, "blink_len", 0) or 0)
    out = []
    for i in range(0, motion.shape[0], chunk):
        m = motion[i:i + chunk].to(next(D.parameters()).device, torch.float32)
        g = getattr(D, "range_guard", None)
        if g is not None:
            m = torch.max(torch.min(m, g[1]), g[0])
        if blink > 0:
            ph = (torch.arange(m.shape[0], device=m.device) + start + i) % blink
            out.append(D(m, ph).float().cpu())
        else:
            out.append(D(m).float().cpu())
    return torch.cat(out)


def _label(img: np.ndarray, text: str) -> np.ndarray:
    try:
        import cv2
    except Exception:                       # noqa: BLE001
        return img
    img = np.ascontiguousarray(img)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


@torch.no_grad()
def grid_frames(D, motions: torch.Tensor, labels, cols: int = 3, tile: int = 256) -> np.ndarray:
    """motions [E, F, 32] -> uint8 [F, rows*tile, cols*tile, 3]."""
    import torch.nn.functional as F
    E, Fn, _ = motions.shape
    rows = (E + cols - 1) // cols
    grid = np.zeros((Fn, rows * tile, cols * tile, 3), np.uint8)
    for e in range(E):
        fr = render_motion(D, motions[e])
        if tile != fr.shape[-1]:
            fr = F.interpolate(fr, size=(tile, tile), mode="bilinear", align_corners=False, antialias=True)
        u8 = fr.clamp(0, 1).mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
        r, c = divmod(e, cols)
        for i in range(Fn):
            grid[i, r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] = _label(u8[i], labels[e])
    return grid


RAW_SANITY_MAX = 30.0      # generous raw-motion bound for the grids (the gate uses the base adapter
                          # + expression offsets; this is only a last-resort diagnostic for previews)


def motion_sanity(model, raw: torch.Tensor, labels, clamp: float = 0.0):
    """Runaway detector for the grids: per-panel max |normalized motion| (informational) and max
    RAW motion (what the renderer receives). A panel is marked UNSTABLE only if the raw motion is
    non-finite or beyond RAW_SANITY_MAX; the real stability gate is test_emotion/diagnose_emotion.

    When a normalized clamp is active it also reports the fraction of motion values sitting AT the
    clamp: that is the expression the clamp is cutting, and it is only meaningful when the raw
    motion is inside the renderer-safe range (then the clamp clips peaks for no reason).
    Returns (ok, lines); bad panels are marked UNSTABLE in their label."""
    norm = model.norm_motion(raw.float())
    lines, ok = [], True
    for i, lb in enumerate(labels):
        nmx = float(norm[i].abs().max())
        rmx = float(raw[i].abs().max())
        bad = (not torch.isfinite(raw[i]).all()) or rmx > RAW_SANITY_MAX
        ok = ok and not bad
        line = f"[emotion-preview] {lb}: max|motion|={nmx:.2f} raw|max|={rmx:.2f}"
        if clamp > 0:
            cut = float((norm[i].abs() >= clamp * 0.995).float().mean()) * 100.0
            line += f" clipped={cut:.1f}%"
            if cut >= 1.0:
                line += " (CLIPPED by the normalized clamp -- see --clamp)"
        lines.append(line + ("  <-- UNSTABLE" if bad else ""))
        if bad:
            labels[i] = lb + " UNSTABLE"
    return ok, lines


@torch.no_grad()
def make_grid_video(model, base_pack, D, mimi, wav, out_path, emotions=None, cfg: float = 1.5,
                    strength: float = 1.0, offset: float = 0.0, gain: float | None = None,
                    max_seconds: float = 12.0, cols: int = 3, tile: int = 256, device="cuda") -> Path:
    from qwen_avatar.preview import write_video
    af = base_pack["audio_features"]
    k, L = int(af["context"]), int(af["lookahead"])
    g = float(base_pack.get("suggested_gain", 1.0)) if gain is None else float(gain)
    pcm = load_audio(wav) if not isinstance(wav, np.ndarray) else wav.astype(np.float32)
    pcm = pcm[: int(max_seconds * 24000)]
    emotions = list(GRID_EMOTIONS if emotions is None else emotions)
    feats = audio_features(mimi, pcm, L, device)
    offs = offset_table(model) if offset else None
    mot = motions_for_feats(model, feats, k, L, af["pad"], emotions, cfg, strength, g, offset, offs)
    labels = [f"{emotion_name(e)}  cfg {cfg:g}" if e != NULL_IDX else "original" for e in emotions]
    sane, lines = motion_sanity(model, mot, labels, float(getattr(model, "rt_clamp", 0.0)))
    for ln in lines:
        print(ln, flush=True)
    if not sane:
        print("[emotion-preview] WARNING: motion runaway detected -- frames may be flat or missing; "
              "do not stream this pack (see qwen_avatar.diagnose_emotion)", flush=True)
    frames = grid_frames(D, mot, labels, cols=cols, tile=tile)
    n = frames.shape[0]
    flat = int((frames.std(axis=(1, 2, 3)) < 2.0).sum())
    if flat:
        print(f"[emotion-preview] WARNING: {flat}/{n} rendered frames are (near-)flat -- "
              "the renderer saturated on out-of-range motion", flush=True)
    pcm16 = (np.clip(pcm[: n * 960], -1, 1) * 32767).astype(np.int16)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return write_video(out_path, frames, pcm16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base Qwen audio adapter (final.pt)")
    ap.add_argument("--emotion", required=True, help="emotion adapter pack (emotion_adapter.pt)")
    ap.add_argument("--renderer", required=True, help="distilled renderer (renderer_narrow.pt / renderer_early.pt / renderer_emotion_final.pt)")
    ap.add_argument("--mimi", required=True)
    ap.add_argument("--wav", required=True, action="append")
    ap.add_argument("--out", default="emotion_grid.mp4", help="file (one wav) or directory")
    ap.add_argument("--emotions", default="neutral,happy,sad,angry,surprise,disgust")
    ap.add_argument("--cfg", default="",
                    help="emotion guidance; a comma list renders each one (default: the pack's)")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--offset", default="0",
                    help="additive data-driven expression offset; a comma list renders each one")
    ap.add_argument("--gain", type=float, default=None)
    ap.add_argument("--clamp", type=float, default=None,
                    help="override the pack's normalized motion clamp (0 = off, e.g. 12 = looser)")
    ap.add_argument("--no-clamp", action="store_true", help="shorthand for --clamp 0")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    clamp = 0.0 if a.no_clamp else a.clamp
    model, _cfg, base_pack, epack = load_emotion_student(a.base, a.emotion, dev, motion_clamp=clamp)

    def _floats(text, default):
        vals = [float(v) for v in str(text).split(",") if str(v).strip()]
        return vals or [float(default)]

    cfgs = _floats(a.cfg, (epack.get("defaults") or {}).get("cfg_scale", 1.5))
    offs = _floats(a.offset, 0.0)
    D, _ = load_renderer(a.renderer, dev)
    mimi = load_mimi_encoder(a.mimi, dev)
    emos = [emotion_index(e) for e in a.emotions.split(",") if e.strip()]
    multi = len(a.wav) > 1 or len(cfgs) > 1 or len(offs) > 1
    for cfg in cfgs:
        for offset in offs:
            for w in a.wav:
                out = Path(a.out)
                if multi or out.suffix == "":
                    out.mkdir(parents=True, exist_ok=True)
                    tag = f"{Path(w).stem}_emotions_cfg{cfg:g}"
                    if clamp is not None:
                        tag += f"_clamp{float(clamp):g}"
                    if offset:
                        tag += f"_off{offset:g}"
                    out = out / f"{tag}.mp4"
                p = make_grid_video(model, base_pack, D, mimi, w, out, emos, cfg, a.strength, offset,
                                    a.gain, a.seconds, device=dev)
                print(f"[emotion-preview] {w} -> {p}", flush=True)


if __name__ == "__main__":
    main()
