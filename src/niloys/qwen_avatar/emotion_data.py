"""Emotion dataset -> Qwen adapter training clips (QWEN_EMOTION_V1).

Input: the PersonaPlex/IMTalker emotion dataset (the one train_emotion_lora.ipynb used)

    DATASET/motion/<stem>.pt          [T, 32] IMTalker motion latents, 25 fps (from videos_512 crops)
    DATASET/videos_512/<stem>.mp4     the 512x512 / 25 fps crops (WITH their audio track)
    DATASET/audio/<stem>.npy          wav2vec features (PersonaPlex only: NOT usable here)
    optional raw audio: DATASET/{wav,raw_audio,audio_wav,audio}/<stem>.{wav,flac,mp3,m4a}

    stems like  M003_angry_level_2_018  (emotion word and speaker id parsed from the stem)

Why a new preparation (and not the PersonaPlex loader): the Qwen adapter is driven by the
streaming Mimi encoder (512-d latent + 8 sub-frame energies per 80 ms step), not wav2vec, so the
raw audio is re-encoded with EXACTLY the runtime feature path (features.encode_clips, one step per
call, bit-identical to MimiFeatureStream) and the same augmentation variants as the base adapter.

Identity: the dataset motions belong to the dataset speakers (MEAD actors), the adapter drives ONE
avatar (ref.jpeg). Every clip is retargeted into the avatar's motion distribution with the SAME
speaker's neutral statistics (PersonaPlex V3 used the same-speaker neutral frame as reference):

    m_avatar = mu_avatar + (m - mu_spk_neutral) * clamp(sd_avatar / sd_spk_neutral, 0.5, 2)

mu/sd_avatar = the base adapter's motion normalisation (= the avatar's teacher motion statistics).
A neutral clip lands on the avatar's neutral distribution; an emotional clip keeps only its
expression displacement (brows, eyes, mouth corners) -> the emotion transfers, the identity stays.

Output (OUT):
    <name>.feats.npy    float16 [V, n, 520]   Mimi features per augmentation variant
    <name>.motion.npy   float32 [n, 2, 32]    retargeted motion (2 frames per 80 ms step)
    <name>.raw.npy      float32 [n, 2, 32]    original motion (speaker identity), for diagnostics
    <name>.audio.npy    int16   [n*1920]      24 kHz audio (previews / test grids)
    <name>.speech.npy   bool    [n]           voiced steps
    index.json          clips (emotion, speaker, split), counts, offsets, retarget statistics, spec

    python -m qwen_avatar.emotion_data --dataset /workspace/emotion_dataset --out /workspace/qwen_emotion_data \
        --base runs/adapter/final.pt --mimi weights/mimi.safetensors
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

_NILOYS = str(Path(__file__).resolve().parent.parent)
if _NILOYS not in sys.path:
    sys.path.insert(0, _NILOYS)

from qwen_avatar import augment as AUG                                            # noqa: E402
from qwen_avatar.dataset import atomic_save_npy, atomic_write_text                 # noqa: E402
from qwen_avatar.emotion import (EMOTION_NAMES, NULL_IDX, NUM_EMOTIONS,             # noqa: E402
                                 compute_expression_offsets, file_sha256,
                                 parse_emotion_from_stem, parse_speaker_from_stem,
                                 retarget_motion, speaker_stats)
from qwen_avatar.features import (FEAT_DIM, SR, STEP, encode_clips, energy_db_np,  # noqa: E402
                                  load_audio, load_mimi_encoder)
from qwen_avatar.monitor import Log, fmt_s                                         # noqa: E402

AUDIO_DIRS = ("wav", "wavs", "raw_audio", "audio_wav", "audio_raw", "audio")
AUDIO_EXTS = (".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg")
VIDEO_DIRS = ("videos_512", "videos", "video")
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm")
FORMAT_VERSION = 1


# ---------------------------------------------------------------- discovery

def load_motion(path: Path) -> np.ndarray:
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        for k in ("motion", "motion_latents", "latents", "x", "full_motion"):
            if torch.is_tensor(obj.get(k)) or isinstance(obj.get(k), np.ndarray):
                obj = obj[k]
                break
        else:
            raise ValueError(f"{path.name}: no motion tensor in keys {list(obj)[:8]}")
    m = torch.as_tensor(obj).float()
    if m.ndim == 3 and m.shape[0] == 1:
        m = m[0]
    if m.ndim != 2 or m.shape[-1] != 32:
        raise ValueError(f"{path.name}: motion shape {tuple(m.shape)}, expected [T,32]")
    return m.numpy()


def find_audio_source(root: Path, stem: str):
    for d in AUDIO_DIRS:
        for ext in AUDIO_EXTS:
            p = root / d / f"{stem}{ext}"
            if p.exists():
                return p
    for d in VIDEO_DIRS:
        for ext in VIDEO_EXTS:
            p = root / d / f"{stem}{ext}"
            if p.exists():
                return p
    return None


def decode_audio(path: Path) -> np.ndarray:
    """-> mono float32 24 kHz. Containers (mp4 ...) go through ffmpeg, audio files soundfile first."""
    if path.suffix.lower() in AUDIO_EXTS:
        try:
            return load_audio(path, SR)
        except Exception:
            pass
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is needed to read the audio track of the videos (apt-get install ffmpeg)")
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR),
           "-f", "f32le", "-"]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {path.name}: {r.stderr.decode(errors='replace')[:300]}")
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def safe_name(stem: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in stem)


def speech_mask(pcm: np.ndarray, n: int, rel_db: float = 35.0, abs_db: float = -55.0) -> np.ndarray:
    """Voiced 80 ms steps: step energy above max(abs_db, clip peak - rel_db)."""
    e = energy_db_np(pcm[: n * STEP]).max(axis=-1)          # [n] loudest sub-frame of each step
    thr = max(abs_db, float(np.percentile(e, 98)) - rel_db)
    return e > thr


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="emotion dataset root (motion/ + videos_512/ or raw audio)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", required=True, help="base Qwen audio adapter (final.pt): avatar stats + feature spec")
    ap.add_argument("--mimi", required=True, help="weights/mimi.safetensors (the adapter's Mimi)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--retarget", default="mean", choices=["std", "mean", "none"],
                    help="mean (default, as the PersonaPlex reference): avatar_mean + (m - speaker neutral mean), "
                         "expression displacement kept unscaled. std rescales every dim by avatar_std/speaker_std, "
                         "which shrinks brow/eye dims and inflates pose dims")
    ap.add_argument("--retarget_clamp", type=float, nargs=2, default=(0.5, 2.0))
    ap.add_argument("--n_aug", type=int, default=-1,
                    help="random augmentation variants; -1 = the base adapter's variants")
    ap.add_argument("--val_pct", type=float, default=4.0, help="held-out clips (hash of the stem)")
    ap.add_argument("--min_steps", type=int, default=12, help="drop clips shorter than this (x 80 ms)")
    ap.add_argument("--max_clips", type=int, default=0, help="0 = all (debug: a subset)")
    ap.add_argument("--emotions", default="", help="comma list to keep (default: all six)")
    ap.add_argument("--unknown_as_neutral", action="store_true",
                    help="stems without an emotion word count as neutral (PersonaPlex default); "
                         "default: skipped")
    ap.add_argument("--max_len_mismatch", type=float, default=0.25,
                    help="drop a clip whose audio and motion durations differ by more than this (s)")
    ap.add_argument("--batch_clips", type=int, default=16, help="clips encoded together (x variants rows)")
    ap.add_argument("--workers", type=int, default=8, help="parallel audio decoders")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="recompute features that already exist")
    ap.add_argument("--log", default="")
    a = ap.parse_args()

    root, out = Path(a.dataset), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Log(a.log or str(out / "prepare.log"), prefix="[emotion-data] ")
    if not (root / "motion").is_dir():
        raise SystemExit(f"{root}/motion not found: is --dataset the emotion dataset root?")

    base = torch.load(a.base, map_location="cpu", weights_only=False)
    af = base.get("audio_features") or {}
    if not af:
        raise SystemExit(f"{a.base} is not the Qwen audio adapter (no audio_features)")
    av_mean = base["model"]["motion_mean"].float()
    av_std = base["model"]["motion_std"].float()
    mimi_sha = file_sha256(a.mimi)
    if af.get("mimi_sha256") and af["mimi_sha256"] != mimi_sha:
        raise SystemExit(f"{a.mimi} (sha {mimi_sha[:12]}) is not the Mimi the base adapter was trained "
                         f"with ({af['mimi_sha256'][:12]}): features would not match the runtime")
    if a.n_aug >= 0:
        variants = AUG.variant_names(a.n_aug)
    else:
        variants = list(af.get("variants") or AUG.variant_names(2))
    keep = None
    if a.emotions.strip():
        from qwen_avatar.emotion import emotion_index
        keep = {emotion_index(e) for e in a.emotions.split(",") if e.strip()}

    # ---- pass 1: motions + labels
    files = sorted((root / "motion").glob("*.pt"))
    if a.max_clips > 0:
        rng0 = np.random.default_rng(a.seed)
        files = [files[i] for i in sorted(rng0.choice(len(files), min(a.max_clips, len(files)), replace=False))]
    log(f"{len(files)} motion files in {root}/motion")
    clips, skipped = [], {"no_emotion": 0, "filtered": 0, "no_audio": 0, "bad_motion": 0, "short": 0}
    for p in files:
        stem = p.stem
        eid = parse_emotion_from_stem(stem)
        if eid is None:
            if not a.unknown_as_neutral:
                skipped["no_emotion"] += 1
                continue
            eid = 0
        if keep is not None and eid not in keep:
            skipped["filtered"] += 1
            continue
        src = find_audio_source(root, stem)
        if src is None:
            skipped["no_audio"] += 1
            continue
        try:
            m = load_motion(p)
        except Exception as e:                     # noqa: BLE001
            skipped["bad_motion"] += 1
            log(f"skip {stem}: {e}")
            continue
        if m.shape[0] // 2 < a.min_steps:
            skipped["short"] += 1
            continue
        clips.append({"stem": stem, "name": safe_name(stem), "emotion": int(eid),
                      "speaker": parse_speaker_from_stem(stem), "src": src, "motion": m})
    if not clips:
        raise SystemExit(f"no usable clips (skipped: {skipped}). Raw audio is needed: the videos_512/*.mp4 "
                         "audio track or wav files next to motion/")
    log(f"{len(clips)} clips usable, skipped {skipped}")

    stats = speaker_stats([(c["emotion"], c["speaker"], c["motion"]) for c in clips])
    if stats["speakers"]:
        log(f"speaker neutral stats: {len(stats['speakers'])} speakers, global neutral frames "
            f"{stats['global'][2]}; retarget={a.retarget}")
    else:
        log(f"no speaker ids in the file names: a single face actor is assumed, so the GLOBAL "
            f"neutral statistics ({stats['global'][2]} neutral frames) are the per-speaker ones; "
            f"retarget={a.retarget}")

    # Size of the retarget shift (avatar mean - the dataset's neutral mean), per dim in avatar-std units. A
    # small shift = the dataset's neutral face and the avatar's neutral live in the same motion space, so
    # the teacher renderer (trained on raw dataset latents) and the student (fed avatar-space motion)
    # see the same kind of motion. A large shift means the two spaces differ a lot: logged, never hidden.
    _g_mu = stats["global"][0].float()
    _shift = (av_mean - _g_mu).abs() / av_std.clamp_min(1e-4)
    shift_info = {"rms_std_units": float(_shift.pow(2).mean().sqrt()), "max_std_units": float(_shift.max()),
                  "norm": float((av_mean - _g_mu).norm())}
    log(f"retarget shift (avatar mean - dataset neutral mean): norm {shift_info['norm']:.2f}, per-dim RMS "
        f"{shift_info['rms_std_units']:.2f} avatar-std, max {shift_info['max_std_units']:.2f} avatar-std")
    if shift_info["rms_std_units"] > 1.0:
        log("WARNING: the dataset's neutral face is far from the avatar's own neutral motion (> 1 avatar-std RMS). "
            "The expression offsets are still exact (differences), but check that the dataset frames really show "
            "THIS avatar before trusting the renderer stages.")

    # ---- pass 2: audio, alignment, retarget, features
    spec = {"variants": variants, "feat_dim": FEAT_DIM, "mimi_sha256": mimi_sha, "mimi": str(a.mimi),
            "format": FORMAT_VERSION}
    old = {}
    if (out / "index.json").exists():
        try:
            old = json.loads((out / "index.json").read_text())
        except Exception:                          # noqa: BLE001
            old = {}
    stale = (old.get("spec") or {}).get("variants") != variants or \
        (old.get("spec") or {}).get("mimi_sha256") != mimi_sha
    if stale and old:
        log("feature spec changed (variants or Mimi): every clip is re-encoded")
    force = a.force or stale

    def _decode(c):
        try:
            return c, decode_audio(c["src"]), None
        except Exception as e:                     # noqa: BLE001
            return c, None, str(e)

    mimi = None
    todo_feats, ready = [], []
    mism = []
    t0 = time.time()
    with ThreadPoolExecutor(max(1, a.workers)) as pool:
        for c, pcm, err in pool.map(_decode, clips):
            if pcm is None:
                skipped["no_audio"] += 1
                log(f"skip {c['stem']}: {err}")
                continue
            T = c["motion"].shape[0]
            n = min(T // 2, pcm.size // STEP)
            d = abs(T / 25.0 - pcm.size / SR)
            if d > a.max_len_mismatch:
                mism.append(c["stem"])
                continue
            if n < a.min_steps:
                skipped["short"] += 1
                continue
            raw = c["motion"][: 2 * n].reshape(n, 2, 32).astype(np.float32)
            rt = retarget_motion(torch.from_numpy(raw.reshape(-1, 32)), c["speaker"], stats, av_mean, av_std,
                                 a.retarget, a.retarget_clamp).numpy().reshape(n, 2, 32).astype(np.float32)
            pcm = pcm[: n * STEP].astype(np.float32)
            nm = c["name"]
            atomic_save_npy(out / f"{nm}.motion.npy", rt)
            atomic_save_npy(out / f"{nm}.raw.npy", raw)
            atomic_save_npy(out / f"{nm}.audio.npy", (np.clip(pcm, -1, 1) * 32767).astype(np.int16))
            atomic_save_npy(out / f"{nm}.speech.npy", speech_mask(pcm, n))
            c.update(n=int(n), retargeted=rt)
            ready.append(c)
            fp = out / f"{nm}.feats.npy"
            ok = False
            if fp.exists() and not force:
                try:
                    f = np.load(fp, mmap_mode="r")
                    ok = f.shape[0] == len(variants) and f.shape[1] == n
                except Exception:                  # noqa: BLE001
                    ok = False
            if not ok:
                todo_feats.append((c, pcm))
    if mism:
        log(f"dropped {len(mism)} clips whose audio/motion durations differ > {a.max_len_mismatch}s "
            f"(e.g. {mism[:3]})")
    log(f"{len(ready)} clips aligned in {fmt_s(time.time() - t0)}; {len(todo_feats)} need Mimi features")

    if todo_feats:
        mimi = load_mimi_encoder(a.mimi, a.device)
        todo_feats.sort(key=lambda t: t[1].size)
        per = max(1, a.batch_clips)
        t1, done, sec = time.time(), 0, 0.0
        total = sum(p.size for _, p in todo_feats) / SR
        for g0 in range(0, len(todo_feats), per):
            group = todo_feats[g0:g0 + per]
            rows, spans = [], []
            for c, pcm in group:
                x = torch.from_numpy(pcm).to(a.device)
                rng = np.random.default_rng([a.seed, zlib.crc32(c["name"].encode())])
                spans.append((c, len(rows)))
                rows += [AUG.apply_variant(v, x, rng) for v in variants]
            n_max = max(r.numel() for r in rows)
            batch = torch.zeros(len(rows), n_max, device=a.device)
            for j, r in enumerate(rows):
                batch[j, :r.numel()] = r                          # zero padding at the END only
            with torch.no_grad():
                feats = encode_clips(mimi, batch)                 # == runtime MimiFeatureStream
            for c, r0 in spans:
                f = feats[r0:r0 + len(variants), : c["n"]]
                assert f.shape[1] == c["n"], (f.shape, c["n"])
                atomic_save_npy(out / f"{c['name']}.feats.npy", f.to(torch.float16).cpu().numpy())
                sec += c["n"] * 0.08
            done += len(group)
            if done % (per * 10) == 0 or done == len(todo_feats):
                el = time.time() - t1
                log(f"features {done}/{len(todo_feats)} clips, {sec / 60:.1f}/{total / 60:.1f} min audio x "
                    f"{len(variants)} variants, {sec / max(el, 1e-6):.1f}x real time")

    # ---- offsets in avatar space + index
    offs = compute_expression_offsets([(c["emotion"], c["speaker"], c["retargeted"].reshape(-1, 32))
                                       for c in ready if not is_val(c["name"], a.val_pct)])
    counts = {EMOTION_NAMES[e]: 0 for e in range(NUM_EMOTIONS)}
    for c in ready:
        counts[EMOTION_NAMES[c["emotion"]]] += 1
    index = {
        "format": FORMAT_VERSION, "dataset": str(root), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "spec": spec, "base": {"path": str(a.base), "sha256": file_sha256(a.base), "step": base.get("step")},
        "retarget": {"mode": a.retarget, "clamp": list(a.retarget_clamp), "shift": shift_info,
                     "avatar_mean": av_mean.tolist(), "avatar_std": av_std.tolist(),
                     "speakers": {k: {"mean": v[0].tolist(), "std": v[1].tolist(), "frames": v[2]}
                                  for k, v in stats["speakers"].items()},
                     "global": {"mean": stats["global"][0].tolist(), "std": stats["global"][1].tolist(),
                                "frames": stats["global"][2]}},
        "offsets": {"peak": offs["peak"].tolist(), "mean": offs["mean"].tolist(),
                    "consistency": {EMOTION_NAMES[k]: v for k, v in offs["consistency"].items()},
                    "space": "avatar (retargeted)"},
        "val_pct": a.val_pct, "counts": counts, "skipped": skipped, "len_mismatch": len(mism),
        "clips": [{"name": c["name"], "stem": c["stem"], "emotion": c["emotion"], "speaker": c["speaker"],
                   "n": c["n"], "val": bool(is_val(c["name"], a.val_pct))} for c in ready],
    }
    atomic_write_text(out / "index.json", json.dumps(index, indent=1))
    hrs = sum(c["n"] for c in ready) * 0.08 / 3600
    nval = sum(1 for c in index["clips"] if c["val"])
    log(f"done: {len(ready)} clips ({hrs:.2f} h), val {nval}, counts {counts} -> {out}/index.json")
    norms = {EMOTION_NAMES[e]: round(float(offs['peak'][e].norm()), 3) for e in range(1, NUM_EMOTIONS)}
    log(f"expression offsets (avatar space, peak |offset|): {norms}; consistency "
        f"{ {k: round(v, 2) for k, v in index['offsets']['consistency'].items()} }")


def is_val(name: str, val_pct: float) -> bool:
    return (zlib.crc32(name.encode()) % 10000) < val_pct * 100


def load_index(data) -> dict:
    p = Path(data) / "index.json"
    if not p.exists():
        raise SystemExit(f"{p} not found: run python -m qwen_avatar.emotion_data first")
    return json.loads(p.read_text())


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
