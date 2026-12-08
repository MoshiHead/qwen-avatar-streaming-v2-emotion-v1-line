"""Dataset audio -> student input features, several augmented variants per session.

    python -m qwen_avatar.extract_features --data DATA --mimi weights/mimi.safetensors [--n_aug 2]
        [--shard K --num_shards N]           (python -m qwen_avatar.launch_features: one per GPU)

Writes DATA/<session>.feats.npy  float16 [V, steps, 520]  (variant order in DATA/features.json).
Idempotent and resumable: a session whose feature file already holds the requested variants
is skipped, files are written atomically, and shard K only handles sessions i with i % N == K.
The augmentation of a session depends only on its name and --seed, never on the shard layout.
features.json records the Mimi checkpoint's sha256: training refuses features made with a
different Mimi than the one the runtime service loads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from qwen_avatar import augment as AUG
from qwen_avatar.dataset import atomic_save_npy, atomic_write_text, list_sessions
from qwen_avatar.features import FEAT_DIM, MIMI_DIM, N_SUB, ENERGY_FLOOR_DB, encode_clips, load_mimi_encoder
from qwen_avatar.monitor import Log, fmt_s


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def feature_spec(n_aug: int, mimi_path: str, mimi_sha: str) -> dict:
    return {"variants": AUG.variant_names(n_aug), "feat_dim": FEAT_DIM, "mimi_dim": MIMI_DIM,
            "sub_frames": N_SUB, "energy_floor_db": ENERGY_FLOOR_DB, "mimi": str(mimi_path),
            "mimi_sha256": mimi_sha}


def has_features(data: Path, name: str, n_variants: int) -> bool:
    p = data / f"{name}.feats.npy"
    if not p.exists():
        return False
    try:
        return np.load(p, mmap_mode="r").shape[0] == n_variants
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mimi", required=True)
    ap.add_argument("--n_aug", type=int, default=2, help="random augmentations besides clean+gated")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--batch_sessions", type=int, default=8,
                    help="sessions encoded together (x variants = batch rows)")
    ap.add_argument("--log", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    log = Log(a.log, prefix=f"[features {a.shard}/{a.num_shards}] ")

    data = Path(a.data)
    sha = file_sha256(a.mimi)
    spec = feature_spec(a.n_aug, a.mimi, sha)
    names = spec["variants"]
    old = {}
    if (data / "features.json").exists():
        try:
            old = json.loads((data / "features.json").read_text())
        except Exception:
            old = {}
    if old.get("mimi_sha256") and old["mimi_sha256"] != sha and not a.force:
        raise SystemExit(f"existing features were made with Mimi {old['mimi_sha256'][:12]}, this is "
                         f"{sha[:12]}; pass --force to recompute everything with this Mimi")
    if old.get("variants") and old["variants"] != names and not a.force:
        log(f"variants change {old['variants']} -> {names}: sessions will be recomputed")
    atomic_write_text(data / "features.json", json.dumps(spec, indent=1))

    sessions = list_sessions(data)
    mine = [n for i, n in enumerate(sessions) if i % a.num_shards == a.shard]
    todo = [n for n in mine if a.force or not has_features(data, n, len(names))]
    log(f"{len(sessions)} sessions in dataset, {len(mine)} in this shard, {len(todo)} to do, "
        f"variants={names}, mimi sha256 {sha[:12]}, device {a.device}")
    if not todo:
        log("nothing to do")
        return
    mimi = load_mimi_encoder(a.mimi, a.device)
    # Similar lengths share a batch (less padding); every row is one (session, variant).
    lengths = {n: int(np.load(data / f"{n}.audio.npy", mmap_mode="r").shape[0]) // 1920 for n in todo}
    todo.sort(key=lambda n: lengths[n])
    per = max(1, a.batch_sessions)
    total_s = sum(lengths.values()) * 0.08
    t0 = time.time()
    audio_s = 0.0
    done = 0
    for g0 in range(0, len(todo), per):
        group = todo[g0:g0 + per]
        rows, spans = [], []
        for name in group:
            steps = lengths[name]
            pcm = np.load(data / f"{name}.audio.npy")[: steps * 1920].astype(np.float32) / 32768.0
            x = torch.from_numpy(pcm).to(a.device)
            rng = np.random.default_rng([a.seed, zlib.crc32(name.encode())])
            spans.append((name, steps, len(rows)))
            rows += [AUG.apply_variant(v, x, rng) for v in names]
        n_max = max(r.numel() for r in rows)
        batch = torch.zeros(len(rows), n_max, device=a.device)
        for j, r in enumerate(rows):
            batch[j, :r.numel()] = r                      # zero padding at the END only
        feats = encode_clips(mimi, batch)                 # one step per call == runtime
        for name, steps, r0 in spans:
            f = feats[r0:r0 + len(names), :steps]
            assert f.shape[1] == steps, (f.shape, steps)
            atomic_save_npy(data / f"{name}.feats.npy", f.to(torch.float16).cpu().numpy())
            audio_s += steps * 0.08
        done += len(group)
        el = time.time() - t0
        eta = el / max(audio_s, 1e-6) * (total_s - audio_s)
        log(f"{done}/{len(todo)} sessions, {audio_s / 3600:.2f}/{total_s / 3600:.2f} h audio x "
            f"{len(names)} variants, {audio_s / max(el, 1e-6):.1f}x real time, elapsed {fmt_s(el)}, "
            f"ETA {fmt_s(eta)}")
    log(f"done: {len(todo)} sessions in {fmt_s(time.time() - t0)}")


if __name__ == "__main__":
    main()
