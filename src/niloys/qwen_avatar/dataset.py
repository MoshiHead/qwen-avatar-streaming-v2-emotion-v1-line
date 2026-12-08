"""Dataset layout helpers (torch-free): session listing, the stable train/val split, summaries.

A dataset directory (DATA) holds, per teacher session NAME (s<shard>_<index>, or the older s<index>):

    NAME.json          metadata; written LAST, so its presence marks a complete session
    NAME.audio.npy     int16 [steps*1920]   assistant audio, 24 kHz
    NAME.motion.npy    f32 [steps, 2, 32]   teacher motion (what the live server displays)
    NAME.helium.npy    f16 [steps, 4096]    PersonaPlex hidden state that produced it (optional)
    NAME.speech.npy    bool [steps]         assistant speaking (RMS gate)
    NAME.user_rms.npy  f32 [steps]          user input level
    NAME.feats.npy     f16 [V, steps, 520]  student input features (extract_features)
    features.json      feature spec (variant names, Mimi checksum)
    gen_config.json    how the teacher ran

The validation split is decided by a hash of the session name, so it never changes when more
data is generated or when a run is resumed.
"""
from __future__ import annotations

import json
import os
import re
import zlib
from pathlib import Path

STEP_S = 0.08
SESSION_RE = re.compile(r"^s\d+(?:_\d+)?$")


def list_sessions(data) -> list[str]:
    """Names of COMPLETE sessions (their .json exists), sorted."""
    data = Path(data)
    if not data.is_dir():
        return []
    return sorted(p.name[:-5] for p in data.iterdir()
                  if p.name.endswith(".json") and SESSION_RE.match(p.name[:-5]))


def is_val(name: str, val_pct: float) -> bool:
    """Stable held-out split: crc32(name) decides, independent of how many sessions exist."""
    return (zlib.crc32(name.encode()) % 10000) < val_pct * 100.0


def split(names, val_pct: float):
    val = [n for n in names if is_val(n, val_pct)]
    train = [n for n in names if not is_val(n, val_pct)]
    if not val and len(train) > 1:          # tiny datasets: keep at least one held-out session
        val = [train.pop()]
    return train, val


def read_meta(data, name) -> dict:
    try:
        return json.loads((Path(data) / f"{name}.json").read_text())
    except Exception:
        return {}


def speech_hours(data) -> float:
    return sum(read_meta(data, n).get("speech_s", 0.0) for n in list_sessions(data)) / 3600.0


def summary(data, n_variants: int | None = None) -> dict:
    """Counts used by the notebooks' progress cells and by the training log."""
    data = Path(data)
    names = list_sessions(data)
    steps = speech = 0.0
    feats = helium = 0
    for n in names:
        m = read_meta(data, n)
        steps += m.get("steps", 0)
        speech += m.get("speech_s", 0.0)
        helium += (data / f"{n}.helium.npy").exists()
        feats += (data / f"{n}.feats.npy").exists()
    size = 0
    if data.is_dir():
        for p in data.iterdir():
            try:
                size += p.stat().st_size
            except OSError:
                pass
    spec = {}
    if (data / "features.json").exists():
        try:
            spec = json.loads((data / "features.json").read_text())
        except Exception:
            spec = {}
    return {"sessions": len(names), "hours_total": steps * STEP_S / 3600.0,
            "hours_speech": speech / 3600.0, "with_helium": helium, "with_features": feats,
            "feature_variants": spec.get("variants"), "disk_gb": size / 1e9}


def atomic_write_text(path, text: str) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def atomic_save_npy(path, arr) -> None:
    """np.save to a temp file, then rename: a crash never leaves a truncated array behind."""
    import numpy as np
    path = Path(path)
    tmp = path.with_name(path.name[:-4] + f".tmp{os.getpid()}.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="dataset summary")
    ap.add_argument("data")
    ap.add_argument("--val_pct", type=float, default=5.0)
    a = ap.parse_args()
    s = summary(a.data)
    tr, va = split(list_sessions(a.data), a.val_pct)
    s.update(train_sessions=len(tr), val_sessions=len(va))
    print(json.dumps(s, indent=1))
