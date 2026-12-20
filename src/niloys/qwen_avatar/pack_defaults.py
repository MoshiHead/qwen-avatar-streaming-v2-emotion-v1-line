"""Write a COPY of an emotion pack with different runtime defaults (display offset, motion clamp, guidance).

The trained LoRA weights are never touched; only the numbers the service / the previews / the renderer banks read
as the pack's defaults change:

    defaults.offset   additive data-driven expression offset (the LoRA already reaches ~1.0-1.2x the dataset's
                      expression size, so the old default of 1.0 stacks to ~2x: mouth held open, damped lip
                      movement, expressions beyond anything the renderer was trained on)
    motion_clamp      clamp on NORMALIZED motion (0 = off); the default of 16 flattens the happy / surprise /
                      disgust peaks while the raw motion is still far inside the renderer-safe range
    defaults.cfg_scale  guidance

    python -m qwen_avatar.pack_defaults --pack export/emotion_adapter_emotion_v1.pt \\
        --out export/emotion_adapter_emotion_v1_tuned.pt --offset 0.3 --clamp 35

The output must be a different file (the original stays as 05b exported it).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

_NILOYS = str(Path(__file__).resolve().parent.parent)
if _NILOYS not in sys.path:
    sys.path.insert(0, _NILOYS)

from qwen_avatar.emotion import load_emotion_pack  # noqa: E402


def tune(pack: dict, source_name: str, offset=None, clamp=None, cfg=None) -> dict:
    """-> a new pack dict (the input is not modified)."""
    out = dict(pack)
    d = dict(pack.get("defaults") or {})
    before = {"offset": d.get("offset"), "cfg_scale": d.get("cfg_scale"), "motion_clamp": pack.get("motion_clamp")}
    if offset is not None:
        d["offset"] = float(offset)
    if cfg is not None:
        d["cfg_scale"] = float(cfg)
    out["defaults"] = d
    if clamp is not None:
        out["motion_clamp"] = max(0.0, float(clamp))
    after = {"offset": d.get("offset"), "cfg_scale": d.get("cfg_scale"), "motion_clamp": out.get("motion_clamp")}
    out["defaults_tuned"] = {"from": source_name, "before": before, "after": after}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True, help="the emotion pack exported by 05b")
    ap.add_argument("--out", required=True, help="where to write the tuned copy (must differ from --pack)")
    ap.add_argument("--offset", type=float, default=None, help="pack default display offset (service range -1..2)")
    ap.add_argument("--clamp", type=float, default=None, help="pack motion clamp, normalized units (0 = off)")
    ap.add_argument("--cfg", type=float, default=None, help="pack default guidance")
    a = ap.parse_args(argv)
    src, dst = Path(a.pack), Path(a.out)
    if src.resolve() == dst.resolve():
        raise SystemExit("--out must be a different file than --pack (the 05b export stays untouched)")
    if a.offset is not None and not -1.0 <= a.offset <= 2.0:
        raise SystemExit(f"--offset {a.offset}: the service accepts -1 .. 2")
    pack = tune(load_emotion_pack(src), src.name, a.offset, a.clamp, a.cfg)
    tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
    torch.save(pack, tmp)
    os.replace(tmp, dst)
    t = pack["defaults_tuned"]
    print(f"[pack_defaults] {src.name} -> {dst.name}: offset {t['before']['offset']} -> {t['after']['offset']} | "
          f"motion_clamp {t['before']['motion_clamp']} -> {t['after']['motion_clamp']} | "
          f"cfg {t['before']['cfg_scale']} -> {t['after']['cfg_scale']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
