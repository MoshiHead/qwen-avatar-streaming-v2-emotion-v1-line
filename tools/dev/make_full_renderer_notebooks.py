"""Generate the FULL-renderer notebooks (kept apart from the 05 / emotion notebooks on purpose):

    python tools/dev/make_full_renderer_notebooks.py

    notebooks/F0_baseline_diagnosis.ipynb   read-only: where does the weak lip-sync come from? (adapter vs renderer vs
                                            real motion). Its verdict decides whether F1.. (new dataset / adapter) are
                                            worth building.
    notebooks/F0b_gain_sweep_lipsync.ipynb  read-only: the existing adapter at several motion gains on both renderers,
                                            measured with facial landmarks, SyncNet and frame-quality metrics, with a
                                            comparison video of every configuration. Still no dataset, no training.

The cells live in tools/dev/nbparts/ (nbF0*.py) and reuse the shared helpers of notebook 04 / 05, so every notebook
runs on one RunPod volume. No key is ever written into a notebook.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))


def nb(cells, prefix):
    out = []
    for i, (kind, src) in enumerate(cells, 1):
        src = src.strip("\n") + "\n"
        lines = src.splitlines(keepends=True)
        lines[-1] = lines[-1].rstrip("\n")
        c = {"cell_type": kind, "id": f"{prefix}-{i:03d}", "metadata": {}, "source": lines}
        if kind == "code":
            c["execution_count"] = None
            c["outputs"] = []
        out.append(c)
    return {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def main():
    from nbparts.nbF0 import NBF0
    from nbparts.nbF0b import NBF0B
    out = ROOT / "notebooks"
    for name, cells, prefix in (("F0_baseline_diagnosis.ipynb", NBF0, "sF0"),
                                ("F0b_gain_sweep_lipsync.ipynb", NBF0B, "sF0b")):
        p = out / name
        p.write_text(json.dumps(nb(cells, prefix), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {p} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
