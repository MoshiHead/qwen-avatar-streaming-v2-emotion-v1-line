"""Generate the three emotion notebooks (QWEN_EMOTION_V4):

    python tools/dev/make_emotion_notebooks.py

    notebooks/05a_emotion_data_and_renderer.ipynb   data -> stage A (full IMTRenderer fine-tune = teacher) + gate
                                                    -> stage B1 (early narrow distill) + gate
    notebooks/05b_train_emotion_lora.ipynb          the 12,000-step emotion LoRA (early stopping OFF), evaluated
                                                    with the gated B1 renderer
    notebooks/05c_final_emotion_renderer.ipynb      stage B2 (final narrow distill on the real LoRA output) + gate,
                                                    six-emotion comparison videos + gate, service check, export

The cells live in tools/dev/nbparts/ (shared helpers, one configuration template, per-notebook cells). The three
notebooks share notebook 04's project folder, Python environment and adapter download location, so
04 -> 05a -> 05b -> 05c -> 04 run on one RunPod volume. No key is ever written into a notebook: an optional HF_TOKEN
pod environment variable is used only for private downloads / the optional upload.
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
    from nbparts.nb05a_b1 import NB05A
    from nbparts.nb05b import NB05B
    from nbparts.nb05c import NB05C
    out = ROOT / "notebooks"
    for name, cells, prefix in (("05a_emotion_data_and_renderer.ipynb", NB05A, "s5a"),
                                ("05b_train_emotion_lora.ipynb", NB05B, "s5b"),
                                ("05c_final_emotion_renderer.ipynb", NB05C, "s5c")):
        p = out / name
        p.write_text(json.dumps(nb(cells, prefix), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {p} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
