"""Training curves and a status summary from RUN/metrics.jsonl (written by train.py).

    python -m qwen_avatar.plot_metrics --run runs/adapter [--out runs/adapter/curves.png]

Prints the latest training/eval records (one JSON line, easy to read in a notebook) and draws
train loss, validation loss, held-out NMSE (teacher forced / free running) and learning rate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(run: Path):
    train, ev = [], []
    p = run / "metrics.jsonl"
    if not p.exists():
        return train, ev
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        (train if r.get("type") == "train" else ev).append(r)
    return train, ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    run = Path(a.run)
    train, ev = load(run)
    if not train:
        print(f"no metrics yet in {run}/metrics.jsonl")
        return
    t = train[-1]
    print("latest train:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()
                                       if k in ("base_step", "opt_step", "loss", "mse", "vel", "aux", "lr",
                                                "crops_per_s", "eta_s", "torch_mem_gib", "world")}))
    if ev:
        e = ev[-1]
        print("latest eval :", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()
                                           if k not in ("type", "time")}))
        best = min(ev, key=lambda r: r.get("free_nmse", float("inf")))
        print(f"best free_nmse {best.get('free_nmse'):.4f} at base step {best.get('base_step'):.0f}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(20, 4))
    xs = [r["base_step"] for r in train]
    ax[0].plot(xs, [r["loss"] for r in train], label="train loss")
    ax[0].plot(xs, [r["mse"] for r in train], label="train mse (teacher forced)", alpha=0.7)
    if ev and "val_loss" in ev[0]:
        ax[0].plot([r["base_step"] for r in ev], [r["val_loss"] for r in ev], "o-", label="val loss")
        ax[0].plot([r["base_step"] for r in ev], [r["val_mse"] for r in ev], "o-", label="val mse")
    ax[0].set_yscale("log"); ax[0].set_title("loss"); ax[0].legend()
    if ev:
        xe = [r["base_step"] for r in ev]
        ax[1].plot(xe, [r["tf_nmse"] for r in ev], "o-", label="teacher forced")
        ax[1].plot(xe, [r["free_nmse"] for r in ev], "o-", label="free running (deployment)")
        ax[1].set_title("held-out NMSE (lower is better)"); ax[1].legend()
        ax[2].plot(xe, [r["free_corr"] for r in ev], "o-", label="free corr")
        ax[2].plot(xe, [r["lag_frames_median"] for r in ev], "o-", label="lag (frames, 0 = in sync)")
        ax[2].set_title("held-out sync"); ax[2].legend()
    ax[3].plot(xs, [r["lr"] for r in train]); ax[3].set_title("learning rate")
    for a_ in ax:
        a_.set_xlabel("base step")
    fig.tight_layout()
    out = Path(a.out or run / "curves.png")
    fig.savefig(out, dpi=80)
    print(f"curves -> {out}")


if __name__ == "__main__":
    main()
