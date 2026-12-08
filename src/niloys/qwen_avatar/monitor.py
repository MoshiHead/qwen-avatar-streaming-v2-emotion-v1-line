"""GPU discovery, GPU utilisation/memory logging and small logging helpers (torch-free).

    python -m qwen_avatar.monitor --out logs/gpu.csv [--interval 15]     background GPU logger
    python -m qwen_avatar.monitor --once                                  print the GPUs now
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

FIELDS = ["index", "name", "utilization.gpu", "memory.used", "memory.total", "temperature.gpu",
          "power.draw"]


def gpu_query() -> list[dict]:
    """One dict per physical GPU (nvidia-smi); [] when nvidia-smi is unavailable."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(FIELDS),
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=20).stdout
    except Exception:
        return []
    rows = []
    for line in out.strip().splitlines():
        v = [x.strip() for x in line.split(",")]
        if len(v) != len(FIELDS):
            continue

        def num(x):
            try:
                return float(x)
            except ValueError:
                return float("nan")
        rows.append({"index": int(num(v[0])), "name": v[1], "util": num(v[2]), "mem_used_mib": num(v[3]),
                     "mem_total_mib": num(v[4]), "temp_c": num(v[5]), "power_w": num(v[6])})
    return rows


def visible_gpus() -> list[int]:
    """Physical GPU indices this process may use (honours CUDA_VISIBLE_DEVICES)."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    phys = [g["index"] for g in gpu_query()]
    if vis is None or vis.strip() == "":
        return phys
    out = []
    for tok in vis.split(","):
        tok = tok.strip()
        if tok.isdigit() and (not phys or int(tok) in phys):
            out.append(int(tok))
    return out


def gpu_line(indices=None) -> str:
    """Compact 'gpu0 97% 14.2/32.0G | gpu1 ...' for progress lines."""
    rows = gpu_query()
    if indices is not None:
        rows = [r for r in rows if r["index"] in set(indices)]
    return " | ".join(f"gpu{r['index']} {r['util']:.0f}% {r['mem_used_mib'] / 1024:.1f}/"
                      f"{r['mem_total_mib'] / 1024:.0f}G" for r in rows) or "no GPU info"


def fmt_s(seconds: float) -> str:
    if seconds is None or seconds != seconds or seconds == float("inf"):
        return "?"
    seconds = int(max(0, seconds))
    h, r = divmod(seconds, 3600)
    m, s = divmod(r, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


class Log:
    """print() that also appends to a file (line-buffered, safe to tail)."""

    def __init__(self, path=None, prefix: str = ""):
        self.prefix = prefix
        self.fh = None
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.fh = open(path, "a", buffering=1, encoding="utf-8")

    def __call__(self, *parts) -> None:
        msg = " ".join(str(p) for p in parts)
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {self.prefix}{msg}"
        print(line, flush=True)
        if self.fh:
            self.fh.write(line + "\n")


def run_logger(out: str, interval: float) -> None:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", buffering=1) as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "index", "name", "util_pct", "mem_used_mib", "mem_total_mib", "temp_c",
                        "power_w"])
        while True:
            now = time.strftime("%Y-%m-%d %H:%M:%S")
            for r in gpu_query():
                w.writerow([now, r["index"], r["name"], r["util"], r["mem_used_mib"], r["mem_total_mib"],
                            r["temp_c"], r["power_w"]])
            fh.flush()
            time.sleep(interval)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--interval", type=float, default=15.0)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    if a.once or not a.out:
        rows = gpu_query()
        for r in rows:
            print(f"gpu{r['index']}: {r['name']} util {r['util']:.0f}% mem {r['mem_used_mib']:.0f}/"
                  f"{r['mem_total_mib']:.0f} MiB {r['temp_c']:.0f}C {r['power_w']:.0f}W")
        if not rows:
            print("no GPU visible (nvidia-smi failed)")
        sys.exit(0)
    run_logger(a.out, a.interval)


if __name__ == "__main__":
    main()
