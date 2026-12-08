"""Multi-GPU feature extraction: one extract_features shard per GPU, then a completeness check.

    python -m qwen_avatar.launch_features --data DATA --mimi weights/mimi.safetensors
        [--gpus auto|0,1] [--n_aug 2] [--logs logs/features] [--device cpu]

Idempotent: finished sessions are skipped, so re-running after an interruption (or after more
teacher data was generated) only computes what is missing. Exit code 0 only when every session
has features.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from qwen_avatar.dataset import list_sessions
from qwen_avatar.monitor import Log, fmt_s, gpu_line, visible_gpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mimi", required=True)
    ap.add_argument("--gpus", default="auto")
    ap.add_argument("--n_aug", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--logs", default="")
    ap.add_argument("--device", default="cuda", help="cpu: one CPU process (testing)")
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    data = Path(a.data).resolve()
    logs = Path(a.logs or data.parent / "logs" / "features").resolve()
    logs.mkdir(parents=True, exist_ok=True)
    log = Log(logs / "launcher.log", prefix="[launch_features] ")
    if a.device == "cpu":
        gpus = [None]
    else:
        gpus = visible_gpus() if a.gpus == "auto" else [int(x) for x in a.gpus.split(",") if x.strip()]
        if not gpus:
            raise SystemExit("no GPU visible; pass --device cpu to run on the CPU")
    W = len(gpus)
    n = len(list_sessions(data))
    log(f"{n} sessions, {W} shard(s) on {gpus}, n_aug={a.n_aug}")
    t0 = time.time()

    def run_shard(k):
        cmd = [sys.executable, "-u", "-m", "qwen_avatar.extract_features", "--data", str(data),
               "--mimi", a.mimi, "--n_aug", str(a.n_aug), "--seed", str(a.seed),
               "--shard", str(k), "--num_shards", str(W), "--log", str(logs / f"worker_{k:02d}.log"),
               "--device", "cpu" if gpus[k] is None else "cuda"]
        if a.force:
            cmd.append("--force")
        env = None
        if gpus[k] is not None:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpus[k]))
        return subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=open(
            logs / f"worker_{k:02d}.stderr.log", "a"))

    pending = list(range(W))
    for attempt in range(a.retries + 1):
        procs = {k: run_shard(k) for k in pending}
        while any(p.poll() is None for p in procs.values()):
            time.sleep(30)
            done = sum((data / f"{s}.feats.npy").exists() for s in list_sessions(data))
            log(f"{done}/{n} sessions have features | elapsed {fmt_s(time.time() - t0)} | "
                f"{gpu_line([g for g in gpus if g is not None]) if gpus[0] is not None else 'cpu'}")
        pending = [k for k, p in procs.items() if p.returncode != 0]
        if not pending:
            break
        for k in pending:
            err = (logs / f"worker_{k:02d}.stderr.log").read_text(errors="replace").splitlines()[-8:]
            log(f"ERROR shard {k} exited {procs[k].returncode}:\n" + "\n".join(err))
        if attempt < a.retries:
            log(f"retrying shards {pending}")

    from qwen_avatar.extract_features import has_features
    spec = json.loads((data / "features.json").read_text()) if (data / "features.json").exists() else {}
    nv = len(spec.get("variants") or [])
    names = list_sessions(data)
    missing = [s for s in names if not has_features(data, s, nv)]
    log(f"features: {len(names) - len(missing)}/{len(names)} sessions complete, variants "
        f"{spec.get('variants')} in {fmt_s(time.time() - t0)}")
    if missing:
        log(f"ERROR {len(missing)} sessions without features, e.g. {missing[:5]}")
        sys.exit(1)


if __name__ == "__main__":
    main()
