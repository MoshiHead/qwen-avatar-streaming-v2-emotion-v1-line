"""Multi-GPU teacher data generation: one (or more) gen_dataset workers per GPU, supervised.

    python -m qwen_avatar.launch_gen --root ROOT --data DATA --prompts DIR [--target_hours 8]
        [--gpus auto|0,1,...] [--workers_per_gpu auto|1|2] [-- extra gen_dataset arguments]

Each worker is the PRODUCTION PersonaPlex + motion student (scripts/run_teacher.sh with
S2F_ENTRY=gen_dataset.py) pinned to one GPU with CUDA_VISIBLE_DEVICES. PersonaPlex generates
one conversation at a time (batch 1, autoregressive), so GPUs scale linearly: N workers give
N times the data per hour. The target (hours of assistant speech) is global: workers re-read
the dataset after every session and all stop once it is reached.

Supervision: a crashed worker is restarted (--max_restarts per worker); its unfinished session
is redone. Progress (sessions, hours, rate, ETA, per-worker state, GPU use) is printed and
written every --interval seconds to LOGS/progress.log and LOGS/progress.json. Re-running the
same command after an interruption continues where the dataset stands.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from qwen_avatar.dataset import atomic_write_text, list_sessions, read_meta
from qwen_avatar.monitor import Log, fmt_s, gpu_line, gpu_query, visible_gpus


def probe_int4(root: Path) -> bool:
    env = root / ".gpu_probe.env"
    if not env.exists():
        return True
    for line in env.read_text().splitlines():
        if line.startswith("TRY19_INT4_G="):
            return line.split("=", 1)[1].strip() not in ("0", "")
    return True


def auto_workers_per_gpu(gpus, int4: bool) -> int:
    """PersonaPlex with the int4 trunk needs ~16-18 GB, bf16 ~28 GB. Two workers only on big cards."""
    mem = {g["index"]: g["mem_total_mib"] / 1024 for g in gpu_query()}
    smallest = min((mem.get(g, 0.0) for g in gpus), default=0.0)
    need = 34.0 if int4 else 60.0
    return 2 if smallest >= 2 * need else 1


def dataset_state(data: Path):
    names = list_sessions(data)
    sp = [read_meta(data, n).get("speech_s", 0.0) for n in names]
    return len(names), sum(sp) / 3600.0, (sum(sp) / len(sp) if sp else 0.0)


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="project root (scripts/run_teacher.sh)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--prompts", action="append", required=True)
    ap.add_argument("--target_hours", type=float, default=8.0)
    ap.add_argument("--gpus", default="auto")
    ap.add_argument("--workers_per_gpu", default="auto")
    ap.add_argument("--logs", default="")
    ap.add_argument("--max_restarts", type=int, default=5)
    ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--preview", type=int, default=2)
    a = ap.parse_args(argv)

    root = Path(a.root).resolve()
    data = Path(a.data).resolve()
    data.mkdir(parents=True, exist_ok=True)
    logs = Path(a.logs or root / "logs" / "gen").resolve()
    logs.mkdir(parents=True, exist_ok=True)
    log = Log(logs / "launcher.log", prefix="[launch_gen] ")
    (logs / "launcher.pid").write_text(str(os.getpid()))

    gpus = visible_gpus() if a.gpus == "auto" else [int(x) for x in a.gpus.split(",") if x.strip()]
    if not gpus:
        raise SystemExit("no GPU visible (nvidia-smi); the teacher needs CUDA")
    int4 = probe_int4(root)
    wpg = auto_workers_per_gpu(gpus, int4) if a.workers_per_gpu == "auto" else max(1, int(a.workers_per_gpu))
    slots = [g for g in gpus for _ in range(wpg)]
    W = len(slots)
    n0, h0, _ = dataset_state(data)
    log(f"GPUs {gpus} x {wpg} worker(s) = {W} workers (int4 trunk: {int4}); dataset {n0} sessions, "
        f"{h0:.2f} h speech; target {a.target_hours} h; logs {logs}")
    if h0 >= a.target_hours:
        log("target already reached - nothing to generate")
        atomic_write_text(logs / "progress.json", json.dumps({"state": "done", "sessions": n0,
                                                              "hours_speech": h0, "target_hours": a.target_hours}))
        return

    entry = root / "src" / "niloys" / "qwen_avatar" / "gen_dataset.py"
    procs: dict[int, subprocess.Popen | None] = {}
    restarts = {k: 0 for k in range(W)}
    restart_at: dict[int, float] = {}
    state = {k: "starting" for k in range(W)}
    started_at = {}

    def start(k):
        cmd = ["bash", str(root / "scripts" / "run_teacher.sh"), "--out", str(data)]
        for p in a.prompts:
            cmd += ["--prompts", p]
        cmd += ["--target_hours", str(a.target_hours), "--shard", str(k), "--num_shards", str(W),
                "--status", str(logs / f"worker_{k:02d}.status.json"),
                "--preview", str(a.preview if k == 0 else 0)] + extra
        env = dict(os.environ, S2F_ENTRY=str(entry), CUDA_VISIBLE_DEVICES=str(slots[k]),
                   PORT=str(9100 + k))
        fh = open(logs / f"worker_{k:02d}.log", "a", buffering=1)
        fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start worker {k} on GPU {slots[k]} "
                 f"(restart {restarts[k]}) =====\n")
        procs[k] = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(root),
                                    start_new_session=True)
        state[k] = "running"
        started_at[k] = time.time()
        log(f"worker {k} -> GPU {slots[k]} pid {procs[k].pid} (log {fh.name})")

    def stop_all(*_):
        log("stopping all workers")
        for p in procs.values():
            if p and p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except Exception:
                    pass
        time.sleep(5)
        for p in procs.values():
            if p and p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except Exception:
                    pass
        sys.exit(130)

    signal.signal(signal.SIGTERM, stop_all)
    signal.signal(signal.SIGINT, stop_all)
    for k in range(W):
        start(k)
        time.sleep(2)

    t_start = time.time()
    hist = [(t_start, h0)]
    while True:
        time.sleep(a.interval)
        for k, p in list(procs.items()):
            if state[k] == "restarting":
                if time.time() >= restart_at[k]:
                    start(k)
                continue
            if p is None or state[k] in ("done", "failed"):
                continue
            rc = p.poll()
            if rc is None:
                continue
            if rc == 0:
                state[k] = "done"
                log(f"worker {k} finished")
                continue
            restarts[k] += 1
            tail = ""
            try:
                tail = "".join(open(logs / f"worker_{k:02d}.log", errors="replace").readlines()[-6:])
            except Exception:
                pass
            if restarts[k] > a.max_restarts:
                state[k] = "failed"
                log(f"ERROR worker {k} exited {rc}; restart limit reached. Last lines:\n{tail}")
            else:
                log(f"ERROR worker {k} exited {rc} after {fmt_s(time.time() - started_at[k])}; "
                    f"restart {restarts[k]}/{a.max_restarts} in 20 s. Last lines:\n{tail}")
                state[k] = "restarting"                 # restarted by the loop above, no blocking
                restart_at[k] = time.time() + 20.0

        n, h, per = dataset_state(data)
        now = time.time()
        hist.append((now, h))
        hist = [x for x in hist if now - x[0] <= 3600] or hist[-1:]
        t_old, h_old = hist[0]
        rate = (h - h_old) / max((now - t_old) / 3600.0, 1e-9)            # speech h per wall h
        if rate <= 0:
            rate = (h - h0) / max((now - t_start) / 3600.0, 1e-9)
        remaining = max(0.0, a.target_hours - h)
        eta = remaining / rate * 3600.0 if rate > 0 else float("inf")
        est_total = int(round(a.target_hours * 3600.0 / per)) if per > 0 else None
        workers = []
        for k in range(W):
            st = {}
            try:
                st = json.loads((logs / f"worker_{k:02d}.status.json").read_text())
            except Exception:
                pass
            workers.append({"worker": k, "gpu": slots[k], "state": state[k], "restarts": restarts[k],
                            "written": st.get("written", 0), "realtime_x": round(st.get("realtime_x", 0.0), 2),
                            "last": st.get("last")})
        prog = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "state": "running",
                "sessions": n, "sessions_est_total": est_total,
                "sessions_remaining_est": (max(0, est_total - n) if est_total else None),
                "hours_speech": round(h, 3), "target_hours": a.target_hours,
                "hours_remaining": round(remaining, 3), "pct": round(100.0 * min(1.0, h / a.target_hours), 1),
                "rate_speech_h_per_h": round(rate, 3), "eta_s": eta if eta != float("inf") else None,
                "elapsed_s": now - t_start, "workers": workers, "gpus": gpu_line(gpus)}
        alive = [k for k in range(W) if state[k] in ("running", "restarting")]
        if not alive:
            prog["state"] = "done" if h >= a.target_hours else "stopped"
        atomic_write_text(logs / "progress.json", json.dumps(prog, indent=1))

        def q(v):
            return "?" if v is None else v
        log(f"{prog['pct']:5.1f}% | {n} sessions (~{q(est_total)} total, ~{q(prog['sessions_remaining_est'])} "
            f"left) | speech {h:.2f}/{a.target_hours} h, {remaining:.2f} h left | {rate:.2f} h/h | "
            f"elapsed {fmt_s(now - t_start)} ETA {fmt_s(eta)} | workers "
            + " ".join(f"{w['worker']}:{w['state'][0]}{w['written']}" for w in workers)
            + f" | {prog['gpus']}")
        if not alive:
            failed = [k for k in range(W) if state[k] == "failed"]
            log(f"all workers ended: {prog['state']}; {n} sessions, {h:.2f} h speech"
                + (f"; FAILED workers {failed} (see their logs)" if failed else ""))
            sys.exit(0 if h >= a.target_hours else 1)


if __name__ == "__main__":
    main()
