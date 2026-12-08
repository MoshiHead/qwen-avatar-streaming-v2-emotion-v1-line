"""Multi-GPU communication self-check, run by scripts/train.sh before DDP training.

    python -m torch.distributed.run --standalone --nproc_per_node N -m qwen_avatar.dist_check

Each rank does a barrier, a 1-element all-reduce and a 64 MB all-reduce (the size of real
gradient buckets) and checks the results. Every rank kills itself after DIST_CHECK_TIMEOUT
seconds (default 60), so a hanging transport fails in about a minute instead of after NCCL's
10-minute watchdog.

Why: on many cloud pods (e.g. RunPod A40/A6000/4090 nodes with the IOMMU on) NCCL's direct
GPU-to-GPU (P2P) path hangs forever on the first collective. scripts/train.sh runs this
check with the default settings, then with NCCL_P2P_DISABLE=1, then with
NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1, then with DIST_BACKEND=gloo, and trains with the first
one that passes (or on one GPU if none does).
Exit 0 = OK.
"""
from __future__ import annotations

import os
import sys
import threading
import time

import torch
import torch.distributed as dist


def main():
    limit = float(os.environ.get("DIST_CHECK_TIMEOUT", "60"))
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))

    def watchdog():
        time.sleep(limit)
        print(f"[dist_check] rank {rank}: no answer within {limit:.0f}s (transport hangs)", flush=True)
        os._exit(3)

    threading.Thread(target=watchdog, daemon=True).start()
    t0 = time.time()
    cuda = torch.cuda.is_available()
    backend = os.environ.get("DIST_BACKEND") or ("nccl" if cuda else "gloo")
    if cuda:
        torch.cuda.set_device(local)
    dev = torch.device("cuda", local) if cuda else torch.device("cpu")
    dist.init_process_group(backend)
    if backend == "nccl":
        dist.barrier(device_ids=[local])
    else:
        dist.barrier()
    small = torch.full((1,), float(rank + 1), device=dev)
    dist.all_reduce(small)
    big = torch.full((16 * 1024 * 1024,), float(rank + 1), device=dev)     # 64 MB of float32
    dist.all_reduce(big)
    if cuda:
        torch.cuda.synchronize()
    want = world * (world + 1) / 2
    ok = abs(small.item() - want) < 1e-3 and abs(big[0].item() - want) < 1e-3 and abs(big[-1].item() - want) < 1e-3
    dist.barrier() if backend != "nccl" else dist.barrier(device_ids=[local])
    dist.destroy_process_group()
    if rank == 0:
        flags = " ".join(f"{k}={os.environ[k]}" for k in ("NCCL_P2P_DISABLE", "NCCL_SHM_DISABLE") if k in os.environ)
        print(f"[dist_check] {'OK' if ok else 'WRONG RESULT'}: {world} ranks, backend {backend} {flags}"
              f" in {time.time() - t0:.1f}s", flush=True)
    sys.stdout.flush()
    os._exit(0 if ok else 4)


if __name__ == "__main__":
    main()
