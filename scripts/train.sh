#!/usr/bin/env bash
# scripts/train.sh -- train the audio->motion adapter on every visible GPU (DDP via torchrun),
# resuming from $RUN_DIR/checkpoints/latest.pt when it exists.
#
#   bash scripts/train.sh [--steps 30000] [--batch 32] [--resume never] ...   (qwen_avatar/train.py)
#   NGPU=1 bash scripts/train.sh          force a single GPU
#   DIST_PROBE=0 bash scripts/train.sh    skip the GPU-communication check (use your own NCCL_* / DIST_BACKEND)
#
# Before multi-GPU training, qwen_avatar.dist_check tests the GPU-to-GPU communication (~20 s).
# Many cloud pods hang in NCCL's direct P2P path, so the first setting that works is used:
#   default NCCL -> NCCL_P2P_DISABLE=1 -> + NCCL_SHM_DISABLE=1 -> gloo -> 1 GPU.
set -u
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ -s "$W/motion_student_38M.pt" ] || { echo "no $W/motion_student_38M.pt: run scripts/prepare_student.sh"; exit 1; }
N="${NGPU:-$(gpu_count)}"
mkdir -p "$RUN_DIR" "$LOG_DIR/train"
ARGS=(--data "$DATA_DIR" --out "$RUN_DIR" --init "$W/motion_student_38M.pt")
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

if [ "$N" -gt 1 ] && [ "${DIST_PROBE:-1}" != "0" ]; then
  PROBE_LOG="$LOG_DIR/train/dist_check.log"
  CACHE="$LOG_DIR/train/dist_choice.txt"           # result is reused on the same machine + GPUs
  KEY="$(hostname)|$N|${CUDA_VISIBLE_DEVICES:-all}"
  CHOSEN=""
  FOUND=0
  CANDIDATES=("" "NCCL_P2P_DISABLE=1" "NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1" "DIST_BACKEND=gloo")
  if [ -s "$CACHE" ] && [ "$(head -1 "$CACHE")" = "$KEY" ]; then
    CANDIDATES=("$(sed -n 2p "$CACHE")")            # try the known-good setting first, alone
    echo "GPU communication: re-checking the setting that worked before (${CANDIDATES[0]:-default NCCL})"
  fi
  : > "$PROBE_LOG"
  for CFG in "${CANDIDATES[@]}"; do
    echo "GPU communication check on $N GPUs: ${CFG:-default NCCL} ..."
    echo "===== $(date '+%F %T') ${CFG:-default NCCL}" >> "$PROBE_LOG"
    # each rank kills itself after DIST_CHECK_TIMEOUT s; the outer timeout is only a backstop
    if env $CFG DIST_CHECK_TIMEOUT="${DIST_CHECK_TIMEOUT:-60}" timeout -k 15 150 \
        "$PY" -m torch.distributed.run --standalone --nproc_per_node="$N" -m qwen_avatar.dist_check \
        >> "$PROBE_LOG" 2>&1; then
      grep '^\[dist_check\] OK' "$PROBE_LOG" | tail -1
      CHOSEN="$CFG"; FOUND=1; break
    fi
    echo "    failed (details: $PROBE_LOG)"
    pkill -f '[q]wen_avatar.dist_check' 2>/dev/null || true
    sleep 3
  done
  if [ "$FOUND" = 0 ] && [ "${#CANDIDATES[@]}" = 1 ]; then
    rm -f "$CACHE"                                  # the cached setting stopped working: retry all
    exec bash "${BASH_SOURCE[0]}" "$@"
  fi
  if [ "$FOUND" = 1 ]; then
    printf '%s\n%s\n' "$KEY" "$CHOSEN" > "$CACHE"
    for KV in $CHOSEN; do export "$KV"; done
    [ -n "$CHOSEN" ] && echo "using $CHOSEN for training"
  else
    echo "WARNING: the GPUs cannot communicate with NCCL or gloo on this machine (see $PROBE_LOG)."
    echo "WARNING: training on ONE GPU instead (same result, slower)."
    N=1
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
  fi
fi

if [ "$N" -gt 1 ]; then
  echo "training on $N GPUs (DDP, backend ${DIST_BACKEND:-nccl}${NCCL_P2P_DISABLE:+, NCCL_P2P_DISABLE=1}) -> $RUN_DIR"
  exec "$PY" -m torch.distributed.run --standalone --nproc_per_node="$N" -m qwen_avatar.train "${ARGS[@]}" "$@"
else
  [ "$N" -eq 1 ] && echo "training on 1 GPU -> $RUN_DIR" || echo "no GPU visible: training on the CPU (slow; testing only)"
  exec "$PY" -u -m qwen_avatar.train "${ARGS[@]}" "$@"
fi
