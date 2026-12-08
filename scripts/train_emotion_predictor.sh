#!/usr/bin/env bash
# scripts/train_emotion_predictor.sh -- train the text emotion predictor (notebooks/08) on every
# visible GPU (DDP via torchrun), resuming from <out>/checkpoints/latest.pt when it exists.
#
#   EMO_PRED_DATA=/workspace/qwen_emotion_predictor/dataset EMO_PRED_BASE=$ROOT/models/emotion-distilroberta \
#   EMO_PRED_OUT=$ROOT/runs/emotion_predictor bash scripts/train_emotion_predictor.sh [--epochs 5 ...]
#   NGPU=1 ...            force a single GPU          DIST_PROBE=0 ...   skip the GPU-communication check
#
# Runs in the PROJECT env (transformers 4.30.2), like the avatar service that loads the result.
# Multi-GPU: the same communication check as scripts/train.sh
#   default NCCL -> NCCL_P2P_DISABLE=1 -> + NCCL_SHM_DISABLE=1 -> gloo -> 1 GPU.
set -u
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
DATA="${EMO_PRED_DATA:?set EMO_PRED_DATA (the dataset folder of notebooks/07)}"
BASE="${EMO_PRED_BASE:-$ROOT/models/emotion-distilroberta}"
OUT="${EMO_PRED_OUT:-$ROOT/runs/emotion_predictor}"
[ -s "$DATA/train.jsonl" ] || { echo "no $DATA/train.jsonl (run notebooks/07 first)"; exit 1; }
[ -s "$BASE/config.json" ] || { echo "no base model at $BASE (notebooks/08 downloads it)"; exit 1; }
N="${NGPU:-$(gpu_count)}"
mkdir -p "$OUT" "$LOG_DIR/emotion_predictor"
ARGS=(--data "$DATA" --base "$BASE" --out "$OUT")
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=false

if [ "$N" -gt 1 ] && [ "${DIST_PROBE:-1}" != "0" ]; then
  PROBE_LOG="$LOG_DIR/emotion_predictor/dist_check.log"
  CACHE="$LOG_DIR/train/dist_choice.txt"           # shared with scripts/train.sh (same machine + GPUs)
  mkdir -p "$LOG_DIR/train"
  KEY="$(hostname)|$N|${CUDA_VISIBLE_DEVICES:-all}"
  CHOSEN=""
  FOUND=0
  CANDIDATES=("" "NCCL_P2P_DISABLE=1" "NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1" "DIST_BACKEND=gloo")
  if [ -s "$CACHE" ] && [ "$(head -1 "$CACHE")" = "$KEY" ]; then
    CANDIDATES=("$(sed -n 2p "$CACHE")")
    echo "GPU communication: re-checking the setting that worked before (${CANDIDATES[0]:-default NCCL})"
  fi
  : > "$PROBE_LOG"
  for CFG in "${CANDIDATES[@]}"; do
    echo "GPU communication check on $N GPUs: ${CFG:-default NCCL} ..."
    echo "===== $(date '+%F %T') ${CFG:-default NCCL}" >> "$PROBE_LOG"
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
    rm -f "$CACHE"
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
  echo "emotion predictor: training on $N GPUs (DDP, backend ${DIST_BACKEND:-nccl}) -> $OUT"
  exec "$PY" -m torch.distributed.run --standalone --nproc_per_node="$N" -m qwen_avatar.train_emotion_predictor \
    "${ARGS[@]}" "$@"
else
  [ "$N" -eq 1 ] && echo "emotion predictor: training on 1 GPU -> $OUT" || echo "no GPU visible: training on the CPU (slow)"
  exec "$PY" -u -m qwen_avatar.train_emotion_predictor "${ARGS[@]}" "$@"
fi
