#!/usr/bin/env bash
# scripts/features.sh -- student input features for the whole dataset, one shard per GPU
# (idempotent; only missing sessions are computed).   bash scripts/features.sh [--n_aug 2]
set -u
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ -s "$W/mimi.safetensors" ] || { echo "no $W/mimi.safetensors: run scripts/prepare_student.sh (or prepare_teacher.sh)"; exit 1; }
DEV=cuda; [ "$(gpu_count)" -gt 0 ] || DEV=cpu
exec "$PY" -u -m qwen_avatar.launch_features --data "$DATA_DIR" --mimi "$W/mimi.safetensors" \
  --logs "$LOG_DIR/features" --device "$DEV" "$@"
