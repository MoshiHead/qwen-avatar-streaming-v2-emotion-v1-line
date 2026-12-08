#!/usr/bin/env bash
# scripts/gpumon.sh <name> -- log utilisation/memory/temperature/power of every GPU every 15 s to
# $LOG_DIR/gpu_<name>.csv (runs until killed: pkill -f qwen_avatar.monitor).
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
exec "$PY" -u -m qwen_avatar.monitor --out "$LOG_DIR/gpu_${1:-run}.csv" --interval "${GPUMON_INTERVAL:-15}"
