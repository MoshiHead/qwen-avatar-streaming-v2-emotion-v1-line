#!/usr/bin/env bash
# scripts/preview.sh -- teacher | adapter side-by-side MP4s of held-out sessions (+ any --wav),
# with the measured audio/video lag.   bash scripts/preview.sh [--sessions 3] [--wav file.wav]
set -u
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ -s "$ADAPTER" ] || { echo "no adapter at $ADAPTER (train first, or set ADAPTER=)"; exit 1; }
DEV=cuda; [ "$(gpu_count)" -gt 0 ] || DEV=cpu
exec "$PY" -u -m qwen_avatar.preview --student "$ADAPTER" --renderer "$W/renderer_narrow.pt" \
  --mimi "$W/mimi.safetensors" --data "$DATA_DIR" --out "$RUN_DIR/previews" --device "$DEV" "$@"
