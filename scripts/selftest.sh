#!/usr/bin/env bash
# scripts/selftest.sh -- checks that need no teacher and no trained adapter:
#   1. plumbing unit tests (packets, FIFO, cancel, pacing)
#   2. offline features == runtime streaming features (Mimi)
set -eu
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT/src/niloys"
"$PY" -m unittest -q qwen_avatar.test_timeline
DEV=cuda; [ "$(gpu_count)" -gt 0 ] || DEV=cpu
"$PY" -u -m qwen_avatar.features --mimi "$W/mimi.safetensors" --wav "$ROOT/tools/test_question.wav" --device "$DEV"
echo "SELFTEST OK"
