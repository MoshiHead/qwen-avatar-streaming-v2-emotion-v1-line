#!/usr/bin/env bash
# scripts/generate.sh -- teacher dataset on every GPU (resumable; see qwen_avatar/launch_gen.py).
#
#   TARGET_HOURS=8 bash scripts/generate.sh [--gpus 0,1] [--workers_per_gpu 1] [-- gen_dataset args]
#
# Prompts: every audio file in $PROMPTS_DIR (scripts/make_prompts.sh) plus tools/test_question.wav.
# Voice/system prompt of the teacher: VOICE, TEXT_PROMPT (read by run_teacher.sh).
set -u
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ -s "$ROOT/.snap_path" ] || { echo "run scripts/prepare_teacher.sh first"; exit 1; }
mkdir -p "$DATA_DIR" "$PROMPTS_DIR" "$LOG_DIR/gen"
PARGS=(--prompts "$ROOT/tools/test_question.wav")
n_prompts=$(find "$PROMPTS_DIR" -type f \( -name '*.wav' -o -name '*.flac' -o -name '*.mp3' -o -name '*.ogg' \) 2>/dev/null | wc -l)
[ "$n_prompts" -gt 0 ] && PARGS+=(--prompts "$PROMPTS_DIR")
echo "teacher dataset -> $DATA_DIR | prompts: $n_prompts in $PROMPTS_DIR + tools/test_question.wav | target ${TARGET_HOURS:-8} h"
[ "$n_prompts" -lt 20 ] && echo "WARNING: only $n_prompts prompt files: run scripts/make_prompts.sh for varied questions"
exec "$PY" -u -m qwen_avatar.launch_gen --root "$ROOT" --data "$DATA_DIR" "${PARGS[@]}" \
  --target_hours "${TARGET_HOURS:-8}" --logs "$LOG_DIR/gen" "$@"
