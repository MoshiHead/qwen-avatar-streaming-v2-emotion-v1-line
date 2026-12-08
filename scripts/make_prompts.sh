#!/usr/bin/env bash
# scripts/make_prompts.sh -- user-question WAVs for the teacher, spoken by Qwen3-TTS preset speakers
# other than Aiden, generated on every GPU. Separate Python env (./env-tts, Python 3.12): qwen-tts
# needs transformers 4.57, the teacher env pins 4.30.
#
#   bash scripts/make_prompts.sh [--per_question 2] [--questions extra.txt]
#
# Idempotent: existing prompt files are kept. Output: $PROMPTS_DIR (default data/prompts).
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
MF="$ROOT/.miniforge"; TENV="$ROOT/env-tts"
TTS_REPO="${TTS_REPO:-Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice}"
TTS_DIR="$ROOT/models/qwen3-tts-0.6b"
export PIP_CACHE_DIR="$ROOT/.cache/pip" CONDA_PKGS_DIRS="$ROOT/.cache/conda-pkgs"
log(){ printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die(){ printf '\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }
[ -x "$MF/bin/conda" ] || die "Miniforge missing: run scripts/setup_env.sh first"

log "1/3  TTS env -> $TENV"
if ! "$TENV/bin/python" -c 'import qwen_tts, soundfile, torch; assert torch.cuda.is_available()' 2>/dev/null; then
  [ -x "$TENV/bin/python" ] || "$MF/bin/conda" create -y -q -p "$TENV" python=3.12 pip > "$LOG_DIR/env_tts_create.log" 2>&1 \
    || { tail -20 "$LOG_DIR/env_tts_create.log"; die "conda create failed"; }
  "$TENV/bin/python" -m pip install -q --upgrade pip
  "$TENV/bin/python" -m pip install -q --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchaudio==2.8.0 \
    || die "torch install failed"
  "$TENV/bin/python" -m pip install -q transformers==4.57.3 soundfile==0.14.0 numpy "huggingface_hub[hf_transfer]" \
    || die "pip install failed"
  "$TENV/bin/python" -m pip install -q qwen-tts==0.1.1 || die "qwen-tts install failed"
fi
"$TENV/bin/python" -c 'import torch, qwen_tts; print("    torch", torch.__version__, "| qwen_tts OK |", torch.cuda.device_count(), "GPU(s)")'

log "2/3  $TTS_REPO -> $TTS_DIR"
if [ ! -s "$TTS_DIR/config.json" ]; then
  HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}" "$TENV/bin/python" - "$TTS_REPO" "$TTS_DIR" <<'PYEOF' || die "TTS download failed"
import sys
from huggingface_hub import snapshot_download
print("    ->", snapshot_download(sys.argv[1], local_dir=sys.argv[2]))
PYEOF
fi

log "3/3  question audio on every GPU -> $PROMPTS_DIR"
mkdir -p "$PROMPTS_DIR" "$LOG_DIR/prompts"
N="$(gpu_count)"; [ "$N" -ge 1 ] || die "no GPU visible"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then IFS=',' read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"; else GPUS=($(seq 0 $((N - 1)))); fi
pids=()
for k in $(seq 0 $((N - 1))); do
  CUDA_VISIBLE_DEVICES="${GPUS[$k]}" "$TENV/bin/python" -u "$ROOT/tools/make_prompts.py" --out "$PROMPTS_DIR" \
    --model "$TTS_DIR" --shard "$k" --num_shards "$N" "$@" > "$LOG_DIR/prompts/shard_$k.log" 2>&1 &
  pids+=($!)
  echo "    shard $k on GPU ${GPUS[$k]} (log $LOG_DIR/prompts/shard_$k.log)"
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
for k in $(seq 0 $((N - 1))); do tail -1 "$LOG_DIR/prompts/shard_$k.log"; done
n=$(find "$PROMPTS_DIR" -name '*.wav' ! -name '*.tmp.wav' | wc -l)
echo "PROMPTS: $n files in $PROMPTS_DIR"
[ $rc -eq 0 ] || die "a prompt shard failed (see $LOG_DIR/prompts/)"
