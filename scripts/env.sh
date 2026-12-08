# scripts/env.sh -- common environment for every script of this project (source it, do not run it).
#
# Locations (override any of them in the environment before calling a script):
#   DATA_DIR     teacher dataset            default $ROOT/data/teacher
#   PROMPTS_DIR  user-question WAVs         default $ROOT/data/prompts
#   RUN_DIR      adapter training run       default $ROOT/runs/adapter
#   LOG_DIR      logs of every stage        default $ROOT/logs
#   ADAPTER      adapter for the service    default $RUN_DIR/final.pt
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W="$ROOT/weights"
if [ -z "${PY:-}" ]; then
  if [ -s "$ROOT/.python_path" ]; then PY="$(cat "$ROOT/.python_path")";
  elif [ -x "$ROOT/env/bin/python" ]; then PY="$ROOT/env/bin/python";
  else PY="$(command -v python3 || true)"; fi
fi
export ROOT W PY
export DATA_DIR="${DATA_DIR:-$ROOT/data/teacher}"
export PROMPTS_DIR="${PROMPTS_DIR:-$ROOT/data/prompts}"
export RUN_DIR="${RUN_DIR:-$ROOT/runs/adapter}"
export LOG_DIR="${LOG_DIR:-$ROOT/logs}"
export ADAPTER="${ADAPTER:-$RUN_DIR/final.pt}"
export DESIGN_A_DIR="$ROOT/src/niloys" IMTALKER_DIR="$ROOT/src/imtalker"
export PYTHONPATH="$ROOT/src/niloys:$ROOT/src/moshi_pkg${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-$ROOT/hf}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$ROOT/.cache/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$ROOT/.cache/inductor}"
export TRY19_STUDENT_GRAPH="${TRY19_STUDENT_GRAPH:-1}" TRY19_RENDER_FP16="${TRY19_RENDER_FP16:-1}"
export PYTHONUNBUFFERED=1
# RunPod images export HF_HUB_ENABLE_HF_TRANSFER=1, and huggingface_hub then refuses to download
# unless hf_transfer is importable: turn the accelerator off when it is missing.
if [ "${HF_HUB_ENABLE_HF_TRANSFER:-0}" != "0" ] && [ -n "$PY" ] && ! "$PY" -c 'import hf_transfer' 2>/dev/null; then
  export HF_HUB_ENABLE_HF_TRANSFER=0
fi
mkdir -p "$LOG_DIR"

# number of GPUs this process may use (honours CUDA_VISIBLE_DEVICES); 0 if none
gpu_count() {
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c '[0-9]' || true
  else
    nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true
  fi
}
