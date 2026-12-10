#!/usr/bin/env bash
# scripts/serve.sh -- the real-time avatar service the Qwen voice assistant connects to:
#   Qwen3-TTS clause audio -> Mimi features -> adapter -> IMTalker renderer -> A/V packets.
# The Qwen server then runs with AVATAR_ORIGIN=ws://127.0.0.1:${AVATAR_PORT:-8999}.
#
#   bash scripts/serve.sh [--motion_gain 1.2] [--device cuda:0]
#
# Emotion (optional; notebooks/05_train_emotion_lora + 06_train_emotion_renderer). Unset = the
# original avatar, exactly as before:
#   AVATAR_RENDERER=/path/renderer_emotion.pt   distilled renderer (default: weights/renderer_narrow.pt)
#   AVATAR_EMOTION_PACK=/path/emotion_adapter.pt  emotion LoRA adapter for $ADAPTER
#   AVATAR_EMOTION=happy                        start emotion (none|neutral|happy|sad|angry|surprise|disgust)
#   AVATAR_EMOTION_CFG=1.5  AVATAR_EMOTION_STRENGTH=1.0  AVATAR_EMOTION_OFFSET=0.0
#   AVATAR_EMOTION_CLAMP=                       normalized motion clamp override (0 = off);
#                                               raise it if diagnose_emotion says the pack's clamp
#                                               is clipping a raw-safe pack
# Live change: curl -X POST localhost:8999/emotion -H 'Content-Type: application/json' -d '{"emotion":"sad"}'
#
# Automatic emotion from Aiden's reply text (optional; notebooks/07 + 08; needs AVATAR_EMOTION_PACK):
#   AVATAR_EMOTION_PREDICTOR=/path/emotion_predictor.pt   text emotion predictor pack
#   AVATAR_EMOTION_AUTO=1                     start with auto on (0: off until POST {"auto":true})
#   AVATAR_EMOTION_AUTO_MIN_CONF / _SWITCH_CONF / _MARGIN   decision thresholds (default: the pack's)
#   AVATAR_EMOTION_AUTO_REST_S=2.5            silence before returning to neutral
#   AVATAR_EMOTION_AUTO_NEUTRAL=neutral       neutral|none (none = the original adapter's face)
#   AVATAR_EMOTION_PREDICTOR_DEVICE=          default: the avatar's GPU (cpu also works, ~20-40 ms)
# Toggle live: curl -X POST localhost:8999/emotion -H 'Content-Type: application/json' -d '{"auto":false}'
# (a manual {"emotion":...} pauses auto mode until {"auto":true})
set -u
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ -s "$ADAPTER" ] || { echo "no adapter at $ADAPTER (train first, or set ADAPTER=)"; exit 1; }
RENDERER="${AVATAR_RENDERER:-$W/renderer_narrow.pt}"
[ -s "$RENDERER" ] || { echo "no renderer at $RENDERER"; exit 1; }
EMO_ARGS=()
if [ -n "${AVATAR_EMOTION_PACK:-}" ]; then
  [ -s "$AVATAR_EMOTION_PACK" ] || { echo "no emotion adapter at $AVATAR_EMOTION_PACK"; exit 1; }
  EMO_ARGS+=(--emotion_pack "$AVATAR_EMOTION_PACK")
  [ -n "${AVATAR_EMOTION:-}" ] && EMO_ARGS+=(--emotion "$AVATAR_EMOTION")
  [ -n "${AVATAR_EMOTION_CFG:-}" ] && EMO_ARGS+=(--emotion_cfg "$AVATAR_EMOTION_CFG")
  [ -n "${AVATAR_EMOTION_STRENGTH:-}" ] && EMO_ARGS+=(--emotion_strength "$AVATAR_EMOTION_STRENGTH")
  [ -n "${AVATAR_EMOTION_OFFSET:-}" ] && EMO_ARGS+=(--emotion_offset "$AVATAR_EMOTION_OFFSET")
  [ -n "${AVATAR_EMOTION_CLAMP:-}" ] && EMO_ARGS+=(--emotion_clamp "$AVATAR_EMOTION_CLAMP")
  if [ -n "${AVATAR_EMOTION_PREDICTOR:-}" ]; then
    [ -s "$AVATAR_EMOTION_PREDICTOR" ] || { echo "no emotion predictor at $AVATAR_EMOTION_PREDICTOR"; exit 1; }
    EMO_ARGS+=(--emotion_predictor "$AVATAR_EMOTION_PREDICTOR" --emotion_auto "${AVATAR_EMOTION_AUTO:-1}")
    [ -n "${AVATAR_EMOTION_AUTO_MIN_CONF:-}" ] && EMO_ARGS+=(--emotion_auto_min_conf "$AVATAR_EMOTION_AUTO_MIN_CONF")
    [ -n "${AVATAR_EMOTION_AUTO_SWITCH_CONF:-}" ] && EMO_ARGS+=(--emotion_auto_switch_conf "$AVATAR_EMOTION_AUTO_SWITCH_CONF")
    [ -n "${AVATAR_EMOTION_AUTO_MARGIN:-}" ] && EMO_ARGS+=(--emotion_auto_margin "$AVATAR_EMOTION_AUTO_MARGIN")
    [ -n "${AVATAR_EMOTION_AUTO_REST_S:-}" ] && EMO_ARGS+=(--emotion_auto_rest_s "$AVATAR_EMOTION_AUTO_REST_S")
    [ -n "${AVATAR_EMOTION_AUTO_NEUTRAL:-}" ] && EMO_ARGS+=(--emotion_auto_neutral "$AVATAR_EMOTION_AUTO_NEUTRAL")
    [ -n "${AVATAR_EMOTION_PREDICTOR_DEVICE:-}" ] && EMO_ARGS+=(--emotion_predictor_device "$AVATAR_EMOTION_PREDICTOR_DEVICE")
  fi
elif [ -n "${AVATAR_EMOTION_PREDICTOR:-}" ]; then
  echo "WARNING: AVATAR_EMOTION_PREDICTOR needs AVATAR_EMOTION_PACK (the emotion adapter); auto emotion is off"
fi
exec "$PY" -u -m qwen_avatar.service --student "$ADAPTER" --renderer "$RENDERER" \
  --mimi "$W/mimi.safetensors" --host "${AVATAR_HOST:-127.0.0.1}" --port "${AVATAR_PORT:-8999}" \
  ${EMO_ARGS[@]+"${EMO_ARGS[@]}"} "$@"
