#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${QWEN4_MODEL_PATH:-/models/qwen4-35b-a3b/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf}"
MMPROJ_PATH="${QWEN4_MMPROJ_PATH:-/models/qwen4-35b-a3b/mmproj-Q8_0.gguf}"
ALIAS="${QWEN4_ALIAS:-qwen4-35b-a3b}"
PORT="${QWEN4_PORT:-18001}"
CTX_SIZE="${QWEN4_CTX_SIZE:-360448}"
PARALLEL="${QWEN4_PARALLEL:-4}"
UBATCH_SIZE="${QWEN4_UBATCH_SIZE:-512}"
BATCH_SIZE="${QWEN4_BATCH_SIZE:-2048}"
KV_K="${QWEN4_KV_K:-q4_0}"
KV_V="${QWEN4_KV_V:-q4_0}"
DRAFT_KV_K="${QWEN4_DRAFT_KV_K:-q4_0}"
DRAFT_KV_V="${QWEN4_DRAFT_KV_V:-q4_0}"
DRAFT_UBATCH="${QWEN4_DRAFT_UBATCH:-32}"
CACHE_RAM="${QWEN4_CACHE_RAM:-8192}"
CTX_CHECKPOINTS="${QWEN4_CTX_CHECKPOINTS:-12}"
CHECKPOINT_MIN_STEP="${QWEN4_CHECKPOINT_MIN_STEP:-16384}"
DRAFT_N_MAX="${QWEN4_DRAFT_N_MAX:-2}"
IMAGE_MAX_TOKENS="${QWEN4_IMAGE_MAX_TOKENS:-2048}"

ARGS=(
  -m "${MODEL_PATH}"
  --alias "${ALIAS}"
  --host 0.0.0.0
  --port "${PORT}"
  -ngl 999
  -fa on
  --jinja
  --fit off
  -c "${CTX_SIZE}"
  -ub "${UBATCH_SIZE}"
  -b "${BATCH_SIZE}"
  --parallel "${PARALLEL}"
  --kv-unified
  -ctk "${KV_K}"
  -ctv "${KV_V}"
  -ctkd "${DRAFT_KV_K}"
  -ctvd "${DRAFT_KV_V}"
  --spec-type draft-mtp
  --spec-draft-n-max "${DRAFT_N_MAX}"
  --spec-draft-n-ubatch "${DRAFT_UBATCH}"
  --load-mode mmap
  --lazy-mode on
  -ot per_layer_token_embd=CPU
  --cache-ram "${CACHE_RAM}"
  --ctx-checkpoints "${CTX_CHECKPOINTS}"
  --checkpoint-min-step "${CHECKPOINT_MIN_STEP}"
  --temp 1.0
  --top-p 0.95
  --top-k 20
  --min-p 0.0
  --metrics
)

if [[ -n "${MMPROJ_PATH}" && "${MMPROJ_PATH}" != "none" ]]; then
  ARGS+=(--mmproj "${MMPROJ_PATH}")
  if [[ -n "${IMAGE_MAX_TOKENS}" && "${IMAGE_MAX_TOKENS}" != "0" ]]; then
    ARGS+=(--image-max-tokens "${IMAGE_MAX_TOKENS}")
  fi
fi

if [[ -n "${QWEN4_EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  ARGS+=(${QWEN4_EXTRA_ARGS})
fi

exec /app/bin/llama-server "${ARGS[@]}"
