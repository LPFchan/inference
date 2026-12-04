#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${QWEN4_MODEL_PATH:-/models/qwen4-35b-a3b/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf}"
MMPROJ_PATH="${QWEN4_MMPROJ_PATH:-/models/qwen4-35b-a3b/mmproj-BF16.gguf}"
ALIAS="${QWEN4_ALIAS:-qwen4-35b-a3b}"
PORT="${QWEN4_PORT:-18001}"
CTX_SIZE="${QWEN4_CTX_SIZE:-327680}"
UBATCH_SIZE="${QWEN4_UBATCH_SIZE:-512}"
BATCH_SIZE="${QWEN4_BATCH_SIZE:-2048}"
KV_K="${QWEN4_KV_K:-q4_0}"
KV_V="${QWEN4_KV_V:-q4_0}"
# Keep MTP draft KV in f16: quantized draft indexer K triggers an extra ~808 MiB
# dequantization compute buffer, making f16 smaller overall (~1,809 vs ~1,898 MiB).
DRAFT_KV_K="${QWEN4_DRAFT_KV_K:-f16}"
DRAFT_KV_V="${QWEN4_DRAFT_KV_V:-f16}"
CACHE_RAM="${QWEN4_CACHE_RAM:-2048}"
DRAFT_N_MAX="${QWEN4_DRAFT_N_MAX:-2}"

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
  --parallel 1
  -ctk "${KV_K}"
  -ctv "${KV_V}"
  -ctkd "${DRAFT_KV_K}"
  -ctvd "${DRAFT_KV_V}"
  --spec-type draft-mtp
  --spec-draft-n-max "${DRAFT_N_MAX}"
  --load-mode mmap
  --lazy-mode on
  -ot per_layer_token_embd=CPU
  --cache-ram "${CACHE_RAM}"
  --temp 1.0
  --top-p 0.95
  --top-k 20
  --min-p 0.0
  --metrics
)

if [[ -n "${MMPROJ_PATH}" && "${MMPROJ_PATH}" != "none" ]]; then
  ARGS+=(--mmproj "${MMPROJ_PATH}")
fi

if [[ -n "${QWEN4_EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  ARGS+=(${QWEN4_EXTRA_ARGS})
fi

exec /app/bin/llama-server "${ARGS[@]}"
