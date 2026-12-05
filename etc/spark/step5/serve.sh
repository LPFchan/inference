#!/bin/bash
# Step-5-Preview on spark2 (head, rank 0, API) + spark1 (worker, rank 1), vLLM TP 2 with the decode patches
# (TensorFold grouped EXL3 experts, int8 draft heads, fused routing prep, dual-HCA NCCL). Run on spark2.
#   serve.sh [start|stop|status|logs [r0|r1]]
# Needs on both Sparks: ~/step5 (the patch repo, tf_exl3 built) and the serving image. spark1 reads the weights
# from spark2 over NFS (/mnt/spark2-models).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
P=$HOME/step5/serve/patch/step5_spark
D=/usr/local/lib/python3.12/dist-packages/step5_spark
M=Step-5-Preview-EXL3-2.4bpw-2xSpark

mounts=""
for f in skinny.py step5.py step5_mtp.py exl3_quant.py moe_prep.py tf_exl3; do mounts+="-v $P/$f:$D/$f:ro "; done
# Runtime directional ablation on layers 36-47 (set ABLIT=0 for stock, ABLIT_LAMBDA=x to override strength).
if [ "${ABLIT:-1}" != 0 ]; then
  mounts+="-v $P/ablit_L36_47.safetensors:$D/ablit_L36_47.safetensors:ro "
  ablit_env=" STEP5_ABLIT_FILE=$D/ablit_L36_47.safetensors${ABLIT_LAMBDA:+ STEP5_ABLIT_LAMBDA=$ABLIT_LAMBDA}"
else
  ablit_env=""
fi
# vllm-prompt-progress.patch (vLLM PR #40371): streamed requests with return_progress get prompt_progress chunks.
V=$HOME/step5/vllm-progress
for f in $(cd "$V" && find vllm -name "*.py"); do mounts+="-v $V/$f:/usr/local/lib/python3.12/dist-packages/$f:ro "; done

# ghcr.io/0xsero/step-5-preview-spark@sha256:4e28f849…, tagged locally on both Sparks: spark1 got it by docker save/load,
# which drops the registry digest, so the digest reference resolves on spark2 only.
export IMG=step5-spark:4e28f849
export FABRIC_ENV=$HERE/fabric.env
export WORKERS=spark1
export MODEL_DIR=$HOME/models/$M
export WORKER_MODEL_DIR=/mnt/spark2-models/$M
export HOST=${HOST:-0.0.0.0} PORT=${PORT:-8890} SERVED=${SERVED:-Step-5-Preview}
export DOCK_EXTRA=$mounts
export KV_BYTES=${KV_BYTES:-11000000000}
export MAX_LEN=${MAX_LEN:-409600}
export EXTRA="${EXTRA:+$EXTRA }--kv-cache-dtype nvfp4"
export ENV_EXTRA="ST_EXL3_ST_CHUNK_TOKENS=4096 STEP5_SKINNY=router,gproj,draft8,mtp8 ST_EXL3_PREP=1 ST_EXL3_TF=1${ablit_env}"
exec bash "$HERE/launch2.sh" "$@"
