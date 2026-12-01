#!/bin/bash
# lost.plus copy of kefallrain/Step-5-Preview-EXL3-2.4bpw-2xSpark serve/launch2.sh with two hooks: HOST (bind address)
# and DOCK_EXTRA (extra docker run args on both ranks, used for the plugin patch mounts). Set by serve.sh.
# Adapted from 0xSero/Step-5-Preview-Four-Sparks@662949a scripts/launch.sh (MIT License, Copyright (c) 2026 0xSero).
# Serve the Step 5 EXL3 checkpoint (p5_assemble.py output, or serve/synth_ckpt.py's synthetic one) with 0xSero's
# step5_spark vLLM image over this cluster's two DGX Sparks: tensor parallel 2 over the CX7 fabric, one head + one worker.
#
# Run on the HEAD Spark (rank 0, serves the API on 127.0.0.1). It starts rank 1 on the worker over ssh, then rank 0.
#
#   serve/launch2.sh [start]        start both ranks, wait for the API
#   serve/launch2.sh stop           stop both ranks and both memory guards
#   serve/launch2.sh status         containers, memory, memory guard on both nodes; API health
#   serve/launch2.sh logs [r0|r1]   follow a rank's container log (default r0)
#
# Changes from the 4-Spark original (notes/laneC.md has the list with reasons):
#   two nodes only, TP=2; BODY_FORMAT=exl3 (no BF16 body copy); routed experts split per expert across both ranks
#   (STEP5_EXPERT_TP=1 ST_EXL3_INTER=768 in ENV_EXTRA: the image does not set them); KV_BYTES 8e9; API on 127.0.0.1:8888,
#   served name step5, no API key unless API_KEY_FILE is set (loopback, like this cluster's other profiles); text only
#   (no --limit-mm-per-prompt; MM_LIMIT='{"image":0,"video":0}' is vLLM's explicit text-only switch, untested here);
#   fabric addresses, interfaces and HCAs never auto-detected: all six come from FABRIC_ENV, checked on each node.
#
# Required (in FABRIC_ENV, default ~/step5/fabric.env, a local file the user fills; never in the repo):
#   HEAD_IP HEAD_IFNAME HEAD_HCAS        head fabric IPv4 / netdev / NCCL HCA list (comma-separated, fabric HCA first)
#   WORKER_IPS WORKER_IFNAMES WORKER_HCAS  the same for the worker
# Optional:  WORKERS (spark-worker: the head's ssh alias for the worker) MODEL_DIR (~/models/step5-exl3)
#            WORKER_MODEL_DIR STATE_DIR (~/.step5-sparks) PORT (8888) MPORT (29665) API_KEY_FILE (none) MEMGUARD_GIB (1)
#            KV_BYTES (8e9 per rank) MAX_LEN (131072) MAX_SEQS (4) BATCH (4096) GPU_UTIL (0.85) DTYPE (float16)
#            NSPEC (2; MTP draft tokens, 0 = off) GRAPH_MODE CAPS EAGER=1 MM_LIMIT SSH_OPTS
#            ROCE (1): RoCEnante small all-reduce / all-gather over RDMA verbs. Unverified at this fabric's path_mtu 1024
#                      (HANDOFF 2026-10-12, gid_index=3 path_mtu=3). Fallback: ROCE=0 (NCCL only) if the start fails in
#                      b12x RoCE setup or the first all-reduce times out.
#            V2_RUNNER (0) SHARED_STREAM_OFF (1, required) EXL3_INT8_GEMV (1) EXTRA="vLLM args" ENV_EXTRA="K=V ..."
#            CLEAR_COMPILE_CACHE=1  WAIT=0
#
# Never caps outputs; never touches GPU power or clocks; prints no addresses.
set -euo pipefail

IMG=${IMG:-ghcr.io/0xsero/step-5-preview-spark@sha256:4e28f849a414a483b44be50a09198d76cbc859096b354796dc25ee2159e05a5e}
SERVED=${SERVED:-step5}
FABRIC_ENV=${FABRIC_ENV:-$HOME/step5/fabric.env}
# shellcheck disable=SC1090
[ -f "$FABRIC_ENV" ] && . "$FABRIC_ENV"
read -r -a WK <<<"${WORKERS:-spark-worker}"
N=$(( ${#WK[@]} + 1 ))
TP=2; PP=1
MODEL_DIR=${MODEL_DIR:-$HOME/models/step5-exl3}
STATE_DIR=${STATE_DIR:-$HOME/.step5-sparks}
API_KEY_FILE=${API_KEY_FILE:-}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8888}; MPORT=${MPORT:-29665}; MEMGUARD_GIB=${MEMGUARD_GIB:-1}
KV_BYTES=${KV_BYTES:-8000000000}       # KV cache bytes per rank (BF16 KV, 35.3 KB/token/rank on the 23 full layers)
MAX_LEN=${MAX_LEN:-131072}             # raise with KV_BYTES after GPU check 2 (262144 needs ~9.2e9)
MAX_SEQS=${MAX_SEQS:-4}
BATCH=${BATCH:-4096}                   # --max-num-batched-tokens (prefill chunk)
GPU_UTIL=${GPU_UTIL:-0.85}
DTYPE=${DTYPE:-float16}                # activations; matches 0xSero's reference setting
NSPEC=${NSPEC:-2}                      # MTP draft tokens (0 = speculative decoding off)
GRAPH_MODE=${GRAPH_MODE:-FULL_DECODE_ONLY}
BODY_FORMAT=${BODY_FORMAT:-exl3}       # exl3/body banks for every batch size; no body-bf16-* files
ROCE=${ROCE:-1}
V2_RUNNER=${V2_RUNNER:-0}
SHARED_STREAM_OFF=${SHARED_STREAM_OFF:-1}
EXL3_INT8_GEMV=${EXL3_INT8_GEMV:-1}
EXL3_PREFILL=${EXL3_PREFILL:-st}; EXL3_PREFILL_MIN_ROWS=${EXL3_PREFILL_MIN_ROWS:-1}
# Expert TP: every rank holds a 1536/TP column slice of every routed expert (plugin exl3_quant.py:37-40, 291-309).
ENV_EXTRA="STEP5_EXPERT_TP=1 ST_EXL3_INTER=768${ENV_EXTRA:+ $ENV_EXTRA}"
HERE=$(cd "$(dirname "$0")" && pwd)

REDACT='s/[0-9]{1,3}(\.[0-9]{1,3}){3}/<ipv4>/g'   # log tails reach the operator's terminal: no addresses
SSH_OPTS=${SSH_OPTS:-}
# shellcheck disable=SC2086
wssh() { local h=$1; shift; timeout "${T:-60}" ssh -o BatchMode=yes -o ConnectTimeout=10 $SSH_OPTS "$h" "$@"; }
rpath() { case "$1" in "$HOME"/*) printf '"$HOME"%q' "${1#"$HOME"}" ;; *) printf '%q' "$1" ;; esac; }
SD_R=$(rpath "$STATE_DIR")
MD_R=$( [ -n "${WORKER_MODEL_DIR:-}" ] && printf '%q' "$WORKER_MODEL_DIR" || rpath "$MODEL_DIR")
W=${WK[0]:-}
key_hdr() { [ -n "$API_KEY_FILE" ] && printf 'Authorization: Bearer %s' "$(cat "$API_KEY_FILE")" || printf 'X-No-Key: 1'; }

# Checks one node's fabric settings without printing the address: $1 ifname, $2 IPv4, $3 HCA list.
FABRIC_CHECK='
ifn=$1; ip4=$2; hcas=$3
ip -4 -o addr show dev "$ifn" 2>/dev/null | grep -qF " $ip4/" || { echo "the configured address is not on $ifn"; exit 1; }
for h in ${hcas//,/ }; do
  grep -q ACTIVE /sys/class/infiniband/"$h"/ports/1/state 2>/dev/null || { echo "HCA $h is not ACTIVE"; exit 1; }
done
echo ok'

case "${1:-start}" in
stop)
  ids=$(timeout 30 docker ps -aq --filter name=st5-r 2>/dev/null || true)
  # shellcheck disable=SC2086
  [ -n "$ids" ] && timeout 60 docker rm -f $ids >/dev/null 2>&1 || true
  bash "$STATE_DIR/memguard.sh" stop 2>/dev/null || true
  echo "head: stopped"
  T=90 wssh "$W" "ids=\$(docker ps -aq --filter name=st5-r); [ -n \"\$ids\" ] && docker rm -f \$ids >/dev/null 2>&1; bash $SD_R/memguard.sh stop 2>/dev/null; true" \
    && echo "r1 $W: stopped" || echo "r1 $W: unreachable, stop it there (docker rm -f st5-r1)" >&2
  exit 0 ;;
status)
  st() {
    echo "docker ps -a --filter name=st5-r --format '{{.Names}} {{.Status}}'; awk '/MemAvailable/{printf \"MemAvailable %.1f GiB\", \$2/1048576}' /proc/meminfo; p=$1/memguard.pid; if [ -f \$p ] && kill -0 \$(cat \$p) 2>/dev/null; then echo ', memguard on'; else echo ', memguard OFF'; fi"
  }
  echo "== r0 (head)"; bash -c "$(st "$(rpath "$STATE_DIR")")" || true
  echo "== r1 $W"; T=20 wssh "$W" "$(st "$SD_R")" || echo "unreachable"
  code=$(curl -s -o /dev/null -w '%{http_code}' -m 5 "http://$HOST:$PORT/health" || true); echo "health: $code"
  exit 0 ;;
logs)
  case "${2:-r0}" in
    r0) docker logs -f --tail 200 st5-r0 ;;
    r1) T=86400 wssh "$W" "docker logs -f --tail 200 st5-r1" ;;
    *) echo "usage: $0 logs [r0|r1]" >&2; exit 2 ;;
  esac
  exit 0 ;;
start) ;;
*) echo "usage: $0 [start|stop|status|logs [r0|r1]]" >&2; exit 2 ;;
esac

[ "$N" = 2 ] || { echo "this launcher is for exactly two Sparks: WORKERS must name one worker (got ${#WK[@]})" >&2; exit 1; }
for v in HEAD_IP HEAD_IFNAME HEAD_HCAS WORKER_IPS WORKER_IFNAMES WORKER_HCAS; do
  [ -n "${!v:-}" ] || { echo "set $v in $FABRIC_ENV (see serve/fabric.env.example); no auto-detection" >&2; exit 1; }
done
command -v python3 >/dev/null || { echo "python3 is required on the head" >&2; exit 1; }
timeout 10 docker info >/dev/null 2>&1 || { echo "docker is not answering on the head" >&2; exit 1; }
[ -z "$API_KEY_FILE" ] || [ -s "$API_KEY_FILE" ] || { echo "API_KEY_FILE $API_KEY_FILE is empty or missing" >&2; exit 1; }

# ---- fabric: explicit per-node interface, IPv4 and HCA order (FABRIC_ENV), checked on each node -------------------
W_IP=${WORKER_IPS%% *}; W_IF=${WORKER_IFNAMES%% *}; W_HCA=${WORKER_HCAS%% *}
r=$(bash -c "$FABRIC_CHECK" _ "$HEAD_IFNAME" "$HEAD_IP" "$HEAD_HCAS") || { echo "head fabric: $r" >&2; exit 1; }
echo "r0 head  fabric $HEAD_IFNAME, HCAs $HEAD_HCAS: $r; model $MODEL_DIR"
r=$(printf '%s\n' "$FABRIC_CHECK" | T=20 wssh "$W" "bash -s -- $(printf '%q %q %q' "$W_IF" "$W_IP" "$W_HCA")") \
  || { echo "r1 $W fabric: ${r:-ssh failed (key auth from the head is required)}" >&2; exit 1; }
echo "r1 $W  fabric $W_IF, HCAs $W_HCA: $r"
[ "${W_IP%.*}" = "${HEAD_IP%.*}" ] || echo "warning: the worker's fabric address is not in the head's /24" >&2

# ---- preflight: full checkpoint on both nodes, image present --------------------------------------------------------
python3 "$HERE/verify.py" --body-format "$BODY_FORMAT" "$MODEL_DIR" || { echo "head: checkpoint incomplete" >&2; exit 1; }
T=900 wssh "$W" "python3 - --body-format $BODY_FORMAT $MD_R" < "$HERE/verify.py" \
  || { echo "$W: checkpoint incomplete on the worker" >&2; exit 1; }
docker image inspect "$IMG" >/dev/null 2>&1 || timeout 3600 docker pull "$IMG"
T=3600 wssh "$W" "docker image inspect $(printf %q "$IMG") >/dev/null 2>&1 || docker pull $(printf %q "$IMG")"

# ---- vLLM configuration ----------------------------------------------------------------------------------------------
CAP=$((MAX_SEQS * (NSPEC + 1)))
CAPS=${CAPS:-$(python3 -c "c=$CAP;print(','.join(map(str,sorted(set([x for x in (1,2,4) if x<=c]+list(range(8,c+1,8))+[c])))))")}
COMP=$(printf '{"cudagraph_mode":"%s","cudagraph_capture_sizes":[%s]}' "$GRAPH_MODE" "$CAPS")

envs() {  # $1 host ip, $2 ifname, $3 hcas  ->  shell-quoted "-e K=V" list
  local a=(-e CUDA_VISIBLE_DEVICES=0 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_HOST_IP="$1"
    -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e VLLM_USE_V2_MODEL_RUNNER="$V2_RUNNER" -e VLLM_USE_BREAKABLE_CUDAGRAPH=0
    -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
    -e OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" -e MALLOC_ARENA_MAX=2 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    -e VLLM_ENABLE_PCIE_ALLREDUCE=0 -e NCCL_IB_DISABLE=0 -e NCCL_NET_PLUGIN=none -e NCCL_IB_GID_INDEX=3
    -e NCCL_IB_HCA="$3" -e NCCL_IB_MERGE_NICS=1 -e NCCL_SOCKET_IFNAME="$2" -e GLOO_SOCKET_IFNAME="$2"
    -e NCCL_DEBUG=WARN -e NCCL_RAS_ENABLE=0 -e NCCL_PROTO="${NCCL_PROTO:-Simple}"
    -e XDG_CACHE_HOME=/cache -e B12X_COMPILE_CACHE_DIR=/cache/b12x
    -e ST_EXL3_PREFILL="$EXL3_PREFILL" -e ST_EXL3_PREFILL_MIN_ROWS="$EXL3_PREFILL_MIN_ROWS" -e STEP5_MODEL_DIR=/model
    -e STEP5_BODY_FORMAT="$BODY_FORMAT" -e EXL3_INT8_GEMV="$EXL3_INT8_GEMV"
    # REQUIRED (=1): the shared expert on a side stream deadlocks against the persistent exl3_moe kernel (0xSero).
    -e VLLM_DISABLE_SHARED_EXPERTS_STREAM="$SHARED_STREAM_OFF")
  if [ "$ROCE" = 1 ]; then
    a+=(-e VLLM_ENABLE_ROCE_ALLREDUCE=1 -e VLLM_ROCE_ALLREDUCE_MAX_SIZE=2MB -e VLLM_ROCE_ALLGATHER_MAX_SIZE=16MB
        -e B12X_ROCE_CACHE_DIR=/cache/b12x-roce -e B12X_ROCE_TRAFFIC_CLASS=106 -e NCCL_IB_TC=106)
  fi
  local kv; for kv in $ENV_EXTRA; do a+=(-e "$kv"); done
  printf '%q ' "${a[@]}"
}
dock() {  # $1 model dir word, $2 state dir word (already shell-quoted)
  echo "-d --gpus all --network host --ipc host --privileged --ulimit memlock=-1 --ulimit nofile=1048576:1048576" \
    "--shm-size 32g -v $1:/model:ro -v $2/cache:/cache ${DOCK_EXTRA:-}"
}
ARGS=(/model --served-model-name "$SERVED" --dtype "$DTYPE" --tensor-parallel-size "$TP" --pipeline-parallel-size "$PP"
  --nnodes "$N" --master-addr "$HEAD_IP" --master-port "$MPORT"
  --kv-cache-memory-bytes "$KV_BYTES" --gpu-memory-utilization "$GPU_UTIL"
  --max-model-len "$MAX_LEN" --max-num-seqs "$MAX_SEQS" --max-num-batched-tokens "$BATCH"
  --enable-chunked-prefill --enable-prefix-caching --safetensors-load-strategy lazy --generation-config vllm)
[ -n "${MM_LIMIT:-}" ] && ARGS+=(--limit-mm-per-prompt "$MM_LIMIT")
if [ -n "${EAGER:-}" ]; then ARGS+=(--enforce-eager); else ARGS+=(--compilation-config "$COMP"); fi
[ "$NSPEC" -gt 0 ] && ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$NSPEC}")
[ -n "${EXTRA:-}" ] && { read -r -a ex <<<"$EXTRA"; ARGS+=("${ex[@]}"); }
q() { printf '%q ' "$@"; }
KEY_ARGS=""
[ -n "$API_KEY_FILE" ] && KEY_ARGS="--api-key \"\$(cat $(q "$API_KEY_FILE"))\""

# torch.compile AOT cache is keyed on the model, not the plugin settings: clear it on both nodes when this changes.
FP=$(printf '%s\n' "$IMG" "$MODEL_DIR" "$BODY_FORMAT" "$NSPEC" "$TP" "$PP" "$N" "$V2_RUNNER" "$SHARED_STREAM_OFF" \
  "$EXL3_INT8_GEMV" "$ROCE" "$GRAPH_MODE" "$CAPS" "$MAX_SEQS" "$BATCH" "$MAX_LEN" "${EAGER:-}" "${EXTRA:-}" "$ENV_EXTRA" \
  "${MM_LIMIT:-}" | python3 -c 'import hashlib,sys;print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest()[:16])')
cc_cmd() {  # $1 state dir word
  echo "mkdir -p $1/cache; f=$1/cache/fingerprint; if [ \"\$(cat \$f 2>/dev/null)\" != $FP ] || [ ${CLEAR_COMPILE_CACHE:-0} = 1 ]; then" \
    "docker run --rm --entrypoint rm -v $1/cache:/c $(printf %q "$IMG") -rf /c/vllm/torch_compile_cache" \
    "&& echo $FP > \$f && echo \"\$(hostname): torch.compile cache cleared (config fingerprint $FP)\"; fi"
}
# 9>&-: spark-ctl runs this launcher with its job lock open on fd 9; a detached guard must not inherit it (it held
# the lock for two hours on 2026-10-17 and blocked the watcher's automatic restart).
mg_cmd() { echo "nohup setsid bash $1/memguard.sh $MEMGUARD_GIB >/dev/null 2>&1 < /dev/null 9>&- &"; }

# ---- state: caches, memory guards (both nodes) -----------------------------------------------------------------------
mkdir -p "$STATE_DIR/cache"
SD_L=$(rpath "$STATE_DIR")
bash -c "$(cc_cmd "$SD_L")"
cp "$HERE/memguard.sh" "$STATE_DIR/memguard.sh"; bash -c "$(mg_cmd "$SD_L")"
T=30 wssh "$W" "mkdir -p $SD_R/cache && cat > $SD_R/memguard.sh" < "$HERE/memguard.sh"
T=30 wssh "$W" "$(mg_cmd "$SD_R")"
T=300 wssh "$W" "$(cc_cmd "$SD_R")"

# ---- rank 1 on the worker, then rank 0 here ----------------------------------------------------------------------------
T=120 wssh "$W" "docker rm -f st5-r1 >/dev/null 2>&1; docker run --name st5-r1 $(dock "$MD_R" "$SD_R") \
  $(envs "$W_IP" "$W_IF" "$W_HCA") $(q "$IMG") $(q "${ARGS[@]}") --node-rank 1 --headless" >/dev/null
timeout 60 docker rm -f st5-r0 >/dev/null 2>&1 || true
eval "docker run --name st5-r0 $(dock "$(printf %q "$MODEL_DIR")" "$SD_L") $(envs "$HEAD_IP" "$HEAD_IFNAME" "$HEAD_HCAS") \
  $(q "$IMG") $(q "${ARGS[@]}") --node-rank 0 --host $HOST --port $PORT $KEY_ARGS \
  --reasoning-parser step3p5 --tool-call-parser step3p5 --enable-auto-tool-choice \
  --enable-prompt-tokens-details --enable-force-include-usage" >/dev/null
echo "started st5-r0 here and st5-r1 on $W: TP$TP, body $BODY_FORMAT, expert TP, MTP k=$NSPEC, RoCE all-reduce $ROCE," \
  "KV $KV_BYTES B/rank, max len $MAX_LEN, seqs $MAX_SEQS"

# ---- wait for the API (first boot: weights, EXL3 layers, kernel compile, CUDA graphs) ---------------------------------
[ "${WAIT:-1}" = 1 ] || exit 0
t0=$(date +%s)
while :; do
  code=$(curl -s -o /dev/null -w '%{http_code}' -m 5 -H "$(key_hdr)" "http://$HOST:$PORT/v1/models" || true)
  [ "$code" = 200 ] && { echo; echo "ready after $(( $(date +%s) - t0 )) s: http://$HOST:$PORT/v1  model $SERVED"; exit 0; }
  dead=""
  [ "$(docker inspect -f '{{.State.Running}}' st5-r0 2>/dev/null || echo false)" = true ] || dead="r0"
  s=$(T=20 wssh "$W" "docker inspect -f '{{.State.Running}}' st5-r1 2>/dev/null" || echo unknown)
  [ "$s" = false ] && dead="$dead r1"
  if [ -n "$dead" ]; then
    echo; echo "rank(s) exited: $dead. Last log lines:" >&2
    docker logs --tail 40 st5-r0 2>&1 | sed -E "$REDACT; s/^/r0| /" >&2 || true
    T=20 wssh "$W" "docker logs --tail 40 st5-r1 2>&1" | sed -E "$REDACT; s/^/r1| /" >&2 || true
    echo "the other rank is still running and holding memory: run serve/launch2.sh stop" >&2
    exit 1
  fi
  [ $(( $(date +%s) - t0 )) -gt 2700 ] && { echo "not ready after 45 min; check serve/launch2.sh logs" >&2; exit 1; }
  printf '.'; sleep 15
done
