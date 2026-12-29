# Build on spark2 from the verified split FP8 rollback image. Supply both
# ARM binaries compiled with segments.patch and engine.patch in the context.
FROM tensorfold-dsv41:segments-c2967321fbbb
ARG IDENT
ARG ABI
ARG SNAPSHOT
ARG PACING=1
ARG BINARY_SHA
ARG WORKER_SHA
ARG AOT_SHA=098fc2c98d5a8e6412ff06622c00df747a684532024f9cb9e48df1998791aaa4
COPY --chmod=444 snapshot/ /opt/tensorfold/snapshot/
COPY --chmod=444 bank.py pin.py handoff.py /opt/tensorfold/bin/
COPY --chmod=755 tensorfold-dsv41 tf-dsv41 /opt/tensorfold/bin/
RUN set -eu; test -n "$IDENT"; cd /opt/tensorfold/snapshot; \
    test "$(cat abi)" = "$ABI"; test "$(sha256sum pack rank0 rank1 | sha256sum | cut -d' ' -f1)" = "$SNAPSHOT"; \
    cd /opt/tensorfold/bin; \
    printf '%s  %s\n' "$BINARY_SHA" tensorfold-dsv41 "$WORKER_SHA" tf-dsv41 | sha256sum --quiet -c -; \
    printf '%s  /assets/aot/aot.json\n' "$AOT_SHA" >/opt/tensorfold/index.sha256
LABEL tf.bank.standby=1 tf.bank.abi=$ABI tf.bank.snapshot=$SNAPSHOT
LABEL tf.hash=$IDENT tf.rank0.sha256=$BINARY_SHA tf.rank1.sha256=$WORKER_SHA \
    tf.aot.sha256=$AOT_SHA tf.split.kv=nvfp4-index-mxfp4 tf.changeset=splitmx-resident-v4-pf2048-ptx
ENV TF_DSV41_PREFILL_PIECES=$PACING TF_SSE_PACE=$PACING
ENV TF_DSV41_PREFILL_ROWS=2048 TF_DSV41_PREFILL_DECODE_ROWS=2048 TF_DSV41_EX_STACKS=1 TF_DSV41_GRAPHS_MAX=24 \
    TF_DSV41_SESSION_SLOTS=1 TF_DSV41_SESSION_RESIDENT=8
# Mia v1.5.2 memory settings. NCCL_PROTO stays automatic because this pair uses the NCCL backend.
ENV TF_DSV41_ARENA=pack TF_DSV41_STREAM_LAZY=1 TF_DSV41_PROGRAMS_MAX=64 \
    MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072 \
    NCCL_MAX_NCHANNELS=4 NCCL_BUFFSIZE=2097152

# The recipe sets a disk session path and mounts /assets on each rank.
# Reject stale writers before they see the 288-byte KV and 68-byte index allocations.
COPY --chmod=755 <<'CHECK' /opt/tensorfold/bin/start-mx
#!/bin/sh
set -eu
unset TF_DSV41_SESSION_DISK
case ${2-} in
    serve|follow) test "${TF_DSV41_ASSETS:-}" = /assets ;;
esac
if [ -n "${TF_DSV41_ASSETS:-}" ] || [ -d /assets/aot ]; then
    test "${TF_DSV41_ASSETS:-/assets}" = /assets
    sha256sum --quiet -c /opt/tensorfold/index.sha256
fi
case "${1-}:${2-}" in
    tensorfold-dsv41:serve|tf-dsv41:follow)
        bin=/opt/tensorfold/bin/"$1"
        test "$1" != tensorfold-dsv41 || export DSV41_STATS=1
        shift
        exec /opt/nvidia/nvidia_entrypoint.sh /usr/bin/python3 -I -B /opt/tensorfold/bin/bank.py "$bin" "$@"
        ;;
esac
exec /opt/nvidia/nvidia_entrypoint.sh "$@"
CHECK
ENTRYPOINT ["/opt/tensorfold/bin/start-mx"]
