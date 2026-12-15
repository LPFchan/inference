# DeepSeek V4.1 Flash 1214 Keys on two Sparks

Grimoire lists only `DeepSeek-V4.1-Flash-1214` in the model picker. Its
`aliases` list accepts `DeepSeek-V4.1-Flash-1017` for existing clients.
Both names share one remote at `http://spark2.tail.lost.plus:8891` with
`backend-model-id` set to `DeepSeek-V4.1-Flash-1214`. The chat proxy keeps
the requested name in responses. Check the backend's health and token counters
to identify local traffic. Both names retain the OpenCode Go fallback. Its
`deepseek-v4.1-flash` is a floating hosted model without the local Keys edit.

## Build inputs on spark2

- [Mia EXL3](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/d6b31baf100cc5952ca854a1111f7bbf0bf7545f), 41 verified weight shards.
- [DeepSeek 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522), shards 47 and 48 plus config and index for the external Engram tables. Each rank reads its own local pack. Packing checked 200,004 rows per rank, and the worker transfer included SHA-256 checks of both files and the manifest.
- [Keys 1214](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo/tree/1a12e48df741b3a8033b467319e720c1f51794f0), gated. The SHA-256 of `wo_b_l10_35_1214.safetensors` is `5aa90a52eda65946585a73ca5838c781277a3ca2f6b0ea944dd06dda29253431`. All 48 weight hashes match between its declared DeepSeek base and the pinned source.
- [Mia two-Spark recipe](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/f740dc9de257266fe952ec2173fe01d8b4baa88d), TensorFold `83b5b7f1` plus 74 patches. The base image for both ranks is `tensorfold-dsv41:dsv41-mul1-tp2-c2340e605303`.

The deployment files live under `~/dsv41-1214/mia` on spark2. The worker
encoded only the 26 edited attention output matrices in layers 10–35.
`keys/encode.py` expands FP8 using the 32×32 block scales, then uses
ExLlamaV3's uncalibrated 6-bit mul1 encoder. Mean relative weight error
against the Keys matrices was 1.73%. This measures conversion error only.
`keys/graft.py` verifies each input and rewritten shard and builds a fresh
tree with 104 replaced tensors. Untouched shards share inodes with the
staged Mia copy. Treat both trees as immutable. The worker reads the same
tree through read-only NFS at `/mnt/spark2-hf`.

The unit loads `keys/keys.env` and runs `keys/check-keys.sh` before
`recipe/start.sh`. The Keys model has separate prepared weights, sessions
and runtime caches. It uses the 1214 tokenizer, RoPE tables and Engram
data. `keys/split/build.sh` enumerates the kernels for each rank with
`KV_SPLIT=1`, compiles missing kernels in a separate assets directory
and verifies the worker copy by SHA-256. Keep `PREPARE=0` on startup. The
upstream preparation script expects a writable worker model directory.
Use `recipe/scripts/prepare-nfs.sh` only for a fresh installation.

## Memory budget

Set `REQUEST_CONTEXT=400000` in `keys/keys.env` and pass it to
`tensorfold-dsv41 serve --context` on rank 0. This caps the rendered prompt
and reply together at 400,000 tokens. Set `ctx-size` to 400000 on the
1214 registry entry. Keep `TF_DSV41_CONTEXT=524288` on both ranks to match the
prepared RoPE tables and compiled kernels. Set `KV_SPLIT=1` and
`POOL_TOKENS=524288` in `keys/keys.env` on spark2 for both ranks.
TensorFold distributes compressed KV pages across the two Sparks and
replicates the index keys. Four slots share the total token pool, so one
400,000-token request can run alongside shorter conversations. Check for
`TF_DSV41_KV_SPLIT=1` in both containers and `split KV dedup` in the
rank 0 startup log. Set `COMM_BACKEND=nccl` for rank agreement over the
direct link. Check for NCCL NET/IB on each rank before testing prefill.

With vision loaded, each rank reported 1,060 bytes per token and a
0.52 GiB pool. The startup check estimated 4.37 GiB free at peak on
spark2 and 5.49 GiB on spark1. Keep the 4 GiB hard floor. A pool for four
simultaneous 400,000-token requests would require another 1.06 GiB per
rank and push spark2 below that floor.

## Streaming prompt progress

Apply [segments.patch](segments.patch) at the TensorFold source root after
the Mia patches. Keep the whole-prompt scheduler for image embeddings.
On rank 0, a request with `return_progress=true` gets intermediate counts
after the engine commits each segment, including the resumed prefix.
After an intermediate update, LaneHost sends the final count once the
prompt succeeds. Short prompts can finish without progress events.

Build with Zig 0.17.0 and the pinned recipe's compiled CUDA kernels.
Set `FATBINS` to the absolute kernel directory and `MAILBOX` to the matching
`tp_mailbox.fatbin`. Run from the patched source root.

```sh
zig build dsv41-serve -Dtarget=aarch64-linux-gnu.2.39 -Dcpu=cortex_a725 \
  -Dfatbins="$FATBINS" -Ddsv41-fatbins="$FATBINS" -Dtp-fatbin="$MAILBOX" \
  -Dsm=121 -Doptimize=ReleaseFast --prefix "$PWD/candidate" -j1
```

The paired image is `tensorfold-dsv41:segments-c2967321fbbb`. Its rank 0
server SHA-256 is
`8091b235f14ffb59d6f955dc0e1341f61afb66940b6d2cd531552d25d657215e`.
To reproduce the image, copy `candidate/bin/tensorfold-dsv41` over
`/opt/tensorfold/bin/tensorfold-dsv41` in the base image, set
`TF_DSV41_PREFILL_PIECES=0` and assign a new `tf.hash` label. Keep the
original rank 1 binary. See `keys/segments/package.sh` on spark2 for
the build, transfer, rank plan checks and dry run.

To switch between the two verified images on spark2, drain traffic and
stop `dsv41-1214-tensorfold.service`. A deliberate stop can leave the
unit failed with exit status 143. In that case, confirm both ranks stopped
and port 8891 is free before running
`systemctl --user reset-failed dsv41-1214-tensorfold`. From
`~/dsv41-1214/mia`, run `bash keys/segments/select-image.sh candidate`
or use `baseline` to roll back the server. Start the unit and check both
ranks. Both images use the same Keys weights and split KV assets.

Stream a fresh long prompt with usage enabled. Check that
`tensorfold.progress.done` increases to the reported prompt token count
and Grimoire maps `done`, `cached` and `total` to `prompt_progress.processed`,
`cache` and `total` on both names. Verify a two-color image in both reading
directions, a tool round trip and the local token counters.

## Switching and rollback

Only one paired service fits. Check both ranks and the gateway's active
models, confirm fallback availability, and drain running and waiting
requests on the serving port before switching. Check the selected service
with `systemctl --user status` on spark2 and inspect both rank logs.
Confirm the expected model on `/health` and `/v1/models`, then test a
streamed request on each Grimoire name.

For a rollback, disable and stop `dsv41-1214-tensorfold.service` on spark2,
then enable and start the [1017 service](../dsv41/README.md)
`dsv41-tensorfold.service`. Verify port 8888. To expose the old service
separately, read the 1214 registry entry and copy its remote settings
into a new `DeepSeek-V4.1-Flash-1017` entry. Omit `aliases` and `added`,
set `ctx-size` to 524288, `remote-url` to
`http://spark2.tail.lost.plus:8888` and `backend-model-id` to
`DeepSeek-V4.1-Flash-1017`. Submit the full entry through Grimoire's
registry API. Exact registry names take precedence over aliases.
Warm the old name and check that 1214 uses its hosted fallback.
Reconcile the registry seed with the accepted state.
