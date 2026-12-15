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
prepared RoPE tables and compiled kernels. The four slots share the KV pool.
Set `KV_SPLIT=1` to distribute compressed KV pages across the Sparks.
The engine replicates the index keys. Check for `TF_DSV41_KV_SPLIT=1`
on both ranks and `split KV dedup` in the rank 0 log.

Set `COMM_BACKEND=nccl` and `NCCL_MAX_CTAS=8` in `keys/keys.env`.
Check for 16 NCCL NET/IB connections per rank on the direct link.
The limit reduced the number of 9,416 KiB shared mappings on spark2
from 128 to 16, freeing about 1 GiB. Set `SERVE_DIP_GIB=2.5` to budget
for serving after boot. Keep the 4 GiB hard floor, 5 GiB target and
runtime memory guard. Check both ranks' post-boot estimates and actual
available memory during long prompts.

### FP8 on both Sparks

Use `tensorfold-dsv41:segments-c2967321fbbb` with `POOL_TOKENS=2101248`.
Each rank reported 1,060 bytes per token and a 2.07 GiB pool with vision
loaded. On the initial FP8 boot and the final rollback, the estimates for
available memory at peak were 4.58 and 4.81 GiB on spark2 and 5.79 and
5.83 GiB on spark1. Both spark2 estimates fell below the 5 GiB target
and cleared the 4 GiB floor.
Both ranks used the same compiled kernels as the 524,288-token pool.

To change the pool size, drain requests and stop
`dsv41-1214-tensorfold.service` on spark2. Confirm both ranks stopped and
port 8891 is free. If the deliberate stop left the unit failed with status
143, run `systemctl --user reset-failed dsv41-1214-tensorfold`. From
`~/dsv41-1214/mia`, run `bash keys/pool2101/select-pool.sh candidate`
to move from 524,288 to 2,101,248 tokens. Use `baseline` for the reverse
transition. The script checks the starting environment and prepared
marker. Restart the unit and verify the pool size and bytes per token in
both rank logs. Return to 524,288 tokens before rolling back the progress
patch.

### Long-context retrieval check

On an idle pair, send one request per case simultaneously. Each case
contains the user message and its expected answer. Use
`temperature=0`, `max_tokens=30`, `chat_template_kwargs.enable_thinking=false`,
`stream=true`, `return_progress=true` and `stream_options.include_usage=true`.
Check for the exact code alone, a normal stop and a final progress count
matching prompt usage.

```python
import random


def retrieval_case(i):
    rng = random.Random(954957 + i)
    records = [f"Box {j:05d} contains parcel {rng.randrange(1_000_000):06d}." for j in range(26_700)]
    code = ("TEAL-7821", "LIME-3405")[i]
    records.insert(8801 + 6400 * i, f"The fox's unique delivery code is {code}.")
    question = "What is the fox's delivery code? Output only the code."
    return "\n".join([f"Manifest {i}", *records, question]), code


cases = [retrieval_case(i) for i in range(2)]
```

Each prompt used 267,035 tokens. Both FP8 runs reached two active
requests and processed the prompts sequentially. The pair returned
both exact codes in 243 seconds on the first run and 241 seconds after
rollback. A separate test reached four active short streams.
Four simultaneous 400,000-token requests remain untested.

| Split KV format tested | Shared tokens | Bytes per token per rank | Exact answers |
| --- | ---: | ---: | ---: |
| FP8 | 2,101,248 | 1,060 | 2/2 |
| NVFP4 | 2,748,416 | 810 | 0/2 |
| NVFP4 with two correction bits per non-rotary value | 2,342,912 | 950 | 0/2 |

The experimental formats passed shorter retrieval probes. On the long
prompts, neither returned a code even with a 768-token reply budget.
Keep FP8 active and repeat the long test before changing cache precision.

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

For the progress patch rollback at 524,288 tokens, drain traffic and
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
