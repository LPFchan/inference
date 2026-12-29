# DeepSeek V4.1 Flash 1214 Keys on two Sparks

Grimoire lists only `DeepSeek-V4.1-Flash-1214` in the model picker. Its
`aliases` list accepts `DeepSeek-V4.1-Flash-1017` for existing clients.
Both names share one remote at `http://spark2.tail.lost.plus:8891` with
`backend-model-id` set to `DeepSeek-V4.1-Flash-1214`. The chat proxy keeps
the requested name in responses. Check the backend's health and token counters
to identify local traffic. Both names retain the OpenCode Go fallback. Its
`deepseek-v4.1-flash` is a floating hosted model without the local Keys edit.

## Reasoning effort

Chat reads `reasoning.supported_efforts` and `reasoning.default_effort`
from Grimoire's `/v1/models`. Both model names accept the top-level
`reasoning_effort` field. Choosing Off sends `none` and disables thinking.
TensorFold renders `low`, `high` (default), and `max` as 50, 75, and 100
on its effort scale. These values guide reasoning within the same
400,000-token request limit.

The picker shows one choice per distinct prompt. After an engine change,
compare `/apply-template` on the Spark with
[DeepSeek's 1214 template](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/chat_template.jinja#L27).
Both map `minimal` to `low`, and `medium` and `xhigh` to `high`.

## Build inputs on spark2

- [Mia EXL3](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/d6b31baf100cc5952ca854a1111f7bbf0bf7545f), 41 verified weight shards.
- [DeepSeek 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522), shards 47 and 48 plus config and index for the external Engram tables. Each rank reads its own local pack. Packing checked 200,004 rows per rank, and the worker transfer included SHA-256 checks of both files and the manifest.
- [Keys 1214](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo/tree/1a12e48df741b3a8033b467319e720c1f51794f0), gated. The SHA-256 of `wo_b_l10_35_1214.safetensors` is `5aa90a52eda65946585a73ca5838c781277a3ca2f6b0ea944dd06dda29253431`. All 48 weight hashes match between its declared DeepSeek base and the pinned source.
- [Mia v1.5.2](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/f8a3630/zig/patches-upstream), TensorFold `83b5b7f186570f74066f31454b43f499d54a8628` plus patches 0001-0118 (117 files, there is no 0089). The original image is `tensorfold-dsv41:dsv41-mul1-tp2-c2340e605303`. Keep our launcher, split pool, Keys weights and memory floors.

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
prepared RoPE tables and compiled kernels. The six slots share the KV pool.
Set `KV_SPLIT=1` to distribute compressed KV pages across the Sparks.
The engine replicates the index keys. Check for `TF_DSV41_KV_SPLIT=1`
on both ranks and `split KV dedup` in the rank 0 log.

Set `COMM_BACKEND=nccl` and `NCCL_MAX_CTAS=8` in `keys/keys.env`.
Check for 8 NCCL NET/IB connections per rank on the direct link.
The limit reduced the number of 9,416 KiB shared mappings on spark2
from 128 to 16, freeing about 1 GiB. Set `SERVE_DIP_GIB=2.5` to budget
for serving after boot. Keep the 4 GiB hard floor, 5 GiB target and
runtime memory guard. Check both ranks' post-boot estimates and actual
available memory during long prompts.

### 4,202,496 shared tokens

Use `POOL_TOKENS=4202496` with FP4 main KV and the MXFP4 index. The pool
costs 530 bytes per token per rank, 2.07 GiB on each Spark. The six
requests together can use at most 2.4M tokens. The remaining pages can
hold conversation prefixes for later turns.

Both ranks use `tensorfold-dsv41:mia152-1ec5015781f3` (previous: `mia152-3ca56428d6ce`) with the
[resident loader](resident/README.md). Changing a compatible image keeps
the sealed weights on each Spark. The new processes start with empty KV
state. The first start on a machine still reads the prepared weights.

Set these variables **on both ranks** in addition to the split settings.

| Variable | Value | Purpose |
| --- | ---: | --- |
| `TF_DSV41_EX_STACKS` | `1` | Reuse the loaded expert weights. Saves 0.55 GiB per rank. |
| `TF_DSV41_PREFILL_ROWS` | `2048` | Use 2,048-token prefill segments with the `RING=4096` kernels. |
| `TF_DSV41_PREFILL_PIECES` | `1` | Admit other requests between prefill pieces. |
| `TF_DSV41_PREFILL_DECODE_ROWS` | `2048` | Keep full 2,048-row prefill pieces while another stream decodes (overrides the 512-row default). |
| `TF_SSE_PACE` | `1` | Smooth ordinary text bursts with a 35 ms maximum hold per burst. |
| `TF_DSV41_GRAPHS_MAX` | `24` | Limit the CUDA graph cache. |
| `TF_DSV41_PROGRAMS_MAX` | `64` | Limit the host program cache. |
| `TF_DSV41_ARENA` | `pack` | Pack boot buffers into one mapping. The weights stay in their own allocation. |
| `TF_DSV41_STREAM_LAZY` | `1` | Hold the long-prompt search scratch only while a long prompt loads. |
| `MALLOC_ARENA_MAX` | `2` | Return boot memory to Linux, with both `MALLOC_*_THRESHOLD_` values at `131072`. |
| `NCCL_MAX_NCHANNELS` | `4` | Use fewer network buffers, with `NCCL_BUFFSIZE=2097152`. |
| `TF_DSV41_SESSIONS` | `1` | Enable prefix reuse. |
| `TF_DSV41_SESSION_SLOTS` | `1` | Allow that cache when multiple slots are live. The service has six slots. |
| `TF_DSV41_SESSION_RESIDENT` | `1000000` | No practical limit on idle conversations. The image default is 8. |
| `TF_DSV41_SESSION_RAM_MIB` | `1024` | Limit snapshot state separately from the pool pages. |

Use the image entrypoint to unset `TF_DSV41_SESSION_DISK` before the
engine starts. This overrides the recipe's default `/sessions` path.
Use the same dedicated runtime and session mounts across compatible images.
Existing disk sessions stay intact. Snapshots can be evicted and are
lost on restart.

### Slots and idle conversations

`keys/keys.env` sets `PARALLEL=6`, `SESSION_RESIDENT=1000000` and
`SESSION_RAM_MIB=1024`. The recipe's `scripts/config.sh` passes the second
one as `TF_DSV41_SESSION_RESIDENT`. Changing `PARALLEL` also changes
`parallel=` in the prepared marker. The compiled kernels are the same for
4, 6, 8 and 12 slots.

A slot holds a reply in progress. Idle conversations stay in the pool until
it or the snapshot budget fills, then the least recently used go first. In a
test with 645-token prompts, the 43 newest of 130 conversations stayed
cached. For long conversations the pool is the limit, about 22 at 190,000
tokens each. All 24 conversations in a rotation of three rounds stayed cached.
With the budget full, two 100,028-token prompts left at least 7.5 GiB
available on both Sparks.

Speed with every slot busy, measured on 2026-12-23 in tokens per second.
Cached chats had 18,000-token prompts.

| Slots | Essays, combined | Essays, each | Code, combined | Cached chats, combined |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 109 | 28 | 122 | 100 |
| 6 | 116 | 21 | 130 | 108 |
| 8 | 127 | 17 | 146 | 125 |
| 12 | 137 | 13 | 157 | not cached |

One to four replies ran at about the same speed on every setup. The
12-slot run lost its cache because the idle limit was still eight.

To return to four slots, stop the service, copy `env.before`,
`prepared.before` and `config.before` from `keys/slots6` over `keys/keys.env`,
`~/.local/state/dsv41-1214-keys/prepared` and `recipe/scripts/config.sh`,
then start it. Do this before `switch.py baseline`, which expects those files.

For private tests add `HOST=127.0.0.1` to `keys/keys.env` before the start.
Grimoire then uses the hosted fallback.

### Verification on the two Sparks

On 2026-12-29, `mia152-1ec5015781f3` (`TF_DSV41_PREFILL_ROWS=2048`, `TF_DSV41_PREFILL_DECODE_ROWS=2048`, Blackwell SM121 PTX `mx_load` and `_dsfp4_rows` kernels, `pf2048-ptxmx` assets) cold-booted in 158 s reading all 44 prepared files per rank (0 built, 0 written). Boot estimates were **5.40 GiB** worst serving on spark2 (`7.94 GiB` idle, `5.46 GiB` floor under multi-slot 301k+267k+167k load) and **7.18 GiB** on spark1 (`9.74 GiB` idle, `7.85 GiB` under load), clearing both the 4.0 GiB hard floor and 5.0 GiB target.

- Idle-GB10 bit-exactness checks passed: `check_mxfp4.py` (`rtol=0, atol=0` for ratios 1 and 2), `check_dsfp4.py` (all 65,024 finite E2M1×E4M3 pairs + BF16 tails bit-for-bit including signed zero), and `check_nvfp4.py` (9,159 rows + both gather paths).
- GB10 microbenchmark of `_stream_rb2` (2,048 query rows at 300k context) dropped from **296.36 ms** (`dfeda15c7b26`) to **148.80 ms** (`f2aab1860080`, 1.99× faster).
- Live cold prefill: 33k needle retrieval `AZURE-5803` at **2,525 tok/s** avg (2,817 tok/s early); 156.8k cold alone at **2,026 tok/s** avg (76.4 s); 267k needle retrieval `TEAL-7821` passed; 301.2k cold while other slots decoded finished in **186.1 s** (**1,540 tok/s** avg, 1,812 → 1,326 tok/s, vs 978 tok/s avg / 295.3 s for 289k on the prior 1,024-row build).
- Gateway smoke tests on `DeepSeek-V4.1-Flash-1214`, alias `DeepSeek-V4.1-Flash-1017`, and tool calling passed.

Earlier checks below ran with four slots and an idle limit of eight.

These checks ran on `mia152-7bb86fcebe1f` on 2026-12-23. The cold
switch from `mia14d` took 189.6 s from stop to health. Each rank read all
44 prepared files, with none rebuilt. After boot the engine estimated 6.13 GiB
free at the worst serving point on spark2 and 7.41 GiB on spark1.
The same estimates on `mia14d` were 4.77 and 6.91 GiB.

A conversation with screenshots in turns 1 and 3 now reuses the
previous turn. Both builds ran the same script with different random text.

| Turn | Prompt tokens | Cached on `mia14d` | Cached on `mia152` | First token before | First token after |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 6.3k | 1,008 | 3,920 | 2.46 s | 1.57 s |
| 3 | 9.3k | 1,008 | 6,336 | 3.74 s | 2.11 s |
| 4 | 11.7k | 1,008 | 9,248 | 4.86 s | 1.90 s |
| 5 | 14.1k | 1,008 | 11,680 | 5.52 s | 1.89 s |

- Both names answered six turns correctly through the gateway, then
  recalled the colors of both images in order.
- Parallel tool calls with quotes and tags, the tool round trip,
  reasoning and prompt progress passed on both names.
- Two replies kept streaming while a 10,515-token image prompt loaded.
  The longest gap was 0.47 s. A fourth request finished in 1.0 s.
- A 400,054-token prompt was rejected. A streamed request gets HTTP 200
  with a `context_length_exceeded` error event. Others get HTTP 400.
- A real client's 180,448-token prompt left 180,432 tokens cached for its next turn.
- Four fresh 33,030 to 35,030-token retrievals returned the exact codes
  with zero cached tokens, then again from the cache.
- Two fresh 267,035-token prompts sent together returned `TEAL-7821` and
  `LIME-3405` in 327.56 s. The same test took 316.58 s on `mia14d`. The
  lowest available memory on spark2 was 5.8 GiB.

Run latency tests on an idle service. A real request takes one of the four
slots, and a test that fills the other three makes the next request queue.

### Earlier FP4 checks

The first corrected FP4 run used `ramfixed-6cba1db5311c` and reported 4,202,496
tokens on **both** ranks. The engine estimated 5.83 GiB available at the
worst serving point on spark2 and 6.97 GiB on spark1.

We repeated the same tests after eight warm reloads of
`ramhot-8c68003ee423`. The two ranks reported the same pool size. A
sample during four-way generation showed 4.60 GiB available on spark2,
above the 4 GiB hard floor and below the 5 GiB target.

| Check | Ordinary load | After eight reloads |
| --- | ---: | ---: |
| Two fresh 267,035-token prompts | 2/2 exact in 324 s | 2/2 exact in 320 s |
| Four fresh 397,952-token prompts | 4/4 exact in 1,126 s | 4/4 exact in 1,116 s |
| Twenty shuffled replays of all six prompts | 120/120 exact in 98 s | 120/120 exact in 68 s |
| Four simultaneous 400,000-token requests | 4/4 full in 51 s | 4/4 full in 50 s |

The engine serialized most prefill even with four active streams. To
test capacity separately from fresh retrieval, we changed the last
instruction to a counting task. Each request used 397,952 prompt tokens
including the cached prefix, then generated 2,048 reply tokens. Tool
round trips, vision, multi-turn chat, streaming progress and usage also
passed. A 400,050-token request returned HTTP 400.

### How the FP4 pool works

This is a port of [DeepSeek's compressed KV](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L740)
and [index quantization](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L526)
to the Mia TensorFold engine. See [section 2.4.4 of the technical report](https://arxiv.org/pdf/2609.19969#page=14).

- The compressor rounds pooled rows to BF16 before RMSNorm. After
  rotation, the main cache holds 512 E2M1 values and 32 E4M3 scales.
  Each group of 16 has its own scale. There is no global scale. Each
  288-byte row lives on one Spark.
- The MXFP4 index stores 128 E2M1 values and four E8M0 scales per key.
  The ranks replicate these 68-byte records. Each query rounds to the
  same grid before BF16 scoring. The sliding window keeps Mia's FP8
  values and BF16 rotary channels.
- Each token contributes 2.5 compressed rows across four source layers.
  Each rank pays `2.5 × (288 / 2 + 68) = 530` bytes. For communication,
  selected rows use the existing 584-byte exchange buffers. Each pair
  of codes travels with its scale. The final 64 channels expand to BF16.
  Both prefill and decode consume the values without requantizing them
  to FP8.

### Rebuild the runtime tree

Set `HERE` to this directory and `MIA` to the Mia checkout at `f8a3630`.
Run from the root of a clean TensorFold tree at the pinned commit.

```sh
set -eu
for patch in "$MIA"/zig/patches-upstream/*.patch "$HERE"/{segments,engine,resident/resident,pieces,sessions-stats,prefill-fill-at}.patch; do
    git apply "$patch"
done
```

Mia 0088, 0091 and 0093 handle images in the prefix cache. A turn after a
screenshot resumes from the end of the previous turn. Before, the engine
read everything after the first image again. [pieces.patch](pieces.patch)
only reports committed prefill progress for each piece. [sessions-stats.patch](sessions-stats.patch) wires `dsv41`'s `sessions_gpu` RAM leaves into TensorFold's standard `Status.PromptCache` and enables `GET /stats` via `DSV41_STATS=1` inside `start-mx` (preserving the loader ABI and `bank.py` portable identity for warm swaps). [prefill-fill-at.patch](prefill-fill-at.patch) enables TensorFold's standard `reports_fill` on `dsv41`'s `vtable_pieces` and updates `stream.fill_at` on `begin`/`piece`/`roundPieces`/`finish`/`join` (plus a `status.publish` after `beginStream` in `lane_rounds.zig`), so `GET /stats` exposes piece-level `fill_prompt_tokens`, `fill_tokens_left`, and `fill_run` instead of `fill_unknown`.

Mia 0081 routes image rows with the model's own image bias. It adds one
tensor to each of the 40 main layers and changes the key of the prepared
weights. See [the converter](resident/README.md#prepared-weights-for-mia-v152).

The engine checks the image encoder with a ping message. Keep `tools/vision`
in the recipe at the same Mia version as the engine. The encoder from
`f740dc9` rejects that message. The recipe's `start.sh` also passes
`MALLOC_ARENA_MAX=2`, `MALLOC_MMAP_THRESHOLD_=131072` and
`MALLOC_TRIM_THRESHOLD_=131072` to the encoder container.

Follow the [resident build steps](resident/README.md#build-a-verified-snapshot)
for the snapshot, image and additional tests. The older 74-patch and
78-patch builds are in this directory's Git history.

### Build the two-rank engine

The engine and compiled kernels must change together. The launch flag
`KFP8` still selects packed keys. An old kernel would write 132 bytes
into a 68-byte record. Use a fresh directory for each build.

1. Use the runtime tree above. With the recipe's compiler, let Zig compile
   every kernel by passing `-Dnvcc` and `-Ddsv41-nvcc` instead of the two
   fatbin options. To reuse compiled kernels, copy them to a **new**
   directory, point `FATBINS` at that absolute path and recompile the
   split kernels from `zig/kernels/cuda/deepseek_v41`.

   ```sh
   for f in kvsplit attn_cuda; do
     nvcc -fatbin -O3 -std=c++17 -I. -gencode=arch=compute_121,code=sm_121 \
       -o "$FATBINS/dsv41_${f%_cuda}.fatbin" "$f.cu"
   done
   ```

   Use the [Zig command below](#streaming-prompt-progress) with the
   updated fatbins and original mailbox. Keep **both** ARM binaries.
2. In a separate copy of the runtime tree apply [host-qa.patch](host-qa.patch).
   It adds the CED replay test target, the FP4 page test and kernel record,
   and adjusts three fixtures for the local settings. Run the host suites
   from the TensorFold root.

   ```sh
   zig build test-dsv41-ced-host test-dsv41-kv \
     test-dsv41-device-host test-dsv41-cuda-host test-dsv41-state \
     test-dsv41-startup-env-host test-dsv41-exl3-prompt-host \
     test-dsv41-prefill-contract-host -j1
   ```

3. Build the native planner with `zig build dsv41-assets` in the
   runtime tree. For each `TF_TP_RANK` run
   `tf-dsv41-assets aot-needs sigs.json needs-r$TF_TP_RANK.json`
   with the split serving settings (`TF_DSV41_PREFILL_ROWS=2048`) and original
   signatures. Both ranks enumerated 348,080 programs with 128 kernel signatures.
4. Apply [index.patch](index.patch) to the original Triton reference
   `c4646171`. It implements MXFP4 index storage (`mx_load` uses contiguous
   64-byte loads, a single 32-bit scale load, and Blackwell SM121 PTX
   `cvt.rn.f16x2.e2m1x2` / `cvt.rn.bf16x2.f32`) and split NVFP4 prefill
   attention (`_dsfp4_rows` uses SM121 PTX `cvt.rn.f16x2.e2m1x2` and
   `cvt.rn.f16x2.e4m3x2`). Use `triton-tools-c2ff5c72` and SM121. Run
   [check_mxfp4.py](check_mxfp4.py) and [check_dsfp4.py](check_dsfp4.py) with
   the patched Python sources and `dsv41_zig_triton` on the import path on an
   idle Spark. Check the packed bytes, paged stores, decoded keys, rotated
   queries, scores, top 512 selections and all 65,024 finite E2M1×E4M3 pairs
   against the references.
5. Build 29 index variants and 27 main-cache variants (18 normalizers, four
   stores and five `RING=4096` attention kernels) for `PREFILL_ROWS=2048`,
   yielding 128 assembled manifest entries (`max shared = 98,304 B`). For
   `PREFILL_ROWS=1024`, [index_assets.py](index_assets.py) also plans three
   `RING=2048` window variants (131 entries total).

Use [index_assets.py](index_assets.py) with absolute paths. Set `BASE` to
the original split FP8 assets, `PLANS` to the directory with the two new
`needs-r*.json` files, `WORK` to a new directory, `REF` to the patched
Triton checkout, and `TOOLS` to the pinned tool directory. Compile inside
the recipe image. No GPU is required for the compilation.

```sh
python3 index_assets.py plan "$BASE" "$PLANS" "$WORK"
for name in index main; do # add `ring` when planning RING=2048 (PREFILL_ROWS=1024)
  python3 "$TOOLS/triton_fill.py" compile --py "$REF/src" \
    --options "$TOOLS/dsv41_triton_options.json" --arch 121 \
    --needs "$WORK/$name.json" --out "$WORK/$name"
done
python3 index_assets.py assemble "$BASE" "$PLANS" "$WORK"
(cd "$WORK/assets" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) >"$WORK/assets.sha256"
```

The output is `$WORK/assets`. Check the file list and run
`sha256sum -c` against the saved hashes on both Sparks before switching.

Run the hardware check on an idle GB10 in the recipe image with the new
KV fatbin. It compares the four compiled writers with the CUDA reference
and an independent CPU calculation. The test checks 9,159 valid rows,
rotations, ties, group closure, padding and noncontiguous page tables.

```sh
python3 check_nvfp4.py "$WORK/assets/aot" "$FATBINS/dsv41_kvsplit.fatbin"
```

The verified `pf2048-ptxmx` manifest SHA-256 is
`098fc2c98d5a8e6412ff06622c00df747a684532024f9cb9e48df1998791aaa4` (previous
`pf1024-fourmx`: `33fac79f34bc61303d3772d242a229af114c8e94b565a9316848158a3749e835`).
The image checks this digest before starting either rank. For a different
build, verify the new manifest and set `AOT_SHA` to its digest in a fresh
Dockerfile before deriving the new image tag.

### Ordinary image

For the cold fallback, build on spark2 from [Dockerfile.mx](Dockerfile.mx). Copy it into a
clean build directory as `Dockerfile` alongside the two new ARM binaries.
Use the matching manifest and verify the full assets on both Sparks.
The entrypoint checks the manifest again before the server and worker start.

```sh
set -eu
sha() { sha256sum "$1" | cut -d' ' -f1; }
id=$(sha256sum Dockerfile tensorfold-dsv41 tf-dsv41 | sha256sum | cut -c1-12)
image="tensorfold-dsv41:ramfixed-$id"
docker buildx build --network none --provenance=false --load \
  --build-arg SOURCE_DATE_EPOCH=0 --build-arg IDENT="$id" \
  --build-arg BINARY_SHA="$(sha tensorfold-dsv41)" \
  --build-arg WORKER_SHA="$(sha tf-dsv41)" -t "$image" .
```

Both fallback ranks use `tensorfold-dsv41:ramfixed-6cba1db5311c`. Verify the executable
SHA-256 values inside the image on each host.

- `tensorfold-dsv41` — `c2a94db61c7fa388524d4db15627c98359132e3ca0ec10aac12e97356d4b680a`
- `tf-dsv41` — `e39a796a49ce8ea820b4dd2bb9fe8fd35707978a17bd5035f86dc04acdc4bff6`

### Rollout and reloads

The prepared weights for `mia14d` and older images, `d746646d…` on
spark2 and `05a34500…` on spark1, were deleted on 2026-12-23. Without them
those images refuse to start. Rebuild both directories with the
[ordinary image](#ordinary-image) first, then check their `pin.py` output
against `snapshot/rank0` and `snapshot/rank1` in
`keys/mia-resident.HeLVV2ZP/mia14d/candidate`.

To return to `mia14d` after that, run the following on spark2 while the
service is idle. It restores the old launcher, image encoder, environment and prepared
marker, then cold-starts. Use `candidate` to switch forward again. If a
start fails, the script puts the other version back.

```sh
cd ~/dsv41-1214/mia/keys/mia-v152
python3 -B switch.py baseline
```

The [image handoff](resident/README.md#switch-compatible-images)
only works between images with the same prepared weights, so it cannot
switch between `mia14*` and `mia152`. Older `mia14*` and `bridge` images
require `mia14d` first. The bridge runs the previous 74-patch binaries
with the new owner. It uses the same FP4 kernels.
Confirm an actual response from the hosted fallback and drain requests
before taking the engine down.

The following legacy selectors require the exact prior environment.
To return to the original `ramhot` setup from the bridge, reverse only
[standby.patch](resident/standby.patch) in the recipe first. Verify
`recipe/start.sh` matches `keys/mia-resident.HeLVV2ZP/start.candidate`
and that no swap is in progress. Then run
`python3 -B keys/mia-resident.HeLVV2ZP/bootstrap.py rollback "$inv"` from
`~/dsv41-1214/mia` on spark2, using the bridge's current invocation ID
after the idle and fallback checks. This restores the old launcher,
environment and marker and performs a cold start.

For a change of KV format from that setup, stop the unit and verify
both ranks have exited as described under
[FP8 rollback](#fp8-rollback). Run the following from `~/dsv41-1214/mia`
on spark2. Each selector checks the current environment and prepared
marker before changing either.

| Transition | Command |
| --- | --- |
| FP8 to ramhot FP4 | `bash keys/ramhot/select-pool.sh candidate` |
| Ramhot FP4 to FP8 | `bash keys/ramhot/select-pool.sh baseline` |
| FP8 to ordinary FP4 | `bash keys/ramfixed/select-pool.sh candidate` |
| Ordinary FP4 to FP8 | `bash keys/ramfixed/select-pool.sh baseline` |

To switch between the FP4 images, return the settings to FP8 while
stopped, then select the other image. Start
`dsv41-1214-tensorfold.service` once. Verify the image, 530 bytes per
token, shared pool size and session settings on both FP4 ranks. Check
the local model names, 400,000-token limit and real gateway traffic.

To check a drained public resident pair without restarting, run the
following on spark2. See [reload.py usage](resident/README.md#before-a-reload)
for a coordinated replacement. The public command waits two extra
seconds to check that the engine stays idle.

```sh
cd ~/dsv41-1214/mia
inv=$(systemctl --user show dsv41-1214-tensorfold -p InvocationID --value)
python3 keys/swap-fast.cxcaA5Wz/coordinator4/reload.py "$inv" tensorfold-dsv41:mia152-7bb86fcebe1f --public --check
```

### FP8 rollback

Use `tensorfold-dsv41:segments-c2967321fbbb` with `POOL_TOKENS=2101248`.
Each rank reported 1,060 bytes per token and a 2.07 GiB pool with vision
loaded. On two FP8 boots, the estimates for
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

### Long-context regression tests

**Start with the GPU merge test.** For prompts longer than 32,768 tokens,
the ratio-two index can split a segment's search over several blocks
of 16,384 keys. Each block produces 512 score and position pairs followed
by scratch space. The merge copies 4,096 bytes per block. An earlier FP4
port interpreted these records as 288-byte cache rows. That corrupted
the selected positions and could terminate a request with
`RowOutsideTable`. It also invalidated the earlier comparisons of FP4
and FP8 retrieval quality.

Keep the two operations separate. Only `nvkv_gather` expands selected
compressed rows into 584-byte exchange records. The index merge uses
`gather_kernel` to copy the score keys unchanged.

Run [check_merge.cu](check_merge.cu) after changing either gather path.
Set `KERNELS` to the patched `zig/kernels/cuda/deepseek_v41` directory.
Use an idle GB10 with the recipe CUDA toolkit.

```sh
nvcc -O3 -std=c++17 -arch=sm_121 -I"$KERNELS" check_merge.cu -o check_merge
./check_merge
```

The test sends deterministic candidates through the engine's CUDA
gather and position selection, then compares all keys and positions
against a CPU sort. It covers six lengths from 32,770 through 400,000.
The broken gather failed all six. The fixed version passed in 0.28–0.29 s
on a GB10, or 2.01 s including compilation. Use the compiled writer
and exchange test above for the FP4 conversion itself.

**Verify the running model.** Use a private head bound to
`127.0.0.1:8891` on spark2 with no active clients. Keep the hosted fallback
available during testing. With fresh prefixes, run the following commands
in order. A restart, a change to the writer or attention kernels, or
a change to the index requires fresh prefill.

```sh
python3 check_retrieval.py --short
python3 check_retrieval.py
python3 check_retrieval.py --near-limit
python3 check_retrieval.py --reuse 20
python3 check_retrieval.py --fill
```

The cold runs check four independent 33–35k controls, two simultaneous
267,035-token prompts, then four simultaneous 397,952-token prompts.
All use temperature zero, thinking off and a 2,048-token reply budget.
Check exact code-only answers, normal stops, prompt progress, usage
and the peak number of active streams. Prefill can serialize even
when every slot is occupied. Use `--budget 30` only to reproduce
the original FP8 control.

For rapid repeats on the **same build**, `--reuse` submits the same two
groups of requests in shuffled order, requires all but at most 512 input
tokens per prompt to be cached, and checks each generated answer.
`--reuse 20` covers 120 answers. Add `--serial` to isolate concurrency
effects. Run these checks before evicting the six histories. Warm runs
exercise cache restoration and generation. Only cold runs exercise the
full index search and cache construction.

Run `--fill` after the shuffled replays. It changes the final question
on each of the four near-limit prompts to a counting task of the same
token length. It
requires four simultaneous streams, cached prefixes, 2,048 generated
tokens each, a length stop and an exact total of 400,000 per request.

For a longer check, run `python3 check_retrieval.py --turnover` next.
It adds six distinct 397,952-token prompts in groups of two and four,
then checks each new answer from its cached prefix. The twelve fresh
prompts span 4,513,590 input tokens in sequence. The pool fits ten
of these prompts at once. On the resident build all six new
retrievals passed, then all six replays matched with 397,936 cached
tokens each. Allow about 30 minutes for this step.

## Streaming prompt progress

The original FP8 and bridge binaries use [segments.patch](segments.patch)
with the whole-prompt scheduler. The current resident build additionally
uses [pieces.patch](pieces.patch) with the adaptive scheduler.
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

The original FP8 image is `tensorfold-dsv41:segments-c2967321fbbb`. Its rank 0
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

For a full checkpoint rollback, first restore the 1017 Engram files on
spark1. They were deleted on 2026-12-23 to make room for new prepared
weights. Copy `config.json`, `model.safetensors.index.json` and shards 47
and 48 (190 GB) from the `1bae0e10…` Hugging Face snapshot on spark2 to
`~/.cache/dsv41-tensorfold/engram-1bae0e10`. Then disable and stop
`dsv41-1214-tensorfold.service` on spark2, enable and start the [1017 service](../dsv41/README.md)
`dsv41-tensorfold.service`. Verify port 8888. To expose the old service
separately, read the 1214 registry entry and copy its remote settings
into a new `DeepSeek-V4.1-Flash-1017` entry. Omit `aliases` and `added`,
set `ctx-size` to 524288, `remote-url` to
`http://spark2.tail.lost.plus:8888` and `backend-model-id` to
`DeepSeek-V4.1-Flash-1017`. Submit the full entry through Grimoire's
registry API. Exact registry names take precedence over aliases.
Warm the old name and check that 1214 uses its hosted fallback.
Reconcile the registry seed with the accepted state.
