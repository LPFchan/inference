# Step-5-Preview on spark1+spark2: vLLM TP 2 with TensorFold's EXL3 experts kernel

[stepfun-ai/Step-5-Preview](https://huggingface.co/stepfun-ai/Step-5-Preview) (604B MoE, 27B active) at TP 2 on the
two Sparks, from [kefallrain/Step-5-Preview-EXL3-2.4bpw-2xSpark](https://huggingface.co/kefallrain/Step-5-Preview-EXL3-2.4bpw-2xSpark)
(`be84176d`, 184 GB) in 0xSero's step5_spark vLLM image, with the decode patches from
[lepetitprince716-prog/step-5-preview-exl3-vllm-dgx-spark](https://github.com/lepetitprince716-prog/step-5-preview-exl3-vllm-dgx-spark)
(`efa019b`). There is no native TensorFold backend for Step-5 on CUDA (upstream's `step5` family is Metal only); this
recipe grafts TensorFold's grouped EXL3 routed-experts kernel into the vLLM plugin instead. The recipe's numbers:
41-42 tok/s single stream (25 without the patches), 53 / 74 tok/s total at 2 / 4 streams, 131,072-token context,
MTP k=2.

| File | What it is |
| --- | --- |
| `launch2.sh` | The checkpoint's `serve/launch2.sh` with two hooks: `HOST` (bind address) and `DOCK_EXTRA` (extra `docker run` args on both ranks), plus `OMP_NUM_THREADS` defaulting to 2. |
| `serve.sh` | Sets the paths, the patch mounts, `KV_BYTES=11000000000`, `MAX_LEN=409600`, `--kv-cache-dtype nvfp4`, runtime abliteration (`ABLIT=1` default, `ABLIT=0` for stock, `ABLIT_LAMBDA` to override), and the patch env (`ST_EXL3_TF=1` etc.), then runs `launch2.sh`. |
| `fabric.env` | Both Sparks' fabric address, interface and both RoCE HCAs. |
| `step5-ablit.patch` | Adds static runtime directional ablation (`y -= (y @ u) @ v`) on `attn_out` and `ffn_out` of layers listed in `STEP5_ABLIT_FILE` inside `step5.py` (CUDA-graph / `torch.compile` safe; zero ops on inactive layers or when unset). |
| `ablit_L36_47.safetensors` | Per-layer biprojected refusal directions for causal layers 36–47 (`[12, 4096]` fp32, 197 KB, default `lambda=2.8`). See [`RSH-20261203-001`](../../../records/research/RSH-20261203-001-step5-runtime-abliteration.md). |
| `vllm-prompt-progress.patch` | [vLLM PR #40371](https://github.com/vllm-project/vllm/pull/40371) backported to the image's vLLM: a streamed request with `return_progress: true` gets `prompt_progress` chunks, one per 4,096-token prefill chunk. `serve.sh` bind-mounts the patched files from `~/step5/vllm-progress`. |
| `vllm-nvfp4-kv.patch` | Adds `--kv-cache-dtype nvfp4` (FP4 E2M1 + block-16 FP8 E4M3 scales) to vLLM's `TRITON_ATTN` backend for `head_dim=192` on SM121: 3D split-KV Triton decode using hardware `cvt.rn.f16x2.e2m1x2` unpack, plus hybrid FlashAttention v2 prefill (zero-copy FP16 on fresh chunks, prefix-dequant + FA2 on later chunks). Applied into `~/step5/vllm-progress` on both Sparks. |
| `step5-vllm.service` | The systemd user unit on spark2; API on port 8890, served name `Step-5-Preview`. |

## Layout on the Sparks

- spark2 `~/models/Step-5-Preview-EXL3-2.4bpw-2xSpark`: the checkpoint. spark1 reads it over NFS at `/mnt/spark2-models`.
- Both Sparks `~/step5`: the patch repo; `serve/patch/step5_spark/tf_exl3/_C*.so` built on spark2 and copied to spark1.
- spark2 `~/step5/serve/`: this folder's `launch2.sh`, `serve.sh`, `fabric.env` beside the repo's `verify.py` and
  `memguard.sh`. State and caches in `~/.step5-sparks` on each Spark.
- Both Sparks: image `ghcr.io/0xsero/step-5-preview-spark@sha256:4e28f849…` (10.4 GB, arm64).

## Install

1. spark2: `hf download kefallrain/Step-5-Preview-EXL3-2.4bpw-2xSpark --local-dir ~/models/Step-5-Preview-EXL3-2.4bpw-2xSpark`.
2. Both: `git clone https://github.com/lepetitprince716-prog/step-5-preview-exl3-vllm-dgx-spark ~/step5`. Pull the image
   on spark2, `docker save | ssh spark1 docker load` it over the cable, and tag it `step5-spark:4e28f849` on both
   (`serve.sh` runs that tag: a loaded image loses its registry digest, so the digest reference works on spark2 only).
3. spark2: `bash ~/step5/serve/patch/step5_spark/tf_exl3/build.sh` (about 4 minutes, no GPU), then copy `tf_exl3` to
   spark1's `~/step5/serve/patch/step5_spark/`. Apply `step5-ablit.patch` in `~/step5` (`git apply`) and copy
   `ablit_L36_47.safetensors` to `~/step5/serve/patch/step5_spark/` on both Sparks.
4. Both: copy the image's `vllm` package files the patches touch to `~/step5/vllm-progress/vllm/...` (same relative
   paths) and `patch -p1` them there with `vllm-prompt-progress.patch` and `vllm-nvfp4-kv.patch`.
5. spark2: copy `launch2.sh`, `serve.sh`, `fabric.env` to `~/step5/serve/` and the unit to `~/.config/systemd/user/`.
   It conflicts with `dsv41-tensorfold.service` and `inkling2-tensorfold.service` (each pair needs nearly all of both
   Sparks' memory): `systemctl --user enable --now step5-vllm`. The first boot takes 10-13 minutes.
6. `bash ~/step5/serve/serve.sh status` / `logs r0` / `logs r1`.

## Measured here (2026-12-02, NVFP4 KV + hybrid FA2 prefill)

- Boot: 11-14 minutes with compile cache warm (15.5 minutes cold). About 5.0-6.0 GiB stays free idle on each Spark (dips to 3.6-4.4 GiB mid-35k prefill).
- KV cache: 1,020,195 tokens in 11 GB/rank at `MAX_LEN=409600` (2.49x concurrency at 400K; 874,386 at 128k, up from 178,852 at FP16).
- Decode, greedy, single stream (MTP k=2; k=3 ablated slower because verifying 4 tokens adds +15% MoE step time for +8-11% acceptance): short context 34-42 tok/s (63.3-63.6 ms/step); 35k context 32.4-36.6 tok/s
  (71.4-75.6 ms/step, down from 101.3 ms/step / 25.5 tok/s at FP16).
- Prompt: 25,526 tokens in 26.6 s (`smoke.py --long 20000`, vs 27 s at FP16); 35k multi-turn prefix-cached follow-up
  (34,544/34,843 hit) in 1.21 s TTFT.
- `smoke.py`: chat, tool call, reasoning, 25.5k prompt, and 35k buried-needle recall pass.
- Runtime abliteration (`L36..47`, `lambda=2.8`, 2026-12-03): held-out refusal rate dropped from 40/40 (100%) stock to 0/40 (0.0%), benign KL `0.0871` (ΔNLL `+0.0726`, 91.4% top-1 on 1,424 assistant tokens), single-stream code decode 41.0 tok/s, MTP `k=2` mean accepted length 2.29/3.00 (pos0 80.5%, pos1 48.6%), `MemAvailable` 5.0 / 6.0 GiB idle, `smoke.py` (chat, tool call, reasoning) pass. Set `ABLIT=0` to run stock.
