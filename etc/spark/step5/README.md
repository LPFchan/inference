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
| `launch2.sh` | The checkpoint's `serve/launch2.sh` with two hooks: `HOST` (bind address) and `DOCK_EXTRA` (extra `docker run` args on both ranks). |
| `serve.sh` | Sets the paths, the patch mounts and the patch env (`ST_EXL3_TF=1` etc.), then runs `launch2.sh`. |
| `fabric.env` | Both Sparks' fabric address, interface and both RoCE HCAs. |
| `vllm-prompt-progress.patch` | [vLLM PR #40371](https://github.com/vllm-project/vllm/pull/40371) backported to the image's vLLM: a streamed request with `return_progress: true` gets `prompt_progress` chunks, one per 4,096-token prefill chunk. `serve.sh` bind-mounts the patched files from `~/step5/vllm-progress`. |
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
   spark1's `~/step5/serve/patch/step5_spark/`.
4. Both: copy the image's `vllm` package files the patch touches to `~/step5/vllm-progress/vllm/...` (same relative
   paths) and `patch -p1` them there with `vllm-prompt-progress.patch`.
5. spark2: copy `launch2.sh`, `serve.sh`, `fabric.env` to `~/step5/serve/` and the unit to `~/.config/systemd/user/`.
   It conflicts with `dsv41-tensorfold.service` and `inkling2-tensorfold.service` (each pair needs nearly all of both
   Sparks' memory): `systemctl --user enable --now step5-vllm`. The first boot takes 10-13 minutes.
6. `bash ~/step5/serve/serve.sh status` / `logs r0` / `logs r1`.

## Measured here (2026-12-01)

- Boot: 15.5 minutes (weights 11.4 minutes, 92.2 GiB a Spark; spark1 reads them over NFS). About 5-6 GiB stays free
  on each Spark.
- Decode, greedy, 384 tokens: one stream 30-42 tok/s (code 42, prose 30-38), 0.19 s to the first token; 2 streams
  42 tok/s total, 4 streams 64.
- Prompt: 25.5k tokens in 27 s (about 950 tok/s).
- `smoke.py`: chat, tool call, reasoning and a 20k-token prompt pass.
