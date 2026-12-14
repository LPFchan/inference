# RSH-20261215-001: DeepSeek V4.1 Flash 1214 on the two Sparks

Opened: 2026-12-15 00-29-41 KST
Recorded by agent: codex-gpt-6.3-astra

## Can we switch the existing TensorFold service?

Keep 1017 running until a compatible 1214 quantization is available. The
[two-Spark recipe](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/tree/c7f2b85100f0a7b099c92a4e21825e30d93c9c51)
on spark2 matched upstream HEAD at review. Its loader rejected the available
PixelML build before reading any tensor values. [OpenCode Go](https://opencode.ai/zen/go/v1/models)
still advertised Grimoire's fallback as `deepseek/deepseek-v4.1-flash-1017`.

## Preflight evidence

On spark2, separate CPU-only containers ran the installed service image
`tensorfold-dsv41:exl3-tp2-cdecf1de6599` with the network disabled. For
each pack, the input directory held its config, index and sparse files with
the original safetensors headers and file lengths. Only the headers matter
for `tf-dsv41-rank-cache /input /tmp/x RANK 2 --index-only`.

| Checkpoint | Shards | Rank 0 | Rank 1 |
| --- | ---: | --- | --- |
| [Mia EAQ v1 1017, 2.9 bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw/tree/45ee5d0fd106c94a3d77f721e09cbb2f50e5a16b) | 39 | Pass | Pass |
| [PixelML 1214, 3 bpw](https://huggingface.co/PixelML/DeepSeek-V4.1-Flash-1214-EXL3-3bpw/tree/dd1c6a72d023d46de9d6206ba5b9d176f50b3b42) | 46 | `UnsupportedDType` | `UnsupportedDType` |

PixelML quantized the routed experts. Its headers also contain FP8 attention
weights, FP8 scales and I8 tensors in the draft blocks. The
[loader](https://github.com/bertholomus/TensorFold/blob/59402086381a42c74d53053443224eec2790b4c5/zig/src/families/dsv41/checkpoint.zig#L105-L116)
cannot read those types. The split output head expects EXL3 parts where
PixelML supplies a single `head.weight`. Reducing context or disabling
drafting would leave the attention and head mismatch. This test establishes
format compatibility only. It measures neither quality nor peak memory.

## When another build appears

1. Pin the pack and repeat both index checks before downloading weights.
   Compare rank sizes against the current allocation. Each Spark had about
   6 GiB available with 1017 loaded at 524,288 tokens.
2. Fetch both [1214 Engram shards](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
   (47 and 48, 203 GB total). Both match 1017 in byte length and differ in
   SHA-256. Verify hashes on both hosts. Use new cache paths, including the
   explicit `WORKER_CACHE_DIR` in spark2's `scripts/local.sh`, to retain rollback.
3. The base config and tokenizer files match 1017, but the
   [reference encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md)
   changed how it handles control tokens in text. Check the recipe's own
   template with multi-turn tools and images. Verify long context, streaming
   progress and the [checkpoint-specific overlay](../../etc/spark/dsv41/README.md)
   before routing clients. Check the fallback's advertised revision again.
