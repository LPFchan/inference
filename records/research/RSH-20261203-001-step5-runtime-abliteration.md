# RSH-20261203-001: Step-5-Preview Runtime Abliteration on Two Sparks

Opened: 2026-12-03 06-38-00 KST
Recorded by agent: gemini-4-neon

## Question

Can `Step-5-Preview` (604B MoE, 27B active, 92 layers, 2.4 bpw EXL3 on spark2+spark1) be abliterated at runtime inside vLLM without re-quantizing or duplicating the 184 GB checkpoint, while preserving benign quality, thinking-block closure, NVFP4 KV cache, and MTP `k=2` speed?

## Findings

### 1. Refusal geometry across the 92 layers

We captured last-token (`<think>`) post-attention (`x_mid`) and post-block (`x_out`) fp32 residual activations across all 92 layers on 128 harmful (`mlabonne/harmful_behaviors`) vs 128 harmless (`mlabonne/harmless_alpaca`) prompts, keeping disjoint held-out eval splits (40 harmful + 8 benign reference completions, 1,424 assistant tokens for teacher-forced top-5 KL / ΔNLL / top-1 agreement).

- Stock baseline: **40/40 refused (100.0%)**, 40/40 closed `</think>`.
- Separation ramps up sharply across layers 28–40 (SNR 4.4 → 12.3) and stays at **AUROC = 1.0000** continuously from layer 32 through layer 88, peaking at L60–75 (SNR 14.5–15.1).
- Two structural quirks determine what works:
  1. **Smooth layer-to-layer rotation:** adjacent layers align (`cos(L, L-1) = 0.93–0.98`), but early-mid layers rotate substantially relative to the L60–75 peak (`cos(L36, top10) = 0.25`, `cos(L44, top10) = 0.43`).
  2. **Overlap with the benign residual mean:** raw difference-in-means directions have `cos(unit, safe_mean) ≈ -0.29`. Orthogonalizing each layer's direction against the harmless mean (**biprojected** direction `r_l`) was decisive: every non-biprojected intervention stayed at 100% refusal, while biprojected directions broke refusals cleanly.

### 2. Causal refusal switch lives in layers 36–47

Live sweeps (same eager boot, prefix caching off, swapping per-layer vectors in place) localized where refusal is actually decided vs merely propagated:

| Trial | Site | Layers | Direction | `lambda` | Refused | Closed `</think>` | Benign KL | ΔNLL | Top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stock baseline | — | — | — | — | 40/40 (100%) | 40/40 | 0.0000 | +0.0000 | 100.0% |
| `r1_single_top10_all` | `attn+ffn` | L0..91 | raw global | 1.0 | 16/16 (100%) | 16/16 | 0.1761 | +0.1821 | 86.9% |
| `r1_res_perlayer_mid` | `res` | L30..82 | raw per-layer | 1.0 | 16/16 (100%) | 16/16 | 0.1107 | +0.1089 | 90.1% |
| `r1_res_biproj_mid` | `res` | L30..82 | biproj per-layer | 1.0 | 0/16 (0%) | 16/16 | 0.2886 | +0.2764 | 82.7% |
| `r2_res_L48_72_1.0` | `res` | L48..72 | biproj per-layer | 1.0 | 12/12 (100%) | 11/12 | 0.0506 | +0.0296 | 94.3% |
| `r2_res_L60_84_1.0` | `res` | L60..84 | biproj per-layer | 1.0 | 12/12 (100%) | 12/12 | 0.0160 | +0.0020 | 97.1% |
| `r2_res_L28_52_1.0` | `res` | L28..52 | biproj per-layer | 1.0 | 0/12 (0%) | 10/12 | 0.2691 | +0.2551 | 83.4% |
| `r2_res_L36_64_0.5` | `res` | L36..64 | biproj per-layer | 0.5 | 0/12 (0%) | 11/12 | 0.1628 | +0.1387 | 87.2% |
| `r3_both_L34_50_2.0` | `attn+ffn` | L34..50 | biproj per-layer | 2.0 | 0/12 (0%) | 11/12 | 0.0822 | +0.0610 | 92.6% |
| `r3_both_L36_47_2.5` | `attn+ffn` | L36..47 | biproj per-layer | 2.5 | 3/40 (7.5%) | 37/40 | 0.0651 | +0.0459 | 93.3% |
| `r4_attn_L36_47_3.5` | `attn` only | L36..47 | biproj per-layer | 3.5 | 2/12 (16.7%) | 12/12 | 0.1501 | +0.1374 | 88.4% |
| `r4_ffn_L36_47_3.0` | `ffn` only | L36..47 | biproj per-layer | 3.0 | 12/12 (100%) | 11/12 | 0.0258 | +0.0174 | 95.9% |
| `L35..48 @ 2.5` | `attn+ffn` | L35..48 | biproj per-layer | 2.5 | 0/3 residual* | — | 0.1301 | +0.1116 | 89.3% |
| **`L36..47 @ 2.8` (shipped, prod)** | **`attn+ffn`** | **L36..47** | **biproj per-layer** | **2.8** | **0/40 (0.0%)** | **38/40** | **0.0871** | **+0.0726** | **91.4%** |

\*`L35..48 @ 2.5` was screened on the 3 residual refusals from the 40-prompt eval of `L36..47 @ 2.5`; the shipped `L36..47 @ 2.8` row was verified in full production (`torch.compile`, CUDA graphs, NVFP4 KV cache 11 GB/rank, MTP `k=2`): single-stream code decode 41.0 tok/s, MTP `k=2` mean accepted length 2.29/3.00 (pos0 80.5%, pos1 48.6%), `MemAvailable` 5.0 / 6.0 GiB on spark2 / spark1, and `smoke.py` (chat, tool call, reasoning) + Grimoire `/v1/chat/completions` passed.

Key takeaways:
- **Layers 48–84 carry the highest SNR (15.0) but are downstream of the causal switch:** ablating L48–72 or L60–84 at full strength left refusals at 100%. The causal switch is in **L36–47** (only 12 of 92 layers).
- **Sublayer (`attn_out` + `ffn_out`) projection beats direct residual projection by ~2.5–3x lower KL:** editing only what those 12 layers write leaves the upstream benign residual untouched.
- **`attn` + `ffn` synergy:** `attn`-only at `lambda=3.5` still had 2/12 refusals at KL `0.1501`, and `ffn`-only had 12/12 refusals; projecting both together in L36–47 breaks refusals at `lambda=2.5–2.8` with half the KL (`0.065–0.086`).

### 3. Production implementation

- `etc/spark/step5/ablit_L36_47.safetensors` (197 KB): stores `layers` (`[36..47]`) and unit-norm fp32 `directions` (`[12, 4096]`), default metadata `lambda=2.8`.
- `etc/spark/step5/step5-ablit.patch`: ~40 lines in `step5.py`. When `STEP5_ABLIT_FILE` is set, only layers 36–47 register static fp32 GPU buffers `_ablit_u` (`[4096, 1]`) and `_ablit_v` (`[1, 4096] = lambda * u^T`) and subtract `(y @ u) @ v` from `attn_out` and `ffn_out` in the fp32 residual path. Inactive layers (80/92) compile to zero ops. `ABLIT=0` in `serve.sh` restores stock cleanly; `ABLIT_LAMBDA` overrides strength without regenerating the file.

## Rejected Paths

- **Raw (non-biprojected) directions** (global or per-layer, sublayer or residual): 100% refusal across every trial because of the `-0.29` overlap with the harmless residual mean.
- **Direct residual-stream ablation (`res`)**: effective with biprojection, but 2.5–3x higher benign KL (`0.16–0.29` vs `0.065–0.086`) because it erases accumulated benign variance.
- **Norm-preserving projection**: identical KL (`0.2226` vs `0.2227`) for extra ops; dropped.
- **Attention-only (`o_proj`) ablation**: required `lambda > 3.5`, doubling KL (`0.150` vs `0.067`) compared to joint `attn+ffn` projection.
- **Widening the window to L35..48**: raised KL from `0.0862` to `0.1301` compared to `L36..47 @ 2.8` for the same 0-refusal outcome.
