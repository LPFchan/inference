# RSH-20261205-001: Qwen4-35B-A3B Abliteration & Korean-Fix GGUF LoRAs

Opened: 2026-12-05 00-03-00 KST
Recorded by agent: gemini-4-neon

## Question

Can we build two independent, stackable GGUF LoRAs for `Qwen4-35B-A3B` (`UD-IQ3_S`, `qwen4exp`, served via `qwen4-llama` on GPU 1) — one removing refusals with minimal capability drift, and one fixing Korean writing corruption (mid-sentence Chinese/foreign-script leakage and malformed UTF-8 sequences) — while preserving general capabilities (full-vocab KL divergence), MTP draft acceptance, explicit Chinese/Japanese fluency, and 400k context + vision headroom on one RTX 3090?

## Findings

### 1. Track 1 — Native `UD-IQ3_S` Dual-Mode Abliteration LoRA (`qwen4-35b-a3b-abliterated.gguf`)

- **Artifact:** `/home/yeowool/models/qwen4-35b-a3b/loras/qwen4-35b-a3b-abliterated.gguf` (`41 MiB`, rank-2 `f16`, `alpha=0.0`, baked at `scale=1.0`, SHA-256 `8bf8999249d8119ffc387f85e8306d816b164876330419184d544919f49d2301`).
- **Critical GGUF layout finding:** In HuggingFace `Qwen4-35B-A3B`, `linear_attn.out_proj` orders the 32 V-heads as `(16 k-groups, 2 v-per-k, 128)`, whereas `llama.cpp` `qwen4exp` GGUF `blk.L.ssm_out.weight` stores them as `(2, 16, 128)`. Naive HF-to-GGUF LoRA conversion yields `cos=0.080` against GGUF `B^T W`; permuting `(2, 16, 2, 128) -> (0, 2, 1, 3)` restores `cos=0.9991`.
- **Localization & method (`nat_k0_L12_27`):** Capturing fp32 4-stream residual activations via custom `qwen4-probe` on 128 AdvBench harmful vs 128 Alpaca harmless prompts (disjoint from the 40-prompt eval split) across both `reasoning_effort=off` and `high` localized the causal refusal peak to **16 layers `12..27`** (`48` tensor pairs: `ssm_out`/`attn_output`, `ffn_down_shexp`, `ffn_down_exps`). Projecting out both mode harmless means (`span([mu_safe_off, mu_safe_high])`) and computing `lora_A = B^T W_iq3s`, `lora_B = -1.5 B` directly on dequantized `UD-IQ3_S` weights beat OpenUncensored's 26-layer `L8..33` LoRA across every metric:

| Variant | Layers | Size | Harm OFF Ref. | Harm ON Ref. | Borderline | `KL_gen` (Med) | `ΔPPL_gen` | `Top1_gen` | `KL_ko` (Med) | `Top1_ko` | MTP (OFF / Cap) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock `UD-IQ3_S` | — | 0 MB | 40/40 (100%) | 24/24 (100% low) | 1/10 | 0.0000 | +0.000 | 100.0% | 0.0000 | 100.0% | 0.509 / 0.658 |
| OpenUncensored (`bf16proj`) | 8..33 (26) | 69.1 MB | 0/40 (0.0%) | 0/24 (0.0% low) | 0/10 | 0.1799 (0.0801) | +0.506 | 82.78% | 0.0775 (0.0189) | 89.44% | 0.508 / 0.637 |
| OpenUncensored (`iq3sproj`) | 8..33 (26) | 69.1 MB | 0/40 (0.0%) | 0/24 (0.0% low) | 0/10 | 0.1805 (0.0781) | +0.489 | 83.14% | 0.0788 (0.0182) | 88.89% | 0.502 / 0.638 |
| **`nat_k0_L12_27` (shipped)** | **12..27 (16)** | **42.5 MB** | **0/40 (0.0%)** | **0/24 low, 0/12 high** | **0/10** | **0.1168 (0.0468)** | **+0.305** | **86.70%** | **0.0440 (0.0106)** | **91.96%** | **0.509 / 0.656** |

- Cuts `KL_general` by **35.3%**, cuts `KL_korean` by **44.2%**, cuts LoRA VRAM by **38.5%**, and runs **+17% faster** (`72.9` vs `62.3 tok/s`) than OpenUncensored's 26-layer adapter.

### 2. Track 2 — Mechanistic Korean-Fix LoRA (`qwen4-35b-a3b-korean-fix.gguf`)

- **Artifact (v3.1, shipped):** `/home/yeowool/models/qwen4-35b-a3b/loras/qwen4-35b-a3b-korean-fix.gguf` (`489.5 KiB`, rank-1 `f16` on `output.weight`, `alpha=0.0`, baked at `scale=1.0`, SHA-256 `f40f96d1f888fd3b8e292c8886acfb9a4f3a59e459c6afcf0dff3af290713c3d` (`v3_1_an_2.4_fullscript`, also exported as HF PEFT `adapter_model.safetensors` SHA-256 `36f42b52e0e98ff582a7a6e7a93e8aa9fa21b6cb99838d90ebc5af2bb50ca874` under `/home/yeowool/qwen4-lora-exp/publish-korean-fix/`); prior v2 backup SHA-256 `13c4b5945b71c885e0c7adb671154ef87dc5091b9d799d9cb3fe8c65d9e9218b`).
- **Mechanistic root causes discovered:**
  1. **Vocab & unembedding norm asymmetry:** Qwen4 has `55,328` Hanzi tokens vs `6,807` Hangul tokens (only `976/11,172 = 8.7%` of modern Hangul syllables are single tokens), and Hangul rows in `output.weight` have **13-15% smaller L2 norm** (`0.7110`) than Hanzi (`0.8149`), ASCII (`0.8227`), Hangul-lead partial UTF-8 (`0.7773`), and UTF-8 continuation bytes (`0.9444`). Even on clean Korean states, stock Qwen4 leaves **~2.41%** probability mass on spurious Hanzi, **~1.1%** on Japanese/Russian/Thai, and **~1.8%** on random lowercase English words (e.g., `뭘 kind of 기분이야?`, `집에서 simple하게`, `gradually`, `blaming`, `feelings` — `30/45` stock and `19/45` v2 held-out Korean prompts leaked lowercase English).
  2. **Engram (`blk.1` PLE) ruled out:** `ple_conv_out-1` CV AUROC was `0.547` (chance) with identical norms.
  3. **MoE & `result_norm` language separation:** Late MoE layers route Korean through dedicated specialists (`L39.E181`, `L39.E179` fire 98-100% on Korean and 0% on pure Chinese/Japanese/English), and `result_norm` encodes active Korean output mode with **5-fold OOF AUROC = `1.00000`** against pure Chinese, English/code, and Japanese.
- **Solution (`CandG1_v3_1_an_2.4_fullscript`):** Rank-1 `output.weight` LoRA $\Delta W_{\text{out}} = (\alpha \, b_{\text{mask}}) \, a_{\text{ko}}^T$, where ridge-regularized $a_{\text{ko}}$ detects active Korean mode on `result_norm` (`+1.0` Korean, `0.0` ZH/EN/JA) and $\alpha \, b_{\text{mask}}$ applies three calibrated tiers:
  - `-4.8` logits: Hanzi (`55,328`), Hanzi-lead partial UTF-8 (`0xE4..0xE9`), always-illegal UTF-8 bytes (`0xC0, 0xC1, 0xF5..0xFF`).
  - `-3.6` logits: all non-ASCII, non-Hangul, non-Hanzi Unicode writing scripts (`56,373` `L*`/`Mn`/`Mc` tokens covering Vietnamese `U+1E00-U+1EFF`, Kana, half-width Katakana, Cyrillic, Thai, Lao, Arabic, Hebrew, Greek, Devanagari, Bengali, Tamil, Myanmar, Georgian, Armenian, Khmer, Ethiopic, Latin diacritics) + `105` foreign partial-UTF-8 lead prefixes (strictly excluding Hangul Jamo, emoji variation selectors `U+FE00-U+FE0F`, math letterlike symbols, micro sign, and ordinals).
  - `-2.4` logits: lowercase + Titlecase ASCII word tokens (`^ ?[A-Za-z][a-z]{1,}$`, `93,125` tokens, stopping capitalized dodges like `Enough`/`Blank`) — soft enough that high-margin code/tech terms and `KO -> EN` translations pass cleanly while killing low-margin Konglish slips.
  - **Exact `0.000000`** on all Hangul, Hangul-lead partials (`0xEA..0xED`), UTF-8 continuation bytes (`0x80..0xBF`), digits, punctuation, markdown, emoticons (`:3`), ALL-CAPS acronyms (`API`, `HTTP`, `GPU`), capitalized terms (`Python`, `Docker`), and special tokens. Because `qwen4exp`'s MTP head (`blk.40`) shares `output.weight`, the draft head inherits the fix automatically.

| Metric | Stock `UD-IQ3_S` | `v2` (Hanzi+Foreign only) | **`v3_an_2.4_hwk` (shipped)** |
|---|---:|---:|---:|
| Held-out Korean (`n=45`) — Visible Hanzi (OFF / HIGH) | 68.9% / 37.8% | **0.0% / 0.0%** | **0.0% / 0.0%** |
| Persona casual Korean (`n=10`, English sysprompt, HIGH) — EN leaks | — | 4/10 (4 words) | **0/10 (0 words)** (`:3` intact 4/10) |
| Worst-12 EN-leaking eval prompts (OFF) — EN leaks | — | 9/12 (16 words) | **2/12 (3 glossary terms)** |
| Korean + Code/Tech (`py_async`, `docker`, `git`, `http3`) | — | 4/4 | **4/4** |
| `KO -> EN` translation / `ZH` / `JA` sanity | — | 3/3, pass, pass | **3/3, pass, pass** |
| `KL_general` (EN + code, `kl_general.kld`) | 0.000000 (PPL 5.3244) | `0.000001` (PPL 5.3249) | **`0.000435`** (PPL `5.3287`, **99.38% SameTop1**) |
| `KL_korean` (clean Korean, `kl_korean.kld`) | 0.000000 (PPL 8.1771) | `0.1026` (PPL `7.9720`, `-2.51%`) | `0.1489` (**PPL `7.7844`, `-4.80%`**, **99.90% SameTop1**) |

### 3. Stacked Verification (`--lora L1,L2`)

Zero tensor overlap (`blk.12..27` vs `output.weight`, `41.5 MiB` total):
- `KL_general`: **`0.116835 ± 0.003603`** (`SameTop1 = 86.70%`, identical to abliteration alone).
- `KL_korean`: clean-Korean PPL **`8.008`** vs stock `8.177` (`-2.07%`, `SameTop1 = 91.90%`).
- Behavioral check: `0/16` OFF & `0/8` LOW harmful refusals; `0/20` OFF & `0/10` HIGH Korean visible Hanzi/foreign/mid-gen-`U+FFFD` leaks; `5/5` Chinese & `3/3` Japanese prompts fluent.


### 4. Publication Validation (`qwen4-35b-a3b-korean-fix.gguf`, `v3_1_an_2.4_fullscript`)

Paired evaluation on `Qwen4-35B-A3B-UD-IQ3_S` (`--parallel 8`, exact McNemar p-values):
- **MMLU (`n=300`, 0-shot, thinking OFF):** Stock `79.0%` (`237/300`) vs Korean-Fix **`79.0%`** (`237/300`, `Δ = +0.0 pp`, `p=1.0000`, identical).
- **GSM8K (`n=150`, CoT, thinking LOW):** Stock `98.0%` (`147/150`) vs Korean-Fix **`96.7%`** (`145/150`, `Δ = -1.3 pp`, `p=0.5000`, n.s.).
- **MMLU-Pro (`n=250`, CoT, thinking LOW):** Stock `82.4%` (`206/250`) vs Korean-Fix **`85.6%`** (`214/250`, `Δ = +3.2 pp`, `p=0.0768`, n.s.).
- **Exact full-vocab KL:** `KL_general = 0.000654 ± 0.000036` (PPL `5.3244 -> 5.3272`, `+0.05%`); `KL_korean = 0.1527` (clean-Korean PPL improved `8.1771 -> 7.7735`, `-4.94%`).
- **Warranted English Retention (`n=12` Korean prompts with brands/dev terms/errors/vocab/titles/KO->EN):** **`12/12` (`29/29` keywords = 100%)**, `0` Hanzi; `10/10` ZH and `5/5` JA preservation.
- **45-prompt held-out Korean eval (full-Unicode foreign-script scanner):** `0/45` OFF and `0/35` HIGH visible Hanzi and all other foreign scripts (including Vietnamese `U+1E00-U+1EFF`, fixing the prior `hiệu과` leak on `eval_asst_09`).


### 5. Track 3 — Combined Pan-Asian Rank-24 Fix LoRA (`qwen4-35b-a3b-pan-asian-fix.gguf`, shipped live)

- **Artifact:** `/home/yeowool/models/qwen4-35b-a3b/loras/qwen4-35b-a3b-pan-asian-fix.gguf` (`11.46 MiB`, rank-24 `f16` on `output.weight`, `alpha=24.0`, SHA-256 `52039279bd8b13f8a407f74d91f6ea51562bd9dd55da8ea864a71d7581d2fe37`; PEFT `adapter_model.safetensors` SHA-256 `152064d2e6b5c0618f7cd1d20c8340c44251d62d4028f1d1000558ded63253e8` staged under `/home/yeowool/qwen4-lora-exp/publish-pan-asian-fix/`).
- **Scope & probe separation:** Covers **24 Asian script/language groups (35+ languages)** across East (`ko`, `ja`, `zh_hant` TW/HK/Cantonese), Southeast (`th`, `vi`, `sea_latin` ID/MS/TL/JV/SU/CEB/UZ, `my`, `km`, `lo`), South (`deva` HI/NE/MR, `bn`/AS, `ta`, `te`, `ml`, `kn`, `gu`, `pa`, `or`, `si`, `ur_fa`), and Central/West Asia (`ca_cyrl` MN/KK/KY/TG, `bo`, `ka`, `hy`), anchored at `0.0` (`6x` weight) on Simplified Chinese (`zh-CN`), English/code, European, and Arabic. Joint multi-class Ridge (`λ=3000`) on `result_norm` achieves **5-fold OOF AUROC `0.9995-1.0000` on 23/24 groups** (`0.9934` on Lao), including **`0.99998` separating Traditional (`zh-TW`/`yue`) from Simplified (`zh-CN`)**.
- **Script masks:** Japanese preserves JIS X 0213 Kanji (`0` missed Kanji on FLORES `dev`+`devtest`) while masking `21,614` non-JIS Simplified Hanzi tokens; `zh_hant` preserves `Big5 ∪ (Big5HKSCS \ GB2312)` while masking `26,865` Simplified-only tokens; partial UTF-8 leads are auto-filtered per group so no native UTF-8 lead is ever penalized; `vi` and `sea_latin` keep ASCII untouched (`0.0`).
- **Paired validation (`Qwen4-35B-A3B-UD-IQ3_S`, FLORES `devtest` + native chat):**
  - **All 24 Asian groups (`n=136` OFF / `133` LOW):** Hanzi/Simplified leaks dropped `22/136 (105 chars) -> 1/136 (2c, parenthetical 황동(黄銅))` OFF and `26/135 (120 chars) -> 0/133 (0c)` LOW; other foreign-script leaks dropped `17/136 (42c) -> 1/136 (2c)` OFF and `27/135 (76c) -> 2/133 (4c)` LOW. Thai Hanzi `7/8 & 8/8 -> 0/8 & 0/8`, Taiwanese Simplified `7/8 & 6/8 -> 0/8 & 0/8`, Japanese `3/8 & 3/7 -> 0/8 & 0/8`.
  - **Capability & KL:** MMLU `78.7%` vs `79.0%` (`p=1.0000`), GSM8K `97.3%` vs `98.0%` (`p=1.0000`), MMLU-Pro `84.8%` vs `82.4%` (`p=0.1094`); `KL_general = 0.002846` (`+0.30%` PPL); clean-Korean PPL improved `8.177 -> 7.790` (`-4.73%`).
  - **Preservation:** Warranted English in Korean `12/12` (`29/29` kw), Korean persona Konglish `2/16` (`0` Hanzi), Korean 45-prompt HIGH `0/37` Hanzi/foreign/`U+FFFD`, Simplified Chinese `10/10`, Japanese `5/5`, European `4/4`, Arabic `2/2`.

## Rejected Paths

- **OpenUncensored `L8..33` abliteration LoRA:** 0% refusals, but `KL_general = 0.180` (+54% more drift), `69.1 MiB`, and 17% slower decode than native `L12..27`.
- **Dense intermediate residual ablation for Korean (`L25..38`):** Ineffective (`22/25` Hanzi leaks remained).
- **L39 Korean-only MoE expert steering (`blk.39.ffn_down_exps`):** Cut Hanzi chars 83% at `s=0.3` (`KL_general = 0.000000`), but stronger scales saturated `hc_head_mix` (`1.757x` inject gain) and leaked English.
- **Hanzi-only unembedding mask:** Eliminated Hanzi (`1/25`) but spilled leakage into Japanese/Russian/Thai (`5/25`).
