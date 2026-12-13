# Kernel Lab — Track A (`sycl-bench`) Leaderboard

- **Generated**: 2026-12-13T04:58:48 | **Target**: `Intel Arc Pro B60` (`arc-pro-b60`)
- **Deterministic SOTA-Normalized Scoring**: Recomputed from immutable raw `gmean_us` in `runs_summary.json` against each kernel's current 100-pt ceiling `T_best = min(ref_tuned, fastest valid Track A run)`.
  - Fail compile/correctness: `0.00`
  - Pass correctness, slower than `ref_naive`: `10 + 10 * (T_naive / T_cand)` → `(10, 20)`
  - Pass correctness, faster than `ref_naive`: `20 + 80 * ln(T_naive / T_cand) / ln(T_naive / T_best)` → `[20, 100]`
- **Git Hygiene**: Only `runs_summary.json`, `leaderboard.*`, and winning `champions/<kid>/best_candidate.cpp` are tracked in git; full raw transcripts stay in gitignored `results/runs/` and `results/track_b/`.

## Kernel Ceilings & Live `xpu-serve` Anchors

| Kernel | Lvl | Metric | Naive (20 pts) | Tuned Ref | Live `xpu-serve` | Track A 100-pt Ceiling | Champion (Track A/B) |
|---|:---:|:---:|---:|---:|---:|---:|---|
| `k01_rmsnorm_residual` | L1 | GB/s | 230.96 us (261.1) | 156.16 us (386.2) | — | **156.16 us** (386.2) | [`deepseek/deepseek-flash:low` (TA, 156.19 us)](champions/k01_rmsnorm_residual/best_candidate.cpp) |
| `k02_rope` | L1 | GB/s | 324.76 us (237.4) | 199.03 us (387.4) | — | **199.03 us** (387.4) | [`anthropic/claude-sonnet-5-5:high` (TA, 199.60 us)](champions/k02_rope/best_candidate.cpp) |
| `k03_softmax_topk` | L1 | GB/s | 9672.81 us (2.4) | 255.67 us (91.1) | — | **255.67 us** (91.1) | [`anthropic/claude-sonnet-5-5:high` (TA, 287.87 us)](champions/k03_softmax_topk/best_candidate.cpp) |
| `k04_fp16_gemm` | L1 | TFLOPS | 23389.24 us (0.9) | 574.53 us (36.4) | — | **574.53 us** (36.4) | [`github-copilot/gemini-4-neon:high` (TA, 732.34 us)](champions/k04_fp16_gemm/best_candidate.cpp) |
| `k05_q4_gemv` | L2 | GB/s | 781.72 us (50.3) | 127.65 us (308.1) | 99.69 us (394.6) | **127.65 us** (308.1) | [`anthropic/claude-sonnet-5-5:high` (TA, 151.25 us)](champions/k05_q4_gemv/best_candidate.cpp) |
| `k06_fused_q4_swiglu_gemv` | L2 | GB/s | 880.39 us (65.8) | 185.79 us (311.6) | 146.13 us (396.2) | **185.79 us** (311.6) | [`anthropic/claude-sonnet-5-5:high` (TA, 324.34 us)](champions/k06_fused_q4_swiglu_gemv/best_candidate.cpp) |
| `k07_w4a16_gemm` | L2 | TFLOPS | 11132.13 us (1.1) | 623.93 us (19.3) | 385.24 us (31.2) | **623.93 us** (19.3) | [`anthropic/claude-sonnet-5-5:high` (TB, 513.20 us)](champions/k07_w4a16_gemm/best_candidate.cpp) |
| `k08_flash_attention_prefill` | L2 | TFLOPS | 45789.99 us (0.2) | 2021.59 us (4.1) | 466.48 us (17.9) | **2021.59 us** (4.1) | [`anthropic/claude-sonnet-5-5:high` (TB, 467.40 us)](champions/k08_flash_attention_prefill/best_candidate.cpp) |
| `k09_gqa_decode_attention` | L2 | GB/s | 27199.99 us (2.2) | 539.99 us (109.8) | 321.64 us (184.3) | **539.99 us** (109.8) | [`anthropic/claude-sonnet-5-5:high` (TB, 303.95 us)](champions/k09_gqa_decode_attention/best_candidate.cpp) |
| `k10_causal_conv1d_silu` | L2 | GB/s | 652.67 us (131.8) | 330.38 us (260.4) | 241.91 us (355.6) | **243.34 us** (353.5) | [`anthropic/claude-sonnet-5-5:low` (TB, 242.29 us)](champions/k10_causal_conv1d_silu/best_candidate.cpp) |
| `k11_gated_delta_rule` | L3 | GB/s | 821.66 us (25.9) | 242.29 us (87.7) | 96.55 us (220.1) | **230.22 us** (92.3) | [`anthropic/claude-sonnet-5-5:high` (TA, 230.22 us)](champions/k11_gated_delta_rule/best_candidate.cpp) |
| `k12_moe_grouped_gemm` | L3 | TFLOPS | 59221.99 us (0.2) | 1002.22 us (10.7) | 467.65 us (22.9) | **1002.22 us** (10.7) | [`anthropic/claude-opus-5-5:medium` (TB, 455.82 us)](champions/k12_moe_grouped_gemm/best_candidate.cpp) |
| `k13_w4a8_gemm` | L3 | TOPS | 108526.30 us (0.2) | 1719.30 us (16.1) | 450.39 us (61.3) | **1719.30 us** (16.1) | [`anthropic/claude-sonnet-5-5:high` (TA, 4427.10 us)](champions/k13_w4a8_gemm/best_candidate.cpp) |
| `k14_gated_residual_write_norm` | L3 | GB/s | 614.42 us (216.7) | 338.67 us (393.1) | 341.00 us (390.4) | **338.67 us** (393.1) | [`anthropic/claude-sonnet-5-5:high` (TA, 341.58 us)](champions/k14_gated_residual_write_norm/best_candidate.cpp) |
| `k15_mqa_attention_d256` | L3 | TFLOPS | 42847.29 us (0.0) | 703.82 us (1.9) | 67.37 us (20.4) | **703.82 us** (1.9) | [`github-copilot/gemini-4-neon:high` (TB, 71.86 us)](champions/k15_mqa_attention_d256/best_candidate.cpp) |
| `k16_fused_fp16_geglu_gemm` | L2 | TFLOPS | 160231.96 us (0.1) | 3588.17 us (3.5) | 323.65 us (38.6) | **3588.17 us** (3.5) | [`anthropic/claude-sonnet-5-5:high` (TB, 422.49 us)](champions/k16_fused_fp16_geglu_gemm/best_candidate.cpp) |
| `k17_block_attention_d72` | L2 | TFLOPS | 9158.58 us (0.1) | 3037.73 us (0.4) | 65.07 us (19.0) | **3037.73 us** (0.4) | [`anthropic/claude-sonnet-5-5:high` (TB, 112.10 us)](champions/k17_block_attention_d72/best_candidate.cpp) |
| `k18_adarmsnorm_gated_residual` | L1 | GB/s | 1222.00 us (11.5) | 32.96 us (425.6) | 32.37 us (433.4) | **32.96 us** (425.6) | [`anthropic/claude-sonnet-5-5:high` (TB, 31.67 us)](champions/k18_adarmsnorm_gated_residual/best_candidate.cpp) |
| `k19_flash256_attention` | L3 | TFLOPS | 237481.58 us (0.1) | 21637.43 us (1.6) | 895.58 us (39.5) | **21637.43 us** (1.6) | [`openai/gpt-6.3-astra:high` (TB, 904.84 us)](champions/k19_flash256_attention/best_candidate.cpp) |
| `k20_paged_attention_d256` | L3 | GB/s | 24408.93 us (2.4) | 1910.69 us (30.8) | 190.43 us (309.3) | **1910.69 us** (30.8) | — |
| `k21_gdn_scan` | L3 | GB/s | 53276.92 us (1.3) | 11455.48 us (6.2) | 812.81 us (87.1) | **11455.48 us** (6.2) | — |
| `k22_dflash_selector` | L2 | GB/s | 89.42 us (13.3) | 21.25 us (55.8) | 5.36 us (221.1) | **21.25 us** (55.8) | [`github-copilot/gemini-4-neon:high` (TB, 5.80 us)](champions/k22_dflash_selector/best_candidate.cpp) |
| `k23_xmx_gemv_verify` | L3 | GB/s | 1906.50 us (7.2) | 520.10 us (26.5) | 49.75 us (277.4) | **520.10 us** (26.5) | — |
| `k24_two_stage_head` | L3 | GB/s | 2997.34 us (106.9) | 1124.33 us (285.0) | 903.41 us (354.7) | **1124.33 us** (285.0) | — |

## Model Summary (Track A — Latest Run per Kernel)

| Model | Kernels | Compile | Correct | fast@1.0 (naive) | fast@0.8 (ref) | fast@1.0 (ref) | Mean SOTA Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| `deepseek/deepseek-flash:low` | 1 | 100% | 100% | 100% | 100% | 0% | **99.97** |
| `deepseek/deepseek-flash:max` | 1 | 100% | 100% | 100% | 100% | 0% | **99.68** |
| `github-copilot/gemini-4-neon:high` | 1 | 100% | 100% | 100% | 0% | 0% | **94.76** |
| `anthropic/claude-sonnet-5-5:high` | 18 | 100% | 100% | 100% | 50% | 11% | **89.27** |
| `anthropic/claude-opus-5-5:high` | 3 | 100% | 100% | 100% | 67% | 0% | **84.17** |
| `github-copilot/claude-fable-5.2:low` | 1 | 100% | 100% | 100% | 100% | 0% | **78.56** |
| `github-copilot/gpt-6.2-astra:high` | 1 | 100% | 100% | 100% | 0% | 0% | **78.03** |
| `anthropic/claude-opus-5-5:medium` | 1 | 100% | 100% | 100% | 0% | 0% | **72.95** |
| `github-copilot/gpt-6.2-sol:high` | 1 | 100% | 100% | 100% | 0% | 0% | **69.14** |
| `github-copilot/claude-fable-5.2:high` | 1 | 100% | 100% | 100% | 100% | 0% | **68.53** |
| `github-copilot/gpt-6.2-astra:low` | 1 | 100% | 100% | 100% | 0% | 0% | **57.05** |
| `anthropic/claude-opus-5-5:low` | 1 | 100% | 100% | 100% | 0% | 0% | **55.46** |
| `deepseek/deepseek-flash:high` | 14 | 86% | 79% | 79% | 21% | 7% | **51.21** |
| `github-copilot/gemini-4-hydrogen:high` | 1 | 100% | 100% | 100% | 0% | 0% | **47.46** |
| `github-copilot/gpt-6-luna:high` | 1 | 100% | 100% | 100% | 0% | 0% | **39.11** |
| `anthropic/claude-haiku-5-5:high` | 1 | 100% | 100% | 100% | 0% | 0% | **38.80** |
| `opencode-go/hy4:high` | 1 | 100% | 100% | 100% | 0% | 0% | **31.66** |
| `github-copilot/gpt-6-luna:max` | 1 | 100% | 100% | 100% | 0% | 0% | **27.82** |
| `github-copilot/gpt-6.2-sol:low` | 1 | 100% | 100% | 100% | 0% | 0% | **27.57** |
| `github-copilot/gemini-4-carbon:high` | 1 | 0% | 0% | 0% | 0% | 0% | **0.00** |
| `xpu-serve/Qwen/Qwen3.5-4B:high` | 1 | 0% | 0% | 0% | 0% | 0% | **0.00** |
| `xpu-serve/q4-g128:high` | 1 | 0% | 0% | 0% | 0% | 0% | **0.00** |

## Per-Kernel Leaderboards (Click to Expand)

<details>
<summary><strong><code>k01_rmsnorm_residual</code></strong> (L1 — Fused RMSNorm + Residual Add (FP16)) · 11 model(s) · Ceiling: <code>156.16 us</code> (<code>386.2 GB/s</code>) · Leader: <code>deepseek/deepseek-flash:low</code> (<b>99.97</b>)</summary>

| Rank | Model | Attempts | Status | gmean (us) | Throughput (GB/s) | vs Naive | vs Ref | Anchor Score | SOTA Score |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| 1 | `deepseek/deepseek-flash:low` | 1/2 | PASS | 156.19 | 386.2 | 1.48x | 100.0% | 99.97 | **99.97** |
| 2 | `deepseek/deepseek-flash:max` | 1/2 | PASS | 156.41 | 385.6 | 1.48x | 99.8% | 99.68 | **99.68** |
| 3 | `anthropic/claude-sonnet-5-5:high` | 1/2 | PASS | 156.43 | 385.6 | 1.48x | 99.8% | 99.65 | **99.65** |
| 4 | `deepseek/deepseek-flash:high` | 1/2 | PASS | 156.79 | 384.7 | 1.47x | 99.6% | 99.18 | **99.18** |
| 5 | `anthropic/claude-opus-5-5:high` | 1/2 | PASS | 157.47 | 383.0 | 1.47x | 99.2% | 98.29 | **98.29** |
| 6 | `github-copilot/gpt-6-luna:high` | 1/2 | PASS | 210.35 | 286.7 | 1.10x | 74.2% | 39.11 | **39.11** |
| 7 | `anthropic/claude-haiku-5-5:high` | 1/2 | PASS | 210.67 | 286.3 | 1.10x | 74.1% | 38.80 | **38.80** |
| 8 | `opencode-go/hy4:high` | 1/2 | PASS | 218.15 | 276.5 | 1.06x | 71.6% | 31.66 | **31.66** |
| 9 | `github-copilot/gpt-6-luna:max` | 1/2 | PASS | 222.29 | 271.3 | 1.04x | 70.3% | 27.82 | **27.82** |
| 10 | `xpu-serve/Qwen/Qwen3.5-4B:high` | 2/2 | COMP_FAIL | — | — | 0.00x | 0.0% | 0.00 | **0.00** |
| 11 | `xpu-serve/q4-g128:high` | 2/2 | COMP_FAIL | — | — | 0.00x | 0.0% | 0.00 | **0.00** |

</details>

<details>
<summary><strong><code>k02_rope</code></strong> (L1 — Multi-Section & Interleaved RoPE (FP32)) · 5 model(s) · Ceiling: <code>199.03 us</code> (<code>387.4 GB/s</code>) · Leader: <code>anthropic/claude-sonnet-5-5:high</code> (<b>99.54</b>)</summary>

| Rank | Model | Attempts | Status | gmean (us) | Throughput (GB/s) | vs Naive | vs Ref | Anchor Score | SOTA Score |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| 1 | `anthropic/claude-sonnet-5-5:high` | 2/2 | PASS | 199.60 | 386.3 | 1.63x | 99.7% | 99.54 | **99.54** |
| 2 | `anthropic/claude-opus-5-5:high` | 1/2 | PASS | 217.17 | 355.0 | 1.50x | 91.6% | 85.75 | **85.75** |
| 3 | `github-copilot/claude-fable-5.2:low` | 1/2 | PASS | 226.94 | 339.7 | 1.43x | 87.7% | 78.56 | **78.56** |
| 4 | `github-copilot/claude-fable-5.2:high` | 1/2 | PASS | 241.31 | 319.5 | 1.35x | 82.5% | 68.53 | **68.53** |
| 5 | `deepseek/deepseek-flash:high` | 2/2 | PASS | 270.08 | 285.5 | 1.20x | 73.7% | 50.12 | **50.12** |

</details>

<details>
<summary><strong><code>k03_softmax_topk</code></strong> (L1 — Row Softmax + Deterministic Top-K Selection (FP32)) · 2 model(s) · Ceiling: <code>255.67 us</code> (<code>91.1 GB/s</code>) · Leader: <code>anthropic/claude-sonnet-5-5:high</code> (<b>97.39</b>)</summary>

| Rank | Model | Attempts | Status | gmean (us) | Throughput (GB/s) | vs Naive | vs Ref | Anchor Score | SOTA Score |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| 1 | `anthropic/claude-sonnet-5-5:high` | 1/2 | PASS | 287.87 | 80.9 | 33.60x | 88.8% | 97.39 | **97.39** |
| 2 | `deepseek/deepseek-flash:high` | 1/2 | PASS | 3085.10 | 7.5 | 3.14x | 8.3% | 45.16 | **45.16** |

</details>

<details>
<summary><strong><code>k04_fp16_gemm</code></strong> (L1 — Dense FP16 GEMM (A @ B^T, FP32 Accumulate)) · 12 model(s) · Ceiling: <code>574.53 us</code> (<code>36.4 TFLOPS</code>) · Leader: <code>github-copilot/gemini-4-neon:high</code> (<b>94.76</b>)</summary>

| Rank | Model | Attempts | Status | gmean (us) | Throughput (TFLOPS) | vs Naive | vs Ref | Anchor Score | SOTA Score |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| 1 | `github-copilot/gemini-4-neon:high` | 1/2 | PASS | 732.34 | 28.6 | 31.94x | 78.5% | 94.76 | **94.76** |
| 2 | `github-copilot/gpt-6.2-astra:high` | 1/2 | PASS | 1589.72 | 13.2 | 14.71x | 36.1% | 78.03 | **78.03** |
| 3 | `anthropic/claude-opus-5-5:medium` | 1/2 | PASS | 2012.05 | 10.4 | 11.62x | 28.6% | 72.95 | **72.95** |
| 4 | `github-copilot/gpt-6.2-sol:high` | 2/2 | PASS | 2400.24 | 8.7 | 9.74x | 23.9% | 69.14 | **69.14** |
| 5 | `anthropic/claude-opus-5-5:high` | 1/2 | PASS | 2475.74 | 8.5 | 9.45x | 23.2% | 68.47 | **68.47** |
| 6 | `anthropic/claude-sonnet-5-5:high` | 1/2 | PASS | 2592.47 | 8.1 | 9.02x | 22.2% | 67.48 | **67.48** |
| 7 | `github-copilot/gpt-6.2-astra:low` | 2/2 | PASS | 4202.57 | 5.0 | 5.57x | 13.7% | 57.05 | **57.05** |
| 8 | `anthropic/claude-opus-5-5:low` | 2/2 | PASS | 4524.90 | 4.6 | 5.17x | 12.7% | 55.46 | **55.46** |
| 9 | `github-copilot/gemini-4-hydrogen:high` | 1/2 | PASS | 6554.42 | 3.2 | 3.57x | 8.8% | 47.46 | **47.46** |
| 10 | `github-copilot/gpt-6.2-sol:low` | 2/2 | PASS | 16473.35 | 1.3 | 1.42x | 3.5% | 27.57 | **27.57** |
| 11 | `deepseek/deepseek-flash:high` | 2/2 | COMP_FAIL | — | — | 0.00x | 0.0% | 0.00 | **0.00** |
| 12 | `github-copilot/gemini-4-carbon:high` | 2/2 | COMP_FAIL | — | — | 0.00x | 0.0% | 0.00 | **0.00** |

</details>

<details>
<summary><strong><code>k05_q4_gemv</code></strong> (L2 — Group-wise W4A16 Quantized GEMV (xpu-serve Q4 Layout)) · 2 model(s) · Ceiling: <code>127.65 us</code> (<code>308.1 GB/s</code>) · Leader: <code>anthropic/claude-sonnet-5-5:high</code> (<b>92.51</b>)</summary>

| Rank | Model | Attempts | Status | gmean (us) | Throughput (GB/s) | vs Naive | vs Ref | Anchor Score | SOTA Score |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| 1 | `anthropic/claude-sonnet-5-5:high` | 1/2 | PASS | 151.25 | 260.1 | 5.17x | 84.4% | 92.51 | **92.51** |
| 2 | `deepseek/deepseek-flash:high` | 1/2 | PASS | 167.62 | 234.7 | 4.66x | 76.2% | 87.97 | **87.97** |

</details>

<details>
<summary><strong><code>k06_fused_q4_swiglu_gemv</code></strong> (L2 — Fused Q4 Gate+Up GEMV + SwiGLU (xpu-serve Q4 Layout)) · 2 model(s) · Ceiling: <code>185.79 us</code> (<code>311.6 GB/s</code>) · Leader: <code>anthropic/claude-sonnet-5-5:high</code> (<b>71.35</b>)</summary>

| Rank | Model | Attempts | Status | gmean (us) | Throughput (GB/s) | vs Naive | vs Ref | Anchor Score | SOTA Score |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| 1 | `anthropic/claude-sonnet-5-5:high` | 1/2 | PASS | 324.34 | 178.5 | 2.71x | 57.3% | 71.35 | **71.35** |
| 2 | `deepseek/deepseek-flash:high` | 2/2 | PASS | 336.28 | 172.2 | 2.62x | 55.2% | 69.49 | **69.49** |

</details>

<details>
<summary><strong><code>k07_w4a16_gemm</code></strong> (L2 — Tiled W4A16 Quantized GEMM (M=32..1024, xpu-serve Q4 Layout)) · 2 model(s) · Ceiling: <code>623.93 us</code> (<code>19.3 TFLOPS</code>) · Leader: <code>anthropic/claude-sonnet-5-5:high</code> (<b>78.54</b>)</summary>

| Rank | Model | Attempts | Status | gmean (us) | Throughput (TFLOPS) | vs Naive | vs Ref | Anchor Score | SOTA Score |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| 1 | `anthropic/claude-sonnet-5-5:high` | 1/2 | PASS | 1351.65 | 8.9 | 8.24x | 46.2% | 78.54 | **78.54** |
| 2 | `deepseek/deepseek-flash:high` | 1/2 | PASS | 4217.83 | 2.9 | 2.64x | 14.8% | 46.94 | **46.94** |

</details>

<details>
<summary><strong><code>k08_flash_attention_prefill</code></strong> (L2 — Causal GQA FlashAttention (Prefill, FP16 QKV -> FP32 Out)) · 2 model(s) · Ceiling: <code>2021.59 us</code> (<code>4.1 TFLOPS</code>) · Leader: <code>anthropic/claude-sonnet-5-5:high</code> (<b>81.07</b>)</summary>

| Rank | Model | Attempts | Status | gmean (us) | Throughput (TFLOPS) | vs Naive | vs Ref | Anchor Score | SOTA Score |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| 1 | `anthropic/claude-sonnet-5-5:high` | 1/2 | PASS | 4230.12 | 2.0 | 10.82x | 47.8% | 81.07 | **81.07** |
| 2 | `deepseek/deepseek-flash:high` | 1/2 | PASS | 16373.96 | 0.5 | 2.80x | 12.3% | 46.37 | **46.37** |

</details>

<details>
<summary><strong><code>k09_gqa_decode_attention</code></strong> (L2 — GQA Flash-Decoding Attention with Split-K (FP16 & INT8 KV Cache)) · 2 model(s) · Ceiling: <code>539.99 us</code> (<code>109.8 GB/s</code>) · Leader: <code>anthropic/claude-sonnet-5-5:high</code> (<b>90.62</b>)</summary>

| Rank | Model | Attempts | Status | gmean (us) | Throughput (GB/s) | vs Naive | vs Ref | Anchor Score | SOTA Score |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| 1 | `anthropic/claude-sonnet-5-5:high` | 1/2 | PASS | 855.19 | 69.3 | 31.81x | 63.1% | 90.62 | **90.62** |
| 2 | `deepseek/deepseek-flash:high` | 2/2 | WRONG | — | — | 0.00x | 0.0% | 0.00 | **0.00** |

</details>

<details>
<summary><strong><code>k10_causal_conv1d_silu</code></strong> (L2 — Stateful Depthwise Causal Conv1D + SiLU (FP32)) · 2 model(s) · Ceiling: <code>243.34 us</code> (<code>353.5 GB/s</code>) · Leader: <code>anthropic/claude-sonnet-5-5:high</code> (<b>100.00</b>)</summary>

| Rank | Model | Attempts | Status | gmean (us) | Throughput (GB/s) | vs Naive | vs Ref | Anchor Score | SOTA Score |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| 1 | `anthropic/claude-sonnet-5-5:high` | 1/2 | PASS | 243.34 | 353.5 | 2.68x | 135.8% | 135.93 | **100.00** |
| 2 | `deepseek/deepseek-flash:high` | 1/2 | PASS | 278.98 | 308.4 | 2.34x | 118.4% | 119.87 | **88.92** |

</details>

<details>
<summary><strong><code>k11_gated_delta_rule</code></strong> (L3 — Gated DeltaNet Recurrent Rule (FP32, Qwen3.5/4 Linear Attention)) · 2 model(s) · Ceiling: <code>230.22 us</code> (<code>92.3 GB/s</code>) · Leader: <code>anthropic/claude-sonnet-5-5:high</code> (<b>100.00</b>)</summary>

| Rank | Model | Attempts | Status | gmean (us) | Throughput (GB/s) | vs Naive | vs Ref | Anchor Score | SOTA Score |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| 1 | `anthropic/claude-sonnet-5-5:high` | 1/2 | PASS | 230.22 | 92.3 | 3.57x | 105.2% | 103.35 | **100.00** |
| 2 | `deepseek/deepseek-flash:high` | 2/2 | PASS | 693.89 | 30.6 | 1.18x | 34.9% | 31.07 | **30.63** |

</details>

<details>
<summary><strong><code>k12_moe_grouped_gemm</code></strong> (L3 — MoE Token-Expert Grouping + Grouped Q4 Expert GEMM (FP32 Out)) · 2 model(s) · Ceiling: <code>1002.22 us</code> (<code>10.7 TFLOPS</code>) · Leader: <code>anthropic/claude-sonnet-5-5:high</code> (<b>80.02</b>)</summary>

| Rank | Model | Attempts | Status | gmean (us) | Throughput (TFLOPS) | vs Naive | vs Ref | Anchor Score | SOTA Score |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| 1 | `anthropic/claude-sonnet-5-5:high` | 1/2 | PASS | 2775.52 | 3.9 | 21.34x | 36.1% | 80.02 | **80.02** |
| 2 | `deepseek/deepseek-flash:high` | 2/2 | COMP_FAIL | — | — | 0.00x | 0.0% | 0.00 | **0.00** |

</details>

<details>
<summary><strong><code>k13_w4a8_gemm</code></strong> (L3 — Dynamic Per-Group INT8 Activation Quant + W4A8 GEMM (FP32 Out)) · 2 model(s) · Ceiling: <code>1719.30 us</code> (<code>16.1 TOPS</code>) · Leader: <code>anthropic/claude-sonnet-5-5:high</code> (<b>81.75</b>)</summary>

| Rank | Model | Attempts | Status | gmean (us) | Throughput (TOPS) | vs Naive | vs Ref | Anchor Score | SOTA Score |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| 1 | `anthropic/claude-sonnet-5-5:high` | 1/2 | PASS | 4427.10 | 6.2 | 24.51x | 38.8% | 81.75 | **81.75** |
| 2 | `deepseek/deepseek-flash:high` | 2/2 | PASS | 6250.20 | 4.4 | 17.36x | 27.5% | 75.09 | **75.09** |

</details>

<details>
<summary><strong><code>k14_gated_residual_write_norm</code></strong> (L3 — 4-Stream Gated Residual Write + RMSNorm (Qwen4 Hyper-Connections)) · 2 model(s) · Ceiling: <code>338.67 us</code> (<code>393.1 GB/s</code>) · Leader: <code>anthropic/claude-sonnet-5-5:high</code> (<b>98.85</b>)</summary>

| Rank | Model | Attempts | Status | gmean (us) | Throughput (GB/s) | vs Naive | vs Ref | Anchor Score | SOTA Score |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| 1 | `anthropic/claude-sonnet-5-5:high` | 1/2 | PASS | 341.58 | 389.8 | 1.80x | 99.1% | 98.85 | **98.85** |
| 2 | `deepseek/deepseek-flash:high` | 1/2 | PASS | 401.69 | 331.4 | 1.53x | 84.3% | 77.08 | **77.08** |

</details>

<details>
<summary><strong><code>k15_mqa_attention_d256</code></strong> (L3 — Split-KV Multi-Query Attention (D=256, pi0.5 VLM & Action Expert)) · 1 model(s) · Ceiling: <code>703.82 us</code> (<code>1.9 TFLOPS</code>) · Leader: <code>anthropic/claude-sonnet-5-5:high</code> (<b>89.86</b>)</summary>

| Rank | Model | Attempts | Status | gmean (us) | Throughput (TFLOPS) | vs Naive | vs Ref | Anchor Score | SOTA Score |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| 1 | `anthropic/claude-sonnet-5-5:high` | 1/2 | PASS | 1184.96 | 1.2 | 36.16x | 59.4% | 89.86 | **89.86** |

</details>

<details>
<summary><strong><code>k16_fused_fp16_geglu_gemm</code></strong> (L2 — Fused FP16 Gate+Up GeGLU GEMM (pi0.5 VLM & Action Expert)) · 1 model(s) · Ceiling: <code>3588.17 us</code> (<code>3.5 TFLOPS</code>) · Leader: <code>anthropic/claude-sonnet-5-5:high</code> (<b>94.09</b>)</summary>

| Rank | Model | Attempts | Status | gmean (us) | Throughput (TFLOPS) | vs Naive | vs Ref | Anchor Score | SOTA Score |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| 1 | `anthropic/claude-sonnet-5-5:high` | 1/2 | PASS | 4749.94 | 2.6 | 33.73x | 75.5% | 94.09 | **94.09** |

</details>

<details>
<summary><strong><code>k17_block_attention_d72</code></strong> (L2 — SigLIP Multi-Camera Block Attention (block=256, H=16, D=72, pi0.5 Vision)) · 1 model(s) · Ceiling: <code>3037.73 us</code> (<code>0.4 TFLOPS</code>) · Leader: <code>anthropic/claude-sonnet-5-5:high</code> (<b>85.43</b>)</summary>

| Rank | Model | Attempts | Status | gmean (us) | Throughput (TFLOPS) | vs Naive | vs Ref | Anchor Score | SOTA Score |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| 1 | `anthropic/claude-sonnet-5-5:high` | 2/2 | PASS | 3713.86 | 0.3 | 2.47x | 81.8% | 85.43 | **85.43** |

</details>

<details>
<summary><strong><code>k18_adarmsnorm_gated_residual</code></strong> (L1 — Fused Gated Residual + AdaRMSNorm (pi0.5 Action Expert)) · 1 model(s) · Ceiling: <code>32.96 us</code> (<code>425.6 GB/s</code>) · Leader: <code>anthropic/claude-sonnet-5-5:high</code> (<b>98.79</b>)</summary>

| Rank | Model | Attempts | Status | gmean (us) | Throughput (GB/s) | vs Naive | vs Ref | Anchor Score | SOTA Score |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| 1 | `anthropic/claude-sonnet-5-5:high` | 2/2 | PASS | 34.81 | 403.1 | 35.11x | 94.7% | 98.79 | **98.79** |

</details>

<details>
<summary><strong><code>k19_flash256_attention</code></strong> (L3 — Causal GQA FlashAttention D=256 (Qwen3.5/Qwen4 Prefill, FP16 & INT8 KV)) · 0 model(s) · Ceiling: <code>21637.43 us</code> (<code>1.6 TFLOPS</code>) · No models tested yet</summary>

*No model runs recorded for this kernel yet.*

</details>

<details>
<summary><strong><code>k20_paged_attention_d256</code></strong> (L3 — GQA Decode/Verify Attention D=256 (Qwen3.5/Qwen4, FP16 & INT8 KV)) · 0 model(s) · Ceiling: <code>1910.69 us</code> (<code>30.8 GB/s</code>) · No models tested yet</summary>

*No model runs recorded for this kernel yet.*

</details>

<details>
<summary><strong><code>k21_gdn_scan</code></strong> (L3 — Chunked Gated DeltaNet Scan (64-Row Prefill, Dk=Dv=128, Qwen3.5/Qwen4)) · 0 model(s) · Ceiling: <code>11455.48 us</code> (<code>6.2 GB/s</code>) · No models tested yet</summary>

*No model runs recorded for this kernel yet.*

</details>

<details>
<summary><strong><code>k22_dflash_selector</code></strong> (L2 — Fused DFlash-2 Speculative Drafter Candidate Selector (FP16 Codebooks)) · 0 model(s) · Ceiling: <code>21.25 us</code> (<code>55.8 GB/s</code>) · No models tested yet</summary>

*No model runs recorded for this kernel yet.*

</details>

<details>
<summary><strong><code>k23_xmx_gemv_verify</code></strong> (L3 — Multi-Row Q4 XMX GEMV for MTP Speculative Verification (M=2..16)) · 0 model(s) · Ceiling: <code>520.10 us</code> (<code>26.5 GB/s</code>) · No models tested yet</summary>

*No model runs recorded for this kernel yet.*

</details>

<details>
<summary><strong><code>k24_two_stage_head</code></strong> (L3 — Two-Stage Certified Q8 Vocab LM-Head Argmax (Q4 Screen + Q8 Rescore)) · 0 model(s) · Ceiling: <code>1124.33 us</code> (<code>285.0 GB/s</code>) · No models tested yet</summary>

*No model runs recorded for this kernel yet.*

</details>

## Track B (`kernel-lab`) Optimization Campaigns (Round 1–N)

| Kernel | Slot | Model | Seed | Rounds | Round 1–N Progression | Best (us) | Throughput | Port? |
|---|:---:|---|:---:|:---:|---|---:|---:|:---:|
| `k10_causal_conv1d_silu` | — | `anthropic/claude-sonnet-5-5:low` | `champion` | 2 | best@R1 | **242.29** | 355.1 GB/s | **YES!** |
| `k08_flash_attention_prefill` | — | `anthropic/claude-sonnet-5-5:high` | `ref` | 3 | best@R3 | **467.40** | 17.9 TFLOPS | **YES!** |
| `k09_gqa_decode_attention` | — | `anthropic/claude-sonnet-5-5:high` | `ref` | 4 | best@R4 | **303.95** | 195.0 GB/s | **YES!** |
| `k16_fused_fp16_geglu_gemm` | — | `anthropic/claude-sonnet-5-5:high` | `champion` | 3 | best@R2 | **422.49** | 29.6 TFLOPS | no |
| `k15_mqa_attention_d256` | — | `anthropic/claude-sonnet-5-5:high` | `champion` | 3 | best@R2 | **178.64** | 7.7 TFLOPS | no |
| `k18_adarmsnorm_gated_residual` | — | `anthropic/claude-sonnet-5-5:high` | `champion` | 3 | best@R3 | **31.67** | 443.0 GB/s | **YES!** |
| `k17_block_attention_d72` | — | `anthropic/claude-sonnet-5-5:high` | `champion` | 3 | best@R3 | **112.10** | 11.0 TFLOPS | no |
| `k12_moe_grouped_gemm` | — | `anthropic/claude-sonnet-5-5:high` | `ref` | 3 | best@R3 | **539.37** | 19.8 TFLOPS | no |
| `k07_w4a16_gemm` | — | `anthropic/claude-sonnet-5-5:high` | `ref` | 3 | best@R3 | **513.20** | 23.4 TFLOPS | no |
| `k12_moe_grouped_gemm` | — | `anthropic/claude-opus-5-5:medium` | `champion` | 5 | best@R4 | **455.82** | 23.5 TFLOPS | **YES!** |
| `k15_mqa_attention_d256` | m1 | `anthropic/claude-sonnet-5-5:low` | `xpu-serve` | 3 | R1:891.6us → R2:433.5us → R3:688.6us | **433.46** | 3.2 TFLOPS | no |
| `k15_mqa_attention_d256` | m2 | `anthropic/claude-sonnet-5-5:high` | `xpu-serve` | 3 | R1:90.1us → R2:140.9us → R3:91.8us | **90.13** | 15.2 TFLOPS | no |
| `k15_mqa_attention_d256` | m3 | `github-copilot/gpt-6.2-astra:high` | `xpu-serve` | 3 | R1:307.8us → R2:93.0us → R3:94.9us | **92.97** | 14.8 TFLOPS | no |
| `k15_mqa_attention_d256` | m4 | `github-copilot/gemini-4-neon:high` | `xpu-serve` | 3 | R1:349.2us → R2:71.9us → R3:231.8us | **71.86** | 19.1 TFLOPS | **YES!** |
| `k15_mqa_attention_d256` | m5 | `github-copilot/gemini-4-neon:high` | `xpu-serve` | 3 | R1:112.5us → R2:141.5us → R3:FAIL | **112.52** | 12.2 TFLOPS | no |
| `k15_mqa_attention_d256` | — | `deepseek/deepseek-flash:low` | `champion` | 5 | R1:110.9us → R2:FAIL → R3:85.4us → R4:83.0us → R5:136.4us | **82.97** | 16.5 TFLOPS | no |
| `k19_flash256_attention` | — | `openai/gpt-6.3-astra:high` | `xpu-serve` | 3 | R1:FAIL → R2:1014.7us → R3:904.8us | **904.84** | 39.1 TFLOPS | **YES!** |
| `k19_flash256_attention` | — | `anthropic/claude-opus-5-5:low` | `xpu-serve` | 5 | R1:1138.5us → R2:1104.1us → R3:1069.7us → R4:1303.3us → R5:1385.0us | **1069.68** | 33.0 TFLOPS | **YES!** |
| `k19_flash256_attention` | — | `deepseek/deepseek-flash:low` | `xpu-serve` | 10 | R1:FAIL → R2:79420.7us → R3:FAIL → R4:21293.8us → R5:FAIL → R6:FAIL → R7:42241.0us → R8:105100.8us → R9:68187.5us → R10:31989.8us | **21293.77** | 1.7 TFLOPS | no |
| `k19_flash256_attention` | — | `anthropic/claude-sonnet-5-5:low` | `xpu-serve` | 10 | R1:41618.0us → R2:86330.6us → R3:34425.6us → R4:32645.1us → R5:139271.0us → R6:FAIL → R7:32642.6us → R8:139587.8us → R9:175054.3us → R10:244113.1us | **32642.62** | 1.1 TFLOPS | no |
| `k19_flash256_attention` | — | `openai/gpt-6.3-astra:high` | `champion` | 5 | R1:FAIL → R2:922.1us → R3:955.7us → R4:962.1us → R5:924.7us | **922.14** | 38.3 TFLOPS | no |
| `k24_two_stage_head` | — | `anthropic/claude-sonnet-5-5:low` | `ref` | 5 | R1:1004.1us → R2:1004.5us → R3:1083.5us → R4:877.3us → R5:845.8us | **845.83** | 378.8 GB/s | **YES!** |
| `k24_two_stage_head` | — | `openai/gpt-6.3-astra:high` | `ref` | 5 | R1:853.8us → R2:850.6us → R3:790.5us → R4:747.8us → R5:471.3us | **471.30** | 679.9 GB/s | **YES!** |
| `k24_two_stage_head` | — | `github-copilot/gemini-4-neon:low` | `ref` | 8 | R1:7575.0us → R2:7521.3us → R3:1203.1us → R4:3037.1us → R5:1046.9us → R6:1164.8us → R7:1167.9us → R8:1156.7us | **1046.94** | 306.0 GB/s | **YES!** |
| `k19_flash256_attention` | — | `deepseek/deepseek-flash:max` | `xpu-serve` | 20 | R1:FAIL → R2:FAIL → R3:9730.2us → R4:FAIL → R5:FAIL → R6:FAIL → R7:3916.5us → R8:2850.2us → R9:FAIL → R10:FAIL → R11:FAIL → R12:2057.5us → R13:23141.9us → R14:FAIL → R15:1669.9us → R16:FAIL → R17:1361.4us → R18:FAIL → R19:1200.6us → R20:FAIL | **1200.61** | 29.4 TFLOPS | no |
| `k22_dflash_selector` | — | `opencode-go/qwen4-max:max` | `ref` | 3 | R1:FAIL → R2:FAIL → R3:34.3us | **34.29** | 34.6 GB/s | no |
| `k22_dflash_selector` | — | `github-copilot/gemini-4-neon:high` | `ref` | 5 | R1:11.3us → R2:14.4us → R3:6.7us → R4:FAIL → R5:FAIL | **6.68** | 177.6 GB/s | **YES!** |
| `k22_dflash_selector` | — | `openai/gpt-6.3-astra:high` | `ref` | 3 | R1:7.2us → R2:8.2us → R3:8.5us | **7.16** | 165.6 GB/s | **YES!** |
| `k22_dflash_selector` | — | `github-copilot/gemini-4-neon:high` | `champion` | 5 | R1:12.0us → R2:5.8us → R3:FAIL → R4:FAIL → R5:6.3us | **5.80** | 204.4 GB/s | **YES!** |

