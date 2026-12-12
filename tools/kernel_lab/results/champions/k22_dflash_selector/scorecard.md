# Track B (Kernel Lab) Optimization Report: `k22_dflash_selector`

![Optimization Progress](progress.png)


- **Model**: `github-copilot/gemini-4-neon:high` | **Campaign ID**: `tb_k22_dflash_selector_github-copilot-gemini-4-neon-high_20261212-190314` | **Date**: 2026-12-12T19:44:15
- **Seed**: `ref` | **XMX Header**: `True` | **Rounds**: 5/5
- **Target `xpu-serve` Counterpart**: `src/backend/sycl/head/sycl_selector.cpp (dflash_selector)`
- **Port Candidate**: YES — **PORT CANDIDATE FOR `xpu-serve`**
- **Promoted to `results/champions/k22_dflash_selector/`**: `True`
- **Total LLM Time**: 2302.5s | **Cost**: $4.6665

## Best Valid Result (Round 3)

- **Latency**: **`6.68 us`** | **Throughput**: **`177.6 GB/s`** (38.9% HW peak)
- **vs `ref_tuned`** (`21.25 us`, `55.8 GB/s`): **`318.2%`** (Anchor Score `164.45`)
- **vs Live `xpu-serve`** (`29.28 us`, `40.5 GB/s`): **`438.3%`**

## Optimization Trajectory

| Round | Compile | Correct | gmean (us) | Throughput (GB/s) | % of Ref | Anchor Score | LLM (s) | Tokens (in/out/total) | Notes |
|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---|
| 1 | PASS | PASS | 11.28 | 105.2 | 188.5% | 135.30 | 397.9 | 4146/51273/55419 | NEW BEST |
| 2 | PASS | PASS | 14.41 | 82.3 | 147.5% | 121.62 | 504.8 | 9947/60931/70878 |  |
| 3 | PASS | PASS | 6.68 | 177.6 | 318.2% | 164.45 | 465.6 | 9977/59157/69134 | NEW BEST |
| 4 | FAIL | FAIL | — | — | — | 0.00 | 468.3 | 9877/65536/75413 | No <code>...</code> block found in model response. |
| 5 | FAIL | FAIL | — | — | — | 0.00 | 465.9 | 9377/65536/74913 | No <code>...</code> block found in model response. |

## Best Candidate Per-Shape Breakdown

| Shape Tag | Dimensions | Best (us) | Jitter | Best (GB/s) | % Peak | Ref (us) | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|
| `dflash_n16_k16_r256` | n=16,k=16,r=256,V=16384 | **4.50** | 0.86% | **65.9** | 14.5% | 9.41 | 208.9% |
| `dflash_n32_k16_r512` | n=32,k=16,r=512,V=32768 | **5.51** | 3.23% | **208.8** | 45.8% | 20.05 | 363.7% |
| `dflash_n32_k32_r256` | n=32,k=32,r=256,V=32768 | **8.20** | 1.25% | **148.9** | 32.7% | 21.31 | 260.0% |
| `dflash_n64_k16_r512` | n=64,k=16,r=512,V=65536 | **6.41** | 0.81% | **359.1** | 78.7% | 27.39 | 427.2% |
| `dflash_n64_k32_r256` | n=64,k=32,r=256,V=65536 | **10.18** | 1.31% | **239.7** | 52.6% | 39.38 | 386.7% |
