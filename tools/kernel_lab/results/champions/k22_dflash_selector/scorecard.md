# Track B (Kernel Lab) Optimization Report: `k22_dflash_selector`

![Optimization Progress](progress.png)


- **Model**: `github-copilot/gemini-4-neon:high` | **Campaign ID**: `tb_k22_dflash_selector_github-copilot-gemini-4-neon-high_20261212-200434` | **Date**: 2026-12-12T20:41:49
- **Seed**: `champion` | **XMX Header**: `True` | **Rounds**: 5/5
- **Target `xpu-serve` Counterpart**: `src/backend/sycl/head/sycl_selector.cpp (dflash_selector)`
- **Port Candidate**: YES — **PORT CANDIDATE FOR `xpu-serve`**
- **Promoted to `results/champions/k22_dflash_selector/`**: `True`
- **Total LLM Time**: 2076.2s | **Cost**: $4.6720

## Best Valid Result (Round 2)

- **Latency**: **`5.80 us`** | **Throughput**: **`204.4 GB/s`** (44.8% HW peak)
- **vs `ref_tuned`** (`21.25 us`, `55.8 GB/s`): **`366.4%`** (Anchor Score `172.30`)
- **vs Live `xpu-serve`** (`29.28 us`, `40.5 GB/s`): **`504.7%`**

## Optimization Trajectory

| Round | Compile | Correct | gmean (us) | Throughput (GB/s) | % of Ref | Anchor Score | LLM (s) | Tokens (in/out/total) | Notes |
|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---|
| 1 | PASS | PASS | 12.00 | 98.9 | 177.2% | 131.84 | 438.1 | 9196/60202/69398 | NEW BEST |
| 2 | PASS | PASS | 5.80 | 204.4 | 366.4% | 172.30 | 341.9 | 12663/51504/64167 | NEW BEST |
| 3 | FAIL | FAIL | — | — | — | 0.00 | 407.1 | 10399/65536/75935 | No <code>...</code> block found in model response. |
| 4 | FAIL | FAIL | — | — | — | 0.00 | 472.7 | 9899/65536/75435 | No <code>...</code> block found in model response. |
| 5 | PASS | PASS | 6.30 | 188.2 | 337.4% | 167.70 | 416.4 | 9927/58271/68198 |  |

## Best Candidate Per-Shape Breakdown

| Shape Tag | Dimensions | Best (us) | Jitter | Best (GB/s) | % Peak | Ref (us) | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|
| `dflash_n16_k16_r256` | n=16,k=16,r=256,V=16384 | **4.30** | 2.15% | **69.1** | 15.2% | 9.41 | 218.9% |
| `dflash_n32_k16_r512` | n=32,k=16,r=512,V=32768 | **6.55** | 0.84% | **175.7** | 38.5% | 20.05 | 306.0% |
| `dflash_n32_k32_r256` | n=32,k=32,r=256,V=32768 | **5.31** | 2.13% | **230.0** | 50.4% | 21.31 | 401.6% |
| `dflash_n64_k16_r512` | n=64,k=16,r=512,V=65536 | **4.54** | 2.96% | **507.3** | 111.3% | 27.39 | 603.7% |
| `dflash_n64_k32_r256` | n=64,k=32,r=256,V=65536 | **9.69** | 10.34% | **252.1** | 55.3% | 39.38 | 406.5% |
