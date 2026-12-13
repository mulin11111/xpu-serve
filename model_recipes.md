# Model recipes

For every model xpu-serve runs: where it comes from, the command that runs it as the reference (the original
checkpoint, f16 weights, f16 KV cache: what you would measure accuracy against), the command that runs it fast and
small, and what was measured. Start from the reference command. When it does not fit the device or is too slow, step
down: a pack, the model's drafter, a smaller KV cache. The [README](README.md) says what is supported and how the
APIs look; the numbers live here.

## Contents

- [How to read a recipe](#how-to-read-a-recipe)
- [Quantized packs](#quantized-packs)
- [KV cache formats](#kv-cache-formats)
- [Several requests at once](#several-requests-at-once)
- [Language models](#language-models)
  - [Gemma 4 E2B](#gemma-4-e2b)
  - [Gemma 4 E4B](#gemma-4-e4b)
  - [Gemma 4 26B-A4B](#gemma-4-26b-a4b)
  - [Gemma 4 31B](#gemma-4-31b)
  - [Gemma 4 12B](#gemma-4-12b)
  - [MedGemma 2 E4B](#medgemma-2-e4b)
  - [MedGemma 2 26B-A4B](#medgemma-2-26b-a4b)
  - [Qwen3.5-4B](#qwen35-4b)
  - [Qwen3.5-9B](#qwen35-9b)
  - [SenseNova-Loop-9B](#sensenova-loop-9b)
  - [Qwen3.6-35B-A3B](#qwen36-35b-a3b)
  - [Ornith-1.5-35B-A3B](#ornith-15-35b-a3b)
  - [Qwen3.8-27B](#qwen38-27b)
  - [Qwen4-35B-A3B](#qwen4-35b-a3b)
  - [LFM3-1.7B](#lfm3-17b)
  - [Qwen3 (0.6B to 32B, 30B-A3B)](#qwen3-06b-to-32b-30b-a3b)
  - [Llama 3 (3.1, 3.2, 3.3)](#llama-3-31-32-33)
  - [Inkling-2-Mini](#inkling-2-mini)
  - [ZAYA1.5-8B-Diffusion](#zaya15-8b-diffusion)
  - [Nanbeige4.3-3B](#nanbeige43-3b)
- [GGUF imports](#gguf-imports)
  - [Importing a GGUF file](#importing-a-gguf-file)
  - [Qwen3.5-4B GGUF](#qwen35-4b-gguf)
  - [Gemma 4 E2B GGUF](#gemma-4-e2b-gguf)
  - [Gemma 4 26B-A4B GGUF](#gemma-4-26b-a4b-gguf)
  - [Gemma 4 31B GGUF](#gemma-4-31b-gguf)
  - [Gemma 4 12B GGUF](#gemma-4-12b-gguf)
  - [Qwen3.8-27B GGUF](#qwen38-27b-gguf)
  - [Ornith-1.5-35B-A3B GGUF](#ornith-15-35b-a3b-gguf)
  - [Inkling-2-Mini GGUF](#inkling-2-mini-gguf)
  - [Inkling-2-Mini Uncensored GGUF](#inkling-2-mini-uncensored-gguf)
  - [Qwen4-35B-A3B GGUF](#qwen4-35b-a3b-gguf)
- [Drafters](#drafters)
  - [Speculative decoding](#speculative-decoding)
  - [Prompt lookup (any model)](#prompt-lookup-any-model)
  - [Adaptive draft counts](#adaptive-draft-counts)
  - [Gemma 4 assistants](#gemma-4-assistants)
  - [DFlash 2 and DSpine drafters for Qwen3.8-27B](#dflash-2-and-dspine-drafters-for-qwen38-27b)
  - [The DFlash drafter for Ornith-1.5-35B-A3B](#the-dflash-drafter-for-ornith-15-35b-a3b)
  - [DSpark, Inkling 2's drafter](#dspark-inkling-2s-drafter)
- [Decision models](#decision-models)
  - [The System One request](#the-system-one-request)
  - [Clef-Flash](#clef-flash)
  - [Clef](#clef)
  - [pplx-decider-flash-v1.2](#pplx-decider-flash-v12)
  - [OpenJev](#openjev)
  - [d1-2B](#d1-2b)
  - [Laya](#laya)
  - [Julia-1](#julia-1)
  - [Decision models: latency by prompt length, and what a pack changes](#decision-models-latency-by-prompt-length-and-what-a-pack-changes)
- [Speech recognition](#speech-recognition)
  - [Cohere Transcribe 2.0](#cohere-transcribe-20)
  - [Cohere Transcribe 2.0 Nano](#cohere-transcribe-20-nano)
  - [Qwen3-ASR-1.7B](#qwen3-asr-17b)
  - [Qwen3-ASR-0.6B](#qwen3-asr-06b)
- [Omni models](#omni-models)
  - [Qwen3-Omni-30B-A3B-Instruct](#qwen3-omni-30b-a3b-instruct)
- [Document OCR](#document-ocr)
  - [Granite Docling V2 2B](#granite-docling-v2-2b)
- [Embedding models](#embedding-models)
  - [all-MiniLM-L6-v2](#all-minilm-l6-v2)
  - [bge-small-en-v1.5](#bge-small-en-v15)
  - [nomic-embed-text-v1.5](#nomic-embed-text-v15)
- [Text to speech](#text-to-speech)
  - [Fish Audio S2 Pro](#fish-audio-s2-pro)
  - [Kokoro-82M](#kokoro-82m)
- [Robot policy](#robot-policy)
  - [π0.5](#π05)
  - [SmolVLA](#smolvla)

## How to read a recipe

- The commands download what they need with `-hf <org/name>`: the checkpoint goes into the Hugging Face cache, where
  a model huggingface_hub or `hf download` fetched before is found and not downloaded again; `-hf <org/name:QUANT>`
  names one GGUF file of a repository ([README, Downloading models](README.md#downloading-models--hf)). A local
  directory or GGUF file works wherever `-hf` is shown (`xpu-serve serve <dir>`, `xpu-serve serve <file.gguf>`), and
  `~/models/<name>` below is a pack `convert` writes. `xpu-serve` is the installed binary
  ([README, Build](README.md#build)).
- **Reference** is the original checkpoint with nothing lossy: weights and KV cache in f16, no drafter. It needs
  about two bytes of GPU memory per weight; where a model is larger than a 24 GB card, the recipe says so, and
  `serve -hf` (and `run`, `bench`) converts it once to a q4 pack in xpu-serve's cache and serves that
  ([README, Downloading models](README.md#downloading-models--hf)).
- **Optimized** is the setting the measurements below recommend, in this order of steps:
  1. **A pack.** `xpu-serve convert` writes the checkpoint with its matmul weights quantized. On the Arc Pro B60, q8
     decodes 1.5 to 1.7 times faster than f16 with no measurable quality loss; q4 decodes about twice as fast, its
     weights rounded by GPTQ on the model's own activations ([Quantized packs](#quantized-packs)). Some q4 numbers
     below were measured on round-to-nearest packs, `convert`'s q4 before 2026-11-29 (`--method rtn` writes one);
     the recipe says so where it matters. An FP8 release converts like the original and gives the same pack
     ([docs/decisions/0014](docs/decisions/0014-fp8-checkpoints.md)).
  2. **The model's drafter** (`--spec`): the output stays the model's own, at a higher speed
     ([Speculative decoding](#speculative-decoding)).
  3. **A smaller KV cache** (`--kv-dtype`): longer contexts in the same memory
     ([KV cache formats](#kv-cache-formats)).
- A [GGUF file](#importing-a-gguf-file) of the model is another way down: the file's own quantization, at the file's
  size.
- `--ctx N` sets the context length (prompt and output, 8192 by default); the KV cache grows with what a request
  uses, up to it.
- Numbers are from an Intel Arc Pro B60 (a 24 GB discrete GPU) unless a line names the Arc B390 (an integrated GPU),
  at f16 compute. "MMLU-Pro (25 questions)" is a small sample (one answer is 4 points); "of 300" counts are the
  sharper measure.

## Quantized packs

`xpu-serve convert <checkpoint> --out <dir>` writes a q4 pack whose weights GPTQ rounds: each column's error spread
over the columns after it under the statistics of the matmul's inputs, measured a layer at a time on the model itself
(on the GPU, with the layers before already quantized) over built-in conversations rendered through the model's chat
template and some prose ([docs/decisions/0040](docs/decisions/0040-gptq-q4.md)). The pack is plain q4: the kernels and
the speed are round to nearest's.

| Method (`--method`) | Qwen3-8B: KL from f16, wiki / chat | MMLU answers kept (1,000) | Decode | Convert |
|---|---|---|---|---|
| `rtn` (round to nearest) | 0.085 / 0.065 | 853 | 50.5 tok/s | seconds |
| `awq` | 0.032 / 0.024 | 918 | 45.3 tok/s | 2 min |
| `gptq` (the default for q4) | 0.032 / 0.021 | 890 | 50.7 tok/s | 7 min |
| `awq-gptq` | 0.029 / 0.018 | 919 | 45.0 tok/s | 9 min |

Groups of 32 columns, all on an Arc Pro B60. GPTQ halves the distance on Qwen3-30B-A3B too (KL 0.054 / 0.045 to 0.029
/ 0.022, MMLU 74.9 to 75.5 % right, the same speed) and on Qwen3.5-4B (0.053 / 0.046 to 0.033 / 0.021).

- `awq-gptq` is the closest pack, for 11 % less decode speed (AWQ's column scales are applied as the weights are
  read). q8 (KL 0.0006) needs no calibration and rounds to nearest.
- Groups of 128 read fewer bytes (7 % faster decode) at 65 % more KL with GPTQ; 32 stays the default.
- `--calib <file>` calibrates on your own text (the model's special tokens written in it count as those tokens);
  `--calib-tokens` (65,536 by default) trades time for closeness, about 10 % lower KL a doubling.
- Calibration runs on a backend: without a GPU build it is cpu-ref's, hours for a model of billions of weights.
  `--method rtn` writes the pack at once.
- Measuring a pack: `xpu-serve perplexity <checkpoint> --text <file> --save-base base.lp`, then
  `xpu-serve perplexity <pack> --kl-base base.lp` (KL divergence from the checkpoint over the same chunks, how often
  both put the same token first, both perplexities).

## KV cache formats

`--kv-dtype` (on `serve`, `run` and `bench`) chooses how the KV cache is stored. Every format but `auto` is lossy and
opt-in.

| `--kv-dtype` | What is stored | Bits a value |
|---|---|---|
| `auto` (default) | f16 | 16 |
| `i8` | int8 codes and one scale per token and KV head | 8 |
| `turbo4` | TurboQuant: rows rotated, a 4-bit code a value, an f16 norm per 128 values | 4.125 |
| `turbo3` | TurboQuant with 3-bit codes | 3.125 |
| `turbo2` | TurboQuant with 2-bit codes | 2.125 |
| `<keys>:<values>` | keys and values apart; supported with `i8` keys, e.g. `i8:turbo4` | between the two |

- The TurboQuant formats need a head_dim that is a multiple of 128 (Qwen3.5-4B's 256, Gemma 4 E2B's 256 and 512); a
  model with another is refused by name.
- The order from the reference down: `auto`, `i8`, `i8:turbo4`, `turbo4`, `turbo3`, `turbo2`. Each step is smaller
  and further from the f16 answers. **Start with `i8`**: it halves the cache and changes next to nothing. Go further
  down only when the cache still does not fit, and check the answers you care about.
- The formats work the same over an original checkpoint, a pack and a GGUF import: the cache is the same whatever
  the weights are stored as.
- Designs and details: [docs/decisions/0010](docs/decisions/0010-int8-kv-cache.md) (int8) and
  [0020](docs/decisions/0020-turboquant-kv-cache.md) (TurboQuant).

### Measured on Qwen3.5-4B

The original checkpoint at f16 on an Arc Pro B60. Its cache is 32 KiB a token at f16 (8 attention layers of 4 KV
heads; the other 24 layers keep a fixed-size state).

<!-- KV-Q35-TABLES -->
Memory. The cache takes exactly the formats' bytes. Peak GPU memory is the whole process as the driver reports it
during `xpu-serve bench`: the model, the cache, and a prefill's scratch (for a quantized cache, one layer's keys and
values decoded to f16).

| `--kv-dtype` | Cache bytes a token | Against f16 | Cache at 32k tokens | Cache at 128k tokens | Peak GPU memory at 4k | Peak GPU memory at 32k | Peak GPU memory at 128k |
|---|---|---|---|---|---|---|---|
| `auto` (f16) | 32,768 | 1.00x | 1.00 GiB | 4.00 GiB | 8.84 GiB | 9.99 GiB | 12.99 GiB |
| `i8` | 16,640 | 1.97x | 0.51 GiB | 2.03 GiB | 8.79 GiB | 9.64 GiB | 11.57 GiB |
| `i8:turbo4` | 12,544 | 2.61x | 0.38 GiB | 1.53 GiB | 8.77 GiB | 9.52 GiB | 11.07 GiB |
| `turbo4` | 8,448 | 3.88x | 0.26 GiB | 1.03 GiB | 8.77 GiB | 9.42 GiB | 10.55 GiB |
| `turbo3` | 6,400 | 5.12x | 0.20 GiB | 0.78 GiB | 8.76 GiB | 9.35 GiB | 10.31 GiB |
| `turbo2` | 4,352 | 7.53x | 0.13 GiB | 0.53 GiB | 8.75 GiB | 9.29 GiB | 10.05 GiB |

Speed (`xpu-serve bench`: a prompt that fills the context but 80 tokens, then 64 tokens generated):

| `--kv-dtype` | Decode at 4k tokens | Decode at 32k tokens | Decode at 128k tokens | Prefill at 4k | Prefill at 32k | Prefill at 128k |
|---|---|---|---|---|---|---|
| `auto` (f16) | 42.1 tok/s | 36.3 tok/s | 25.7 tok/s | 4,764 tok/s | 2,826 tok/s | 962 tok/s |
| `i8` | 42.2 tok/s | 36.8 tok/s | 26.5 tok/s | 4,742 tok/s | 2,719 tok/s | 940 tok/s |
| `i8:turbo4` | 42.0 tok/s | 36.8 tok/s | 26.3 tok/s | 4,753 tok/s | 2,766 tok/s | 942 tok/s |
| `turbo4` | 42.0 tok/s | 36.6 tok/s | 24.8 tok/s | 4,738 tok/s | 2,805 tok/s | 944 tok/s |
| `turbo3` | 42.1 tok/s | 35.6 tok/s | 24.2 tok/s | 4,749 tok/s | 2,784 tok/s | 946 tok/s |
| `turbo2` | 42.2 tok/s | 36.5 tok/s | 25.2 tok/s | 4,739 tok/s | 2,774 tok/s | 947 tok/s |

Accuracy, in the next-token distribution. Against the f16 cache on wikitext-2's test split
(`tests/unit/model/kv_format_quality.cpp`): the distribution at the last half of 16 windows of 512 tokens (4,096
positions) and at the last 256 positions of 4 windows of 8,192 tokens (1,024 positions, where a perplexity moves by a
percent from the choice of positions alone), every position attending to keys and values the format rounded:

| `--kv-dtype` | 512-token windows: perplexity (change) | mean KL from f16 | same top token | 8,192-token windows: perplexity (change) | mean KL from f16 | same top token |
|---|---|---|---|---|---|---|
| `auto` (f16) | 10.747 | 0 | 100 % | 9.655 | 0 | 100 % |
| `i8` | 10.746 (-0.01 %) | 0.00015 | 99.4 % | 9.657 (+0.02 %) | 0.00008 | 99.6 % |
| `i8:turbo4` | 10.797 (+0.46 %) | 0.0025 | 97.7 % | 9.638 (-0.18 %) | 0.0020 | 98.0 % |
| `turbo4` | 10.829 (+0.76 %) | 0.0044 | 97.0 % | 9.683 (+0.29 %) | 0.0037 | 97.4 % |
| `i8:turbo3` | 10.850 (+0.96 %) | 0.0090 | 95.5 % | 9.528 (-1.32 %) | 0.0095 | 95.5 % |
| `turbo3` | 10.944 (+1.84 %) | 0.015 | 94.2 % | 9.595 (-0.63 %) | 0.030 | 93.6 % |
| `i8:turbo2` | 11.313 (+5.27 %) | 0.037 | 90.6 % | 9.890 (+2.43 %) | 0.044 | 91.4 % |
| `turbo2` | 11.614 (+8.07 %) | 0.063 | 87.5 % | 10.279 (+6.46 %) | 0.092 | 89.4 % |

Accuracy, in answers. Against Hugging Face fp32 on six prompts of 5 to 1,691 tokens (the logits after the prompt, and
32 greedy tokens); 300 MMLU-Pro questions read at the option letters (`serve --readout letters`); and
`tests/e2e/needle.py`, a fact planted at a quarter and at three quarters of texts of 8k, 33k and 101k tokens, then
asked for:

| `--kv-dtype` | Logits cosine against Hugging Face fp32, worst of 6 prompts | Greedy text equal, of 6 | MMLU-Pro right, of 300 | Same answer as f16, of 300 | Planted facts found |
|---|---|---|---|---|---|
| `auto` (f16) | 1.00000 | 6 | 144 |  | 6 of 6 |
| `i8` | 0.99949 | 6 | 143 | 295 | 6 of 6 |
| `i8:turbo4` | 0.99347 | 5 | 144 | 276 | 6 of 6 |
| `turbo4` | 0.99158 | 5 | 140 | 266 | 6 of 6 |
| `i8:turbo3` | 0.97940 | 3 |  |  |  |
| `turbo3` | 0.96621 | 3 | 133 | 233 | 6 of 6 |
| `i8:turbo2` | 0.89668 | 2 |  |  |  |
| `turbo2` | 0.87628 | 2 | 115 | 162 | 6 of 6 |
<!-- /KV-Q35-TABLES -->

What the numbers say:

- **Memory.** The cache shrinks by exactly the format's factor: 3.88, 5.12 and 7.53 times against f16 for `turbo4`,
  `turbo3` and `turbo2`, twice to nearly four times against `i8`. At 128k tokens the whole process peaks at 13.0 GiB
  with f16, 11.6 with `i8`, 10.6 with `turbo4` and 10.1 with `turbo2` (about 8.7 GiB of each is the model and its
  working buffers).
- **Speed.** Prefill stays within 4 % of f16's and decode within 6 %, at every length and for every format.
- **`i8` is next to lossless**: 295 of 300 MMLU-Pro answers stay, and the next-token distribution hardly moves.
- **The TurboQuant formats cost accuracy by their bits.** `turbo4` raises perplexity by 0.3 to 0.8 %, changes the
  most likely token at 3 % of positions and keeps 266 of 300 MMLU-Pro answers: about what a Q5_K_M file of the
  weights costs this model (271 of 300, [Qwen3.5-4B GGUF](#qwen35-4b-gguf)). `turbo3` (+1.8 % at 512 tokens, 233 of
  300) is near a Q4_0 file's 227. `turbo2` (+6.5 to 8 %, 162 of 300, 29 fewer right answers) is between a Q3 file and
  a 2-bit one. Greedy text diverges early with any of the three. The perplexity costs are the ones TurboQuant+
  reports for its formats on other models (+0.23 %, +1.06 % and +6.48 %), a little higher on this small Qwen.
- **Long-context retrieval survives all of them**: every format finds the planted fact in all six texts, up to 101k
  tokens. What the low-bit formats lose is close calls, not the ability to find what is in the context.
- **int8 keys buy accuracy back**: with the keys at `i8`, `i8:turbo4` keeps 276 answers against `turbo4`'s 266, and
  the divergence from f16 falls by 40 to 70 % at every width, for 1.5 to 2.4 times the cache.
- **So**: `i8` first. `i8:turbo4` or `turbo4` when the cache must shrink further and a small loss is acceptable;
  `turbo3` and `turbo2` when memory decides, with the answers checked on the task.

<!-- KV-Q38-TABLES -->
### Measured on Qwen3.8-27B (a GGUF pack)

The formats over a GGUF import: the Q4_0 file of [Qwen3.8-27B GGUF](#qwen38-27b-gguf) with its MTP head at 4 drafts
a round (`--spec mtp --spec-k 4`), on an Arc Pro B60. The weights take 16.3 GiB of the card's 24. The cache is 64 KiB
a token at f16 (16 attention layers of 4 KV heads of 256 values), and the MTP head keeps one more layer's worth.

Memory (peak GPU memory of the whole process during `xpu-serve bench`):

| `--kv-dtype` | Cache bytes a token | Against f16 | Cache at 64k tokens | Peak GPU memory at 8k | Peak GPU memory at 64k |
|---|---|---|---|---|---|
| `auto` (f16) | 65,536 | 1.00x | 4.00 GiB | 18.62 GiB | 22.28 GiB |
| `i8` | 33,280 | 1.97x | 2.03 GiB | 18.35 GiB | 20.48 GiB |
| `i8:turbo4` | 25,088 | 2.61x | 1.53 GiB | 18.27 GiB | 19.96 GiB |
| `turbo4` | 16,896 | 3.88x | 1.03 GiB | 18.22 GiB | 19.46 GiB |
| `turbo3` | 12,800 | 5.12x | 0.78 GiB | 18.19 GiB | 19.19 GiB |
| `turbo2` | 8,704 | 7.53x | 0.53 GiB | 18.15 GiB | 18.93 GiB |

Speed (a prompt that fills the context but 80 tokens, then 64 tokens generated with MTP; the bench's prompt is easy to
draft for, 4.85 tokens a verify, so these decode speeds are above a chat's):

| `--kv-dtype` | Decode at 8k tokens | Decode at 64k tokens | Prefill at 8k | Prefill at 64k |
|---|---|---|---|---|
| `auto` (f16) | 57.8 tok/s | 23.5 tok/s | 816 tok/s | 440 tok/s |
| `i8` | 59.5 tok/s | 22.4 tok/s | 807 tok/s | 435 tok/s |
| `i8:turbo4` | 59.0 tok/s | 22.9 tok/s | 811 tok/s | 435 tok/s |
| `turbo4` | 56.2 tok/s | 19.7 tok/s | 810 tok/s | 434 tok/s |
| `turbo3` | 53.9 tok/s | 17.9 tok/s | 815 tok/s | 433 tok/s |
| `turbo2` | 56.3 tok/s | 19.7 tok/s | 818 tok/s | 436 tok/s |

The longest contexts that ran on the one 24 GB card:

| `--kv-dtype` | Context | Peak GPU memory | Prefill | Decode with MTP |
|---|---|---|---|---|
| `auto` (f16) | 64k tokens (out of memory at 96k) | 22.28 GiB | 440 tok/s | 23.5 tok/s |
| `i8` | 128k tokens (out of memory at 192k) | 22.90 GiB | 255 tok/s | 13.0 tok/s |
| `turbo3` | 128k tokens | 20.22 GiB | 257 tok/s | 10.4 tok/s |
| `turbo4` | 128k tokens | 20.76 GiB | 256 tok/s | 11.5 tok/s |
| `turbo4` | 256k tokens, all the model reads | 23.47 GiB | 141 tok/s | 6.3 tok/s |

Accuracy against the f16 cache, the next-token distribution at the last half of 8 windows of 512 tokens of
wikitext-2 (2,048 positions):

| `--kv-dtype` | 512-token windows: perplexity (change) | mean KL from f16 | same top token |
|---|---|---|---|
| `auto` (f16) | 6.394 | 0 | 100 % |
| `i8` | 6.393 (-0.01 %) | 0.00005 | 99.7 % |
| `i8:turbo4` | 6.384 (-0.17 %) | 0.0015 | 97.8 % |
| `turbo4` | 6.378 (-0.26 %) | 0.0026 | 97.0 % |
| `turbo3` | 6.439 (+0.70 %) | 0.0091 | 95.6 % |
| `turbo2` | 6.636 (+3.78 %) | 0.037 | 90.2 % |
<!-- /KV-Q38-TABLES -->

What the numbers say:

- **The formats work over a GGUF import as over any model**: the cache does not depend on how the weights are
  stored.
- **Context is what they buy here.** With an f16 cache this pack stops at 64k tokens (22.3 GiB; 96k runs out of
  memory) and with `i8` at 128k. With `turbo4` it reads **all 262,144 tokens the model takes, on one 24 GB card**
  (23.5 GiB at the peak, the card's limit; a `turbo3` cache is a gigabyte smaller at that length).
- **Speed.** At 8k tokens every format decodes within 7 % of f16. At 64k `i8` and `i8:turbo4` stay within 5 %, and
  `turbo4`, `turbo3` and `turbo2` decode at 0.84, 0.76 and 0.84 of f16's speed: a verify step of five tokens
  decodes every key for five queries. Prefill is the same for every format.
- **Accuracy.** The 27B tolerates the formats better than Qwen3.5-4B: `turbo4` moves the next-token distribution
  0.6 times as far (KL 0.0026 against 0.0044), `turbo3` and `turbo2` likewise, and `i8` leaves it where it was.
- **So, for this pack**: `--kv-dtype i8` up to 128k tokens; `i8:turbo4` for f16's speed with 2.3 GiB less at 64k;
  `turbo4` or `turbo3` past 128k.

The whole context on one 24 GB card:

```bash
xpu-serve serve -hf unsloth/Qwen3.8-27B-GGUF:Q4_0 --device GPU --spec mtp --spec-k 4 --ctx 262144 --kv-dtype turbo4
```

## Several requests at once

`--sequences N` (on `serve`) keeps up to N requests in flight, each on a sequence of its own (its own KV cache, its
prompt kept for its next turn), and runs the decode steps of all that decode as one step: the weights are read once
for the next token of each ([docs/decisions/0028](docs/decisions/0028-batched-decode.md)). Prefill chunks run a request
at a time between those steps. The KV cache is billed for each sequence at load, so `--ctx` is a sequence's context
(on a 24 GB card, Qwen3.8-27B in Q4_0 takes eight of 8,192 tokens in f16; `--kv-dtype i8` about doubles that). With
`--spec` the verifies of their speculative rounds run as one step, which they share: 8 rows, so each drafts fewer as
more requests decode (the second table).

```bash
xpu-serve serve -hf unsloth/Qwen3.8-27B-GGUF:Q4_0 --device GPU --sequences 8 --ctx 8192
```

Arc Pro B60, N requests sent at once (the six chat prompts in turn, thinking off, 256 greedy tokens each at most):
the tokens of all of them over the wall time from the first request to the last reply ("in all", prefills included),
and the server's decode speed of each request:

| Model | N = 1 | N = 2 | N = 4 | N = 8 |
|---|---|---|---|---|
| Qwen3.8-27B, Q4_0 pack (dense) | 21.7 tok/s | 39.6 in all, 20.1 each | 71.9 in all, 18.8 each | 124.4 in all, 16.7 each |
| Inkling-2-Mini, AtomicChat's AD-Q4_K (mixture of experts) | 46.5 (47.3 decoding) | 70.7 in all, 36.2 each | 93.5 in all, 24.4 each | 122.6 in all, 16.3 each |

A dense model reads the same weights for every token, so eight requests cost little more than one: 5.7 times the
tokens. A mixture of experts reads the experts each token picks, more of them as requests are added: 2.6 times at
eight.

Speculating (`--spec`; MTP's three drafts a round, DSpark's two, fewer as more requests share a verify):

| Model, drafter | N = 1 | N = 2 | N = 4 | N = 8 |
|---|---|---|---|---|
| Qwen3.8-27B, Q4_0 pack, its MTP head (`--spec mtp`) | 60.3 (61.6 decoding) | 81.0 in all, 45.8 each | 100.3 in all, 27.4 each | 121.2 in all, 16.2 each |
| Inkling-2-Mini, AD-Q4_K, DSpark (`--spec dspark`) | 59.8 (61.3 decoding) | 76.0 in all, 40.0 each | 84.3 in all, 23.3 each | 120.1 in all, 16.0 each |

For the dense model speculation pays up to four requests (81.0 against 39.6 for two, 100.3 against 71.9 for four) and
costs 3 % at eight; for the mixture of experts it pays up to two (76.0 against 70.7) and costs from four on, so serve
more than two users of Inkling-2-Mini without `--spec`.

An MTP head drafts for all the requests in one run a depth (since 2026-11-28; before, a run a request): the same drafts,
fewer launches. Chat prompts, 256 tokens, tok/s in all:

| Model, MTP head | N = 2: a run each → one run | N = 4: a run each → one run |
|---|---|---|
| Qwen3.5-4B, bf16 (k = 3) | 116.5 → 126.5 | 161.4 → 178.4 |
| Qwen3.8-27B, unsloth Q4_0 (k = 4) | 74.4 → 77.9 | 97.5 → 102.7 |

## Language models

All of them are served behind the OpenAI API ([README](README.md#chat-completions)). Where a model thinks by
default, `"chat_template_kwargs": {"enable_thinking": false}` in a request turns that off.

### Gemma 4 E2B

`google/gemma-4-E2B-it` (`gemma4`). Text and images. Drafter: `google/gemma-4-E2B-it-assistant`.

Reference:

```bash
xpu-serve serve -hf google/gemma-4-E2B-it --device GPU
```

Optimized:

```bash
xpu-serve convert -hf google/gemma-4-E2B-it --out ~/models/gemma-4-E2B-it-q4 --quant q4
xpu-serve serve ~/models/gemma-4-E2B-it-q4 --device GPU --kv-dtype i8 \
    --spec mtp --spec-k 1 -hfd google/gemma-4-E2B-it-assistant
```

- Less VRAM: `--kv-dtype i8:turbo4`, then `turbo4`, `turbo3` and `turbo2` store the KV cache in fewer bits, each at a
  growing cost in accuracy ([KV cache formats](#kv-cache-formats)).
- `--quant q8` is the pack with no measurable loss. AWQ alone (`--method awq`) did not help Gemma 4 E2B
  ([docs/decisions/0009](docs/decisions/0009-quantized-packs.md)).
- With an int8 KV cache Gemma 4 E2B changes a few answers it is unsure of
  ([docs/decisions/0010](docs/decisions/0010-int8-kv-cache.md)); leave `--kv-dtype` out where that matters.
- Images work from the original and from a pack (a pack keeps the vision tower as it is).
- Its GGUF files: [Gemma 4 E2B GGUF](#gemma-4-e2b-gguf).

Measured:

| | f16 | q8 | q4 | q4 with its assistant (k = 1) |
|---|---|---|---|---|
| Decode | 61.5 tok/s | 92 tok/s | 140 tok/s | 174 tok/s |

Checked against Hugging Face fp32 logits, greedy text and image features, and its assistant's drafts.

### Gemma 4 E4B

`google/gemma-4-E4B-it` (`gemma4`). Text and images. Drafter: `google/gemma-4-E4B-it-assistant`.

Reference:

```bash
xpu-serve serve -hf google/gemma-4-E4B-it --device GPU
```

Optimized:

```bash
xpu-serve convert -hf google/gemma-4-E4B-it --out ~/models/gemma-4-E4B-it-q4 --quant q4
xpu-serve serve ~/models/gemma-4-E4B-it-q4 --device GPU --kv-dtype i8 \
    --spec mtp --spec-k 2 -hfd google/gemma-4-E4B-it-assistant
```

- Less VRAM: `--kv-dtype i8:turbo4`, then `turbo4`, `turbo3` and `turbo2` store the KV cache in fewer bits, each at a
  growing cost in accuracy ([KV cache formats](#kv-cache-formats)).
- The notes of [Gemma 4 E2B](#gemma-4-e2b) apply: the same model code.

Measured: at q4, decode 84 tok/s, and 126 tok/s with its assistant (k = 2).

### Gemma 4 26B-A4B

`google/gemma-4-26B-A4B-it` (`gemma4`, a mixture of experts). Text and images: its vision tower standardizes the
pooled soft tokens (std_bias, std_scale), and an image's tokens attend to each other both ways in the sliding layers
(use_bidirectional_attention "vision"; the engine prefills an image in one step). Drafter:
`google/gemma-4-26B-A4B-it-assistant`.

Reference (its f16 weights do not fit a 24 GB card; there the q4 pack below is the way to run it):

```bash
xpu-serve serve -hf google/gemma-4-26B-A4B-it --device GPU
```

Optimized:

```bash
xpu-serve convert -hf google/gemma-4-26B-A4B-it --out ~/models/gemma-4-26B-A4B-it-q4 --quant q4
xpu-serve serve ~/models/gemma-4-26B-A4B-it-q4 --device GPU --kv-dtype i8 \
    --spec mtp --spec-k 2 -hfd google/gemma-4-26B-A4B-it-assistant
```

- Less VRAM: `--kv-dtype i8:turbo4`, then `turbo4`, `turbo3` and `turbo2` store the KV cache in fewer bits, each at a
  growing cost in accuracy; they need a head_dim that is a multiple of 128
  ([KV cache formats](#kv-cache-formats)).
- Its GGUF files: [Gemma 4 26B-A4B GGUF](#gemma-4-26b-a4b-gguf).

Measured on the Arc Pro B60: at q4, decode 72.9 tok/s after a 4,096-token prompt (prefill 1,940 tok/s), and 91 tok/s
with its assistant (k = 2). An image of 280 soft tokens is encoded in 0.27 s.

Against Hugging Face fp32 on the CPU (the q4 pack at f16): six text prompts at logit cosine 0.954 to 0.9997; four
image prompts at 0.985 to 0.996, the vision tower's soft tokens at 0.99976 to 0.999995, the greedy answer equal on
three of four ("The image contains a red circle, a blue square, and a green triangle."). On a tiny checkpoint of its
layout (experts beside the MLP, K = V global layers, a standardizing tower, images both ways) at cosine 1, cpu-ref and
the GPU; with the image's tokens causal instead, 0.88 to 0.985.

### Gemma 4 31B

`google/gemma-4-31B-it` (`gemma4`: 26B-A4B's layers without the experts, 60 of them). Text and images: 26B-A4B's
standardizing vision tower, an image's tokens both ways in the sliding layers. No audio. Drafter:
`google/gemma-4-31B-it-assistant`.

```bash
xpu-serve convert -hf google/gemma-4-31B-it --out ~/models/gemma-4-31B-it-q4 --quant q4
xpu-serve serve ~/models/gemma-4-31B-it-q4 --device GPU --kv-dtype i8 --ctx 32768 \
    --spec mtp --spec-k 2 -hfd google/gemma-4-31B-it-assistant
```

- Its 50 sliding layers keep their 1,024-token window alone (`--sliding-kv window`, the default): the cache grows by
  82 KB a token at f16 (41 KB with `--kv-dtype i8`), its 10 full-attention layers', beside 1.8 GiB of windows at
  f16 (0.9 GiB at i8). With the vision tower, Unsloth's Q4_K_M ([Gemma 4 31B GGUF](#gemma-4-31b-gguf)) leaves room
  for 65,536 tokens with `--kv-dtype i8`, 22,528 at f16; the q4 pack (20.0 GiB) for 32,768 with `--kv-dtype i8`.
  `--no-vision` frees 1.1 GiB. `--sliding-kv full` keeps every key (901 KB a token at f16): any shared prefix is
  reused, but 8,192 tokens is the most that fits.

Against Hugging Face fp32 on the CPU (the q4 pack at f16): six text prompts at logit cosine 0.905 to 0.9993; four
image prompts at 0.984 to 0.992, the tower's soft tokens at 0.9996 or more, the greedy answer equal on three of four.

### Gemma 4 12B

`google/gemma-4-12b-it` (`gemma4_unified`): Gemma 4's dense decoder (48 layers) with images and audio but no tower
for either. An image is cut into 48-pixel patches, each one soft token through LayerNorm, a dense layer, a position row
a side and a projection; audio is cut into 40 ms frames of 640 samples at 16 kHz, each one soft token through a
projection. An image's tokens attend to each other both ways in every layer, past the sliding window
(transformers' masks for this model), and the engine prefills an image in one step. Its generation config rules out
the end-of-image and end-of-audio tokens (`suppress_tokens`), which the model's logits set to -inf, as vLLM does.
Drafter: `google/gemma-4-12b-it-assistant` (`gemma4_unified_assistant`).

```bash
xpu-serve convert -hf google/gemma-4-12b-it --out ~/models/gemma-4-12b-it-q8 --quant q8
xpu-serve serve ~/models/gemma-4-12b-it-q8 --device GPU --kv-dtype i8 \
    --spec mtp --spec-k 2 -hfd google/gemma-4-12b-it-assistant
```

- The original's bf16 weights (23.9 GB) do not fit a 24 GB card; the q8 pack is 12.3 GB, the q4 pack 8.0 GB.
- Audio in a request: an `input_audio` part (WAV, MP3 or FLAC), any sample rate.

Measured on the Arc Pro B60 (decode of 128 tokens after a 4,096-token prompt, `--kv-dtype i8`):

| | Decode | Prefill (4k tokens) |
|---|---|---|
| q8 pack | 27.0 tok/s | 1,670 tok/s |
| q4 pack | 36.8 tok/s | 1,700 tok/s |

With its assistant (k = 2), describing eight photos in 256 tokens: the q8 pack 28 → 53 to 60 tok/s, 2.50 tokens a
round (2.71 over a 6,741-token text prompt). Its drafts after four image prompts are transformers' (q8 pack at f16
against the original in fp32: the assistant's logits at cosine 0.9994 to 0.99996, the three chained drafts equal).

Against Hugging Face fp32 on the CPU, at f16:

| | Text (six prompts) | Images (four) | Audio (five clips) |
|---|---|---|---|
| original, cpu-ref f32 | | | cosine 1, greedy all equal |
| q8 pack | 0.9993 to 0.99999, greedy equal on five | 0.9990 to 0.9998, greedy all equal | 0.953 to 0.9992 |
| q4 pack (round to nearest) | 0.940 to 0.9989 | 0.964 to 0.983 | 0.83 to 0.97 |

q4 moves this model further than it moves the Qwens: on ultrachat's test conversations through its template, against
the q8 pack, the round-to-nearest q4 pack's KL is 1.16 (the same top token at 66 % of positions), the GPTQ pack's
(`convert`'s q4 since 2026-11-29, 10.5 minutes) 0.42 (80 %). Where quality matters, the q8 pack.

The audio clips are tones, noise and chirps the model answers with little confidence: 8-bit weights move those answers
more than they move images (llama.cpp's Q8_0 file: 0.970 to 0.9997). On a tiny checkpoint of its layout, images and
audio at cosine 1 on cpu-ref and the GPU; with Gemma 4's rule for an image's tokens (the sliding layers alone, within
the window) instead of this model's, 0.82 to 0.98.

### MedGemma 2 E4B

`google/medgemma-2-E4B-it` (`gemma4`): Gemma 4 E4B's architecture unchanged, trained further on medical text and
images. Gated: accept the Health AI Developer Foundations terms on its Hugging Face page, then set `HF_TOKEN`. Text and
images; its medical audio needs the E2B / E4B audio tower, which xpu-serve does not read for Gemma 4 either. No
drafter of its own: Gemma 4 E4B's assistant drafts for it.

Reference:

```bash
xpu-serve serve -hf google/medgemma-2-E4B-it --device GPU
```

Optimized:

```bash
xpu-serve convert -hf google/medgemma-2-E4B-it --out ~/models/medgemma-2-E4B-it-q4 --quant q4
xpu-serve serve ~/models/medgemma-2-E4B-it-q4 --device GPU --kv-dtype i8 \
    --spec mtp --spec-k 2 -hfd google/gemma-4-E4B-it-assistant
```

- An image is 1,120 soft tokens (its processor_config.json; Gemma 4's is 280), the budget MedGemma 2 was trained and
  evaluated at: about 10,000 patches through the tower, 1.7 s an image on the B60. The model card's smaller budgets
  (70 or 140 a slice for CT and MRI series) cannot be chosen yet.
- Thinking is off unless asked for (`"chat_template_kwargs": {"enable_thinking": true}`); the reasoning comes back as
  `reasoning`. The sampling defaults are its generation_config.json's (temperature 1.0, top-p 0.95, top-k 64), which
  the model card recommends. The model card also asks for images before the text of a message.
- The notes of [Gemma 4 E4B](#gemma-4-e4b) apply: the same model code.

Measured on the Arc Pro B60, six chat prompts of up to 256 new tokens (six medical questions in parentheses):

| | f16 | q4 | q4 with Gemma 4 E4B's assistant (k = 2) |
|---|---|---|---|
| Decode | 37.6 tok/s | 76.3 (76.7) tok/s | 111.3 (109.0) tok/s, 2.05 tokens a round |

At q4 after a 4,096-token prompt: prefill 3,300 tok/s, decode 60.2 tok/s. The q4 pack is 7.2 GB (GPTQ, 8 minutes).

Against Hugging Face fp32 on the CPU (transformers 5.19), on the B60: six text prompts at f32 with the largest logit
difference 5.6e-4 and every greedy token equal (132 of 132), and the same greedy output at f16. Five images at the
1,120 budget (four drawn ones and the model card's chest X-ray, an RGBA PNG whose pixels come out exactly as
transformers' do): the soft tokens at cosine 1 (f32) and 0.99998 or better (f16), the prompts' logits at cosine
0.999998 or better, the greedy answers all equal at both precisions.

### MedGemma 2 26B-A4B

`google/medgemma-2-26B-A4B-it` (`gemma4`, a mixture of experts): Gemma 4 26B-A4B's architecture unchanged, trained
further on medical text and images. Gated, as [MedGemma 2 E4B](#medgemma-2-e4b). Text and images. No drafter of its
own: Gemma 4 26B-A4B's assistant drafts for it.

Reference (its f16 weights do not fit a 24 GB card; there the q4 pack below is the way to run it):

```bash
xpu-serve serve -hf google/medgemma-2-26B-A4B-it --device GPU
```

Optimized:

```bash
xpu-serve convert -hf google/medgemma-2-26B-A4B-it --out ~/models/medgemma-2-26B-A4B-it-q4 --quant q4
xpu-serve serve ~/models/medgemma-2-26B-A4B-it-q4 --device GPU --kv-dtype i8 \
    --spec mtp --spec-k 2 -hfd google/gemma-4-26B-A4B-it-assistant
```

- An image is 1,120 soft tokens, more than the sliding window (1,024): in the sliding layers its tokens see each other
  both ways only within the window, as transformers masks them ([Gemma 4 26B-A4B](#gemma-4-26b-a4b)). 3.5 to 4 s an
  image on the B60 at q4.
- The notes of [MedGemma 2 E4B](#medgemma-2-e4b) on thinking, sampling and image order apply.

Measured on the Arc Pro B60, q4 pack (16.9 GB; GPTQ, 13 minutes), the same prompts as E4B's:

| | q4 | q4 with Gemma 4 26B-A4B's assistant (k = 2) |
|---|---|---|
| Decode | 81.2 (81.8) tok/s | 93.1 (94.0) tok/s, 2.31 (2.37) tokens a round |

After a 4,096-token prompt: prefill 1,864 tok/s, decode 71.6 tok/s.

Against Hugging Face fp32 on the CPU (transformers 5.19):

- The original at f32 on cpu-ref: six text prompts, every greedy token equal (132 of 132), the logits within 3.4e-5
  but on the 1,693-token prompt (0.25, cosine 0.999992). There three of its 50,790 expert choices have their eighth
  and ninth experts within 1e-6 of each other in transformers, so rounding can pick the other expert.
- The q4 pack at f16 on the B60: text at cosine 0.979 to 0.9998 (Gemma 4 26B-A4B's pack: 0.954 to 0.9997), greedy
  equal on three of six; five images at 0.996 to 0.9987 (Gemma 4's: 0.985 to 0.996), greedy equal on three of five,
  the X-ray's included.
- Images longer than the window, on a tiny checkpoint of its layout (a 16-token window, images of 1,075 to 1,111
  tokens), cpu-ref and the GPU at f32: the logits at cosine 1 and the greedy answers equal, but for one step where
  transformers' two best tokens are 1.9e-4 apart.

### Qwen3.5-4B

`Qwen/Qwen3.5-4B` (`qwen3_5`). Text and images (its vision tower, in the checkpoint and its packs; `--no-vision`
leaves it off); its MTP head is the drafter, inside the checkpoint and its packs.

Speed on one Arc Pro B60 since the kernels adopted from Xenithium (docs/decisions/0047, main 39f88fe, its q4 GPTQ
pack, `bench`): prefill 5,003 / 5,644 / 4,976 tok/s at prompts of 512 / 2,048 / 16,384 tokens (before 4,221 / 4,524 /
3,610), decode 103 / 103 / 93 tok/s after them (before 94 / 95 / 77); since a step's outputs go through pinned host
memory (round 2) 110 / 108 / 97 tok/s, 110 over chat prompts (104); since a Gated DeltaNet layer's short step runs in
one launch and a residual's add with its norm in another (round 2) 115 / 114 / 101 tok/s, 116 over chat prompts and
118 with n-gram drafts (112), prefill 1 to 2 % faster. Since its q8 head's argmax runs in two stages over a q4 copy
(round 2; 399 MiB more of the device) and a sampled row's candidates stay on the device: greedy decode 122 / 120 / 107
tok/s, 122 over chat prompts and 124 with n-gram drafts; over chat prompts sampled at temperature 0.8 and top-k 40 115
tok/s (108), at temperature 1 over the whole vocabulary 115 (99), with top-p 0.95 115 (99), at temperature 1 with
`top_logprobs` 5 115 (90); with MTP k = 2 190 tok/s at temperature 1 (141). On the Arc B390, a q4 pack rounded to
nearest: greedy 38.5 tok/s (36.0).

Reference:

```bash
xpu-serve serve -hf Qwen/Qwen3.5-4B --device GPU
```

Optimized:

```bash
xpu-serve convert -hf Qwen/Qwen3.5-4B --out ~/models/Qwen3.5-4B-q4 --quant q4
xpu-serve serve ~/models/Qwen3.5-4B-q4 --device GPU --spec mtp --spec-k 2 --kv-dtype i8
```

- Less VRAM: `--kv-dtype i8:turbo4`, then `turbo4`, `turbo3` and `turbo2` store the KV cache in fewer bits, each at a
  growing cost in accuracy ([KV cache formats](#kv-cache-formats), measured on this model).
- `--quant q8` is the pack with no measurable loss. q4 is rounded by GPTQ (about 5 minutes on the B60): KL from f16
  0.033 / 0.021 on held-out wiki text and chat against round to nearest's 0.053 / 0.046; `--method awq-gptq` 0.031
  / 0.019 ([Quantized packs](#quantized-packs)). The MTP head is rounded to nearest.
- Its GGUF files: [Qwen3.5-4B GGUF](#qwen35-4b-gguf).

Measured:

| | f16 | q8 | q4 | q4 with MTP (k = 2) |
|---|---|---|---|---|
| Decode | 43 tok/s | 77 tok/s | 101 tok/s | 149 tok/s |

Prefill 5,000 tok/s. Over six chat prompts the MTP head takes q4 from 104 to 149 tok/s. With an int8 KV cache it
keeps its MMLU-Pro score.

Checked against Hugging Face fp32 logits and greedy text, with images too: on the Arc Pro B60 at f32 the vision
tower's rows and the logits at cosine 1, 24 greedy tokens equal on four images; at f16 rows 0.99999, logits
0.999998, greedy equal. An image of 64 tokens encodes in about 14 ms at f16.

### Qwen3.5-9B

`Qwen/Qwen3.5-9B` (`qwen3_5`). Text; its MTP head is the drafter.

Reference:

```bash
xpu-serve serve -hf Qwen/Qwen3.5-9B --device GPU
```

Optimized:

```bash
xpu-serve convert -hf Qwen/Qwen3.5-9B --out ~/models/Qwen3.5-9B-q4 --quant q4
xpu-serve serve ~/models/Qwen3.5-9B-q4 --device GPU --spec mtp --spec-k 4 --kv-dtype i8
```

- Less VRAM: `--kv-dtype i8:turbo4`, then `turbo4`, `turbo3` and `turbo2` store the KV cache in fewer bits, each at a
  growing cost in accuracy; they need a head_dim that is a multiple of 128
  ([KV cache formats](#kv-cache-formats)).
- `--quant q8` is the pack with no measurable loss.

Measured:

| | f16 | q8 | q4 | q4 with MTP (k = 4) |
|---|---|---|---|---|
| Decode | 21 tok/s | 38 tok/s | 62 tok/s | 108 tok/s |

Prefill 3,200 tok/s. MMLU-Pro (25 questions): 72 %.

Checked against Hugging Face fp32 logits, greedy text and its MTP head's drafts.

### SenseNova-Loop-9B

`sensenova/SenseNova-Loop-9B` (`sensenova_loop`; Apache 2.0; gated on the Hub: accept its terms on the model page,
then give `-hf` a token in `HF_TOKEN`), or its open preview `sensenova/SenseNova-Loop-9B-Preview`. A Qwen3.5-9B
decoder whose layers 4 to 27 run twice, with the residual carried as two streams through them (manifold-constrained
hyper-connections; [docs/decisions/0022](docs/decisions/0022-sensenova-loop.md)): 56 layer runs a token, so it
decodes at about 0.55 times Qwen3.5-9B's speed from the same bytes of weights. Text (the vision tower is not loaded).
A reasoning model: thinking is on unless a request turns it off. Its MTP head is the drafter, inside the checkpoint
and its packs.

Reference (16.7 GiB of weights on the device; 64k tokens of context fit a 24 GB card):

```bash
xpu-serve serve -hf sensenova/SenseNova-Loop-9B --device GPU
```

Optimized (56 tok/s over six chat prompts on the Arc Pro B60; 9.4 GiB at 64k tokens):

```bash
xpu-serve convert -hf sensenova/SenseNova-Loop-9B --out ~/models/SenseNova-Loop-9B-q4 --quant q4
xpu-serve serve ~/models/SenseNova-Loop-9B-q4 --device GPU --spec mtp --spec-k 2 --kv-dtype i8 --ctx 65536
```

Full context (the release's 512K tokens by its model card), the q4 pack with an int8 KV cache and no drafter:

```bash
xpu-serve convert -hf sensenova/SenseNova-Loop-9B --out ~/models/SenseNova-Loop-9B-q4 --quant q4
xpu-serve serve ~/models/SenseNova-Loop-9B-q4 --device GPU --kv-dtype i8 --ctx 524288
```

- Estimated, not measured: the cache is 14.2 GiB at 524,288 tokens, about 23 GiB in all with the weights and the
  prefill's scratch, at the edge of a 24 GB card. If it runs out of memory, `--kv-dtype i8:turbo4` (10.7 GiB of
  cache, about 20 GiB in all) or `turbo4` (7.2 GiB, about 17 GiB).
- `--ctx` is capped at the checkpoint's `max_position_embeddings`: 262,144 in the Preview's config. The release's
  config was not read here (gated).

- Closer to the original: `--quant q8` keeps 290 of the original's 300 answers below (q4 rounded to nearest: 229;
  `convert`'s q4 is GPTQ since, not measured here), at two thirds of q4's speed. `--method awq` on the q4 pack keeps
  252 at 11 % less decode speed, and its MTP rounds are slower still (42 tok/s instead of 56).
- Less VRAM: `--kv-dtype i8` stores 28 KiB a token instead of 56 (both at 64k below), `turbo4` 14.4 KiB
  ([KV cache formats](#kv-cache-formats)).
- The MTP head's second draft is accepted less often than Qwen3.5's, so `--spec-k 2` is the best on q4 and q8 (k = 3
  equals it at f16).

Measured on `sensenova/SenseNova-Loop-9B-Preview` (the release has its architecture; the gated weights were not
measured), Arc Pro B60, one GPU. Peak GPU memory of the process, prefill of a prompt of that length, then 64 greedy
tokens after it:

| Context | f16: memory | prefill | decode | q8: memory | prefill | decode | q4: memory | prefill | decode |
|---|---|---|---|---|---|---|---|---|---|
| 1k | 17.5 GiB | 1,597 tok/s | 12.2 tok/s | 9.5 GiB | 1,362 | 21.1 | 6.5 GiB | 1,384 | 32.6 |
| 2k | 17.7 GiB | 1,584 | 12.2 | 9.6 GiB | 1,355 | 21.1 | 6.7 GiB | 1,376 | 32.6 |
| 4k | 18.1 GiB | 1,559 | 12.2 | 10.0 GiB | 1,336 | 21.1 | 7.0 GiB | 1,349 | 32.6 |
| 16k | 18.9 GiB | 1,364 | 11.7 | 10.8 GiB | 1,190 | 19.7 | 7.8 GiB | 1,207 | 29.4 |
| 32k | 19.7 GiB | 1,134 | 11.2 | 11.8 GiB | 1,013 | 18.2 | 8.7 GiB | 1,026 | 26.3 |
| 64k | 21.5 GiB | 794 | 10.4 | 13.4 GiB | 732 | 16.1 | 10.5 GiB | 739 | 22.1 |

Weights on the device: 16.7 GiB (f16), 8.6 GiB (q8), 5.6 GiB (q4); packs on disk 10.4 GB and 7.1 GB, from 19.3 GB.
The KV cache takes 56 KiB a token (14 full-attention runs of 4 KV heads of 256): 3.5 GiB at 64k. The q4 pack at
64k with `--kv-dtype i8`: 9.0 GiB, decode 22.8 tok/s; with `turbo4`: 8.2 GiB, 21.7 tok/s.

Over six chat prompts (thinking off, 256 greedy tokens each), decode without → with its MTP head:

| | Without | k = 1 | k = 2 | k = 3 | k = 4 |
|---|---|---|---|---|---|
| f16 | 12.4 tok/s | 20.6 | 24.2 | 24.4 | 22.9 |
| q8 | 21.5 tok/s | 34.3 | 37.3 | 36.7 | 35.1 |
| q4 | 33.6 tok/s | 51.1 | 56.0 | 55.2 | 51.8 |

2.2 tokens a verify at k = 2. The optimized command as written (q4, k = 2, `i8`) decodes them at 56.4 tok/s.

Accuracy, against the checkpoint's own code in float32 on the CPU, 300 MMLU-Pro questions read at the option letters
with thinking off (`--readout openjev`, as for [Ornith-1.5-35B-A3B](#ornith-15-35b-a3b)):

| | Right (300) | The original's answer kept (300) | Shift |
|---|---|---|---|
| *original, f32 on the CPU* | 98 | 300 | 0 |
| f16 | 98 | 300 | 0.001 |
| q8 pack | 95 | 290 | 0.019 |
| q4 pack (round to nearest) | 96 | 229 | 0.184 |
| q4 pack, AWQ | 112 | 252 | 0.140 |

Checked against the checkpoint's own code in fp32 (transformers 5.18): last-token logits cosine 0.999997 or better at
f16, 32 greedy tokens and the MTP head's drafts equal on six prompts of up to 1,691 tokens (q8: cosine 0.9996, q4:
0.95 to 0.997); thinking, tool calls, streaming and prefix reuse through the server.

### Qwen3.6-35B-A3B

`Qwen/Qwen3.6-35B-A3B`, or its FP8 release `Qwen/Qwen3.6-35B-A3B-FP8` (half the download) (`qwen3_5_moe`, a mixture
of experts). Text and images; its MTP head is the drafter. Its GGUF file
`-hf unsloth/Qwen3.6-35B-A3B-GGUF:Q4_K_M` (UD-Q4_K_M) imports with the repository's vision tower (mmproj-BF16): 21.0
GB of weights and 0.85 GB of tower on the device, 0.1 GiB left at `--ctx 8192` on a 24 GB card (`--no-vision` frees
the tower's); it described a test picture right ("a red circle on the left and a blue square on the right") and
decodes 56 tok/s. That repository has no MTP file.

Reference (its f16 weights do not fit a 24 GB card; an FP8 checkpoint also runs as f16 on the device):

```bash
xpu-serve serve -hf Qwen/Qwen3.6-35B-A3B --device GPU
```

Optimized (a q4 pack fits one 24 GB card):

```bash
xpu-serve convert -hf Qwen/Qwen3.6-35B-A3B-FP8 --out ~/models/Qwen3.6-35B-A3B-q4 --quant q4
xpu-serve serve ~/models/Qwen3.6-35B-A3B-q4 --device GPU --spec mtp --spec-k 3 --kv-dtype i8
```

- Less VRAM: `--kv-dtype i8:turbo4`, then `turbo4`, `turbo3` and `turbo2` store the KV cache in fewer bits, each at a
  growing cost in accuracy; they need a head_dim that is a multiple of 128
  ([KV cache formats](#kv-cache-formats)).
- Its GGUF files (`qwen35moe`) import like Ornith-1.5-35B-A3B's ([Ornith-1.5-35B-A3B GGUF](#ornith-15-35b-a3b-gguf)).

Measured: at q4, decode 62 tok/s, and 94 tok/s with MTP (k = 3); prefill 1,550 tok/s.

Checked against Hugging Face on a tiny checkpoint; its q4 pack against Hugging Face fp32 logits of the checkpoint
(cosine 0.92 to 0.98); MMLU-Pro (25 questions): 80 to 84 %.

### Ornith-1.5-35B-A3B

`ornith-ai/Ornith-1.5-35B-A3B`, or its FP8 release `ornith-ai/Ornith-1.5-35B-A3B-FP8` (39 GB to download instead of
72) (`qwen3_5_moe`: Qwen3.6-35B-A3B's shape, 3B of its 35B parameters active a token, trained further by Ornith; MIT
license). Text. A reasoning model: thinking is on unless a request turns it off. Drafters: its MTP head (inside the
checkpoint and its packs) and the DFlash drafter `ornith-ai/Ornith-1.5-35B-A3B-DFlash`
([its section](#the-dflash-drafter-for-ornith-15-35b-a3b)).

Reference (its f16 weights do not fit a 24 GB card; the FP8 release also runs as f16 on the device):

```bash
xpu-serve serve -hf ornith-ai/Ornith-1.5-35B-A3B --device GPU
```

Optimized (a q4 pack fits one 24 GB card, with the drafter's pack beside it):

```bash
xpu-serve convert -hf ornith-ai/Ornith-1.5-35B-A3B-FP8 --out ~/models/Ornith-1.5-35B-A3B-q4 --quant q4
xpu-serve convert -hf ornith-ai/Ornith-1.5-35B-A3B-DFlash --target ~/models/Ornith-1.5-35B-A3B-q4 \
    --out ~/models/Ornith-1.5-35B-A3B-DFlash-q4
xpu-serve serve ~/models/Ornith-1.5-35B-A3B-q4 --device GPU --spec dflash \
    --drafter ~/models/Ornith-1.5-35B-A3B-DFlash-q4 --spec-k 3 --kv-dtype i8
```

- Less VRAM: `--kv-dtype i8:turbo4`, then `turbo4`, `turbo3` and `turbo2` store the KV cache in fewer bits, each at a
  growing cost in accuracy ([KV cache formats](#kv-cache-formats)). Long contexts are measured on the GGUF file:
  [Ornith-1.5-35B-A3B GGUF](#ornith-15-35b-a3b-gguf).
- On the Arc B390 the MTP head is the faster drafter: `--spec mtp --spec-k 2`.
- Closer to the original: round-to-nearest q4 moves this model's answers more than it moves Qwen3.6's when it answers
  without thinking (below). A pack that keeps everything but the expert banks at q8
  (`--q8 linear_attn,self_attn,shared_expert,lm_head` on `convert`, 24.2 GB), or the GGUF Q4_K_M file keeps more of the
  original's answers there, at about a tenth less speed without a drafter (with the MTP head the q8 one decodes as fast,
  83 tok/s); with thinking on, the three scored alike on 50 questions (34 to 39, within what 50 questions can tell).
- Its GGUF files: [Ornith-1.5-35B-A3B GGUF](#ornith-15-35b-a3b-gguf).

Measured over six chat prompts (thinking off, 256 greedy tokens each; drafters at the best `--spec-k`):

| | GPU memory | Decode | With MTP | With the DFlash drafter | Prefill (1k / 4k tokens) |
|---|---|---|---|---|---|
| Arc Pro B60, q4 pack | 20.4 GiB | 61 tok/s | 83 tok/s (k = 2) | 89 tok/s (k = 3) | 1,465 / 1,608 tok/s |
| Arc Pro B60, q4 with the rest at q8 | 21.2 GiB | 54 tok/s | 83 tok/s (k = 2) | 81 tok/s (k = 3) | 1,474 tok/s (1k) |
| Arc B390, q4 pack | 20.4 GiB | 36 tok/s | 55 tok/s (k = 2) | 48 tok/s (k = 3) | 639 / 728 tok/s |

The optimized command as written (the drafter at k = 3, an `i8` cache) decodes the six prompts at 89 tok/s. With
thinking on, the drafter does better: answering MMLU-Pro questions with the DFlash drafter at k = 3, the q4 pack
decoded at 102 tok/s on the B60 (the median over 50 answers of 2,700 tokens on average; the pack with the rest at q8,
95 tok/s; the GGUF Q4_K_M, 73 tok/s).

Accuracy, against the original checkpoint's own answers in float32 on the CPU:

| | MMLU-Pro, thinking on (50 questions) | MMLU-Pro read at the option letters, right (300) | The original's answer kept (300) | Shift |
|---|---|---|---|---|
| *original, f32 on the CPU* | | 125 | 300 | 0 |
| GGUF Q4_K_M | 39 (5 ran past 8,192 tokens) | 114 | 213 | 0.280 |
| q4 with the rest at q8 | 34 (8 ran past 8,192 tokens) | 111 | 198 | 0.308 |
| q4 pack | 36 (9 ran past 8,192 tokens) | 113 | 163 | 0.388 |

"Read at the option letters" is the letter read-out with thinking off (`--readout openjev`, the same 300 questions
as [docs/gguf_models.md](docs/gguf_models.md)): a reasoning model answers worse without thinking, and its answer
distributions there are wide, so they move more with rounding than Qwen3.8-27B's (shift 0.07 to 0.13 for its 4-bit
files). The q4 packs from the FP8 release and from the bf16 original hold the same tensors to cosine 0.9945 and keep
163 and 168 of the 300 ([docs/decisions/0014](docs/decisions/0014-fp8-checkpoints.md)).

Checked: the engine's prompts are the reference's token for token, and on one pack the GPU's answers differ from the
reference as much as the CPU backend's at f32 do (the difference is the rounding of the weights). The model code is
Qwen3.6-35B-A3B's (tiny-checkpoint parity with Hugging Face); the FP8 release's 30,880 FP8 tensors against the bf16
original at cosine 0.99964 or better.

### Qwen3.8-27B

`Qwen/Qwen3.8-27B`, or its FP8 release `Qwen/Qwen3.8-27B-FP8` (half the download) (`qwen3_5`). Text and images
(not beside a block drafter, which turns the vision tower off). Drafters: its MTP head (inside the checkpoint and its
packs), and the block drafters `z-lab/Qwen3.8-27B-DFlash2` and `tencent/Qwen3.8-27B-DSpine-b16`.

Reference (its f16 weights do not fit a 24 GB card; an FP8 checkpoint also runs as f16 on the device):

```bash
xpu-serve serve -hf Qwen/Qwen3.8-27B --device GPU
```

Optimized (a q4 pack fits one 24 GB card):

```bash
xpu-serve convert -hf Qwen/Qwen3.8-27B-FP8 --out ~/models/Qwen3.8-27B-q4 --quant q4
xpu-serve serve ~/models/Qwen3.8-27B-q4 --device GPU --spec mtp --spec-k 4 --kv-dtype i8
```

- Less VRAM: `--kv-dtype i8:turbo4`, then `turbo4`, `turbo3` and `turbo2` store the KV cache in fewer bits, each at a
  growing cost in accuracy; they need a head_dim that is a multiple of 128
  ([KV cache formats](#kv-cache-formats)).
- `--group 128` on `convert` reads 15% fewer bytes: the pack decodes 13% faster on both the Arc Pro B60 and the Arc
  B390, and scores 80% on 25 MMLU-Pro questions against 76% at the default group of 32.
- On the Arc B390, `--spec-k 5`.
- Faster still on prose: a DFlash 2 drafter
  ([DFlash 2 and DSpine drafters](#dflash-2-and-dspine-drafters-for-qwen38-27b)).
- Several users: `--sequences 8 --ctx 8192` decodes eight requests at once at 124.4 tok/s in all, 16.7 each, on the
  Arc Pro B60 (the Q4_0 GGUF pack); with `--spec mtp` two or four users get more (81.0 and 100.3 tok/s in all, against
  39.6 and 71.9), eight a little less ([Several requests at once](#several-requests-at-once)).
- Its GGUF files, 6 to 23 GB: [Qwen3.8-27B GGUF](#qwen38-27b-gguf).

Measured, at q4:

| | Decode | With MTP | With a DFlash 2 drafter | With a DSpine drafter | Prefill |
|---|---|---|---|---|---|
| Arc Pro B60 | 22 tok/s | 50 tok/s (k = 4) | 61 tok/s (k = 7) | 51 tok/s (k = 7) | 830 tok/s |
| Arc Pro B60, `--group 128` | | 53 tok/s | 62 tok/s | | |
| Arc B390 | 6.9 tok/s | 18 tok/s (k = 5) | 20 tok/s (k = 7) | 17.5 tok/s (k = 7) | 460 tok/s |
| Arc B390, `--group 128` | | 20 tok/s | 23 tok/s | | |

MMLU-Pro (25 questions): 76 %.

Checked against Hugging Face on a tiny checkpoint (its head ratios and RoPE, its MTP head), and the DFlash, DFlash 2
and DSpine drafters against their PyTorch code.

### Qwen4-35B-A3B

`Qwen/Qwen4-35B-A3B` (`qwen4_moe`, Apache 2.0): Qwen3.6-35B-A3B's decoder with a gated residual of 4 streams in
place of its norms, an n-gram embedding read from a 160M-row host table, and sparse attention in its full-attention
layers ([docs/decisions/0045](docs/decisions/0045-qwen4.md)). Text and images (Qwen3-VL vision tower; video not yet
supported). A reasoning model: thinking is on (`reasoning_effort: "high"`) unless a request turns it off. Its MTP
head drafts (`--spec mtp`). GGUF files: [Qwen4-35B-A3B GGUF](#qwen4-35b-a3b-gguf).

Straight from the Hub (its 70 GB of weights do not fit one 24 GB card: the first start converts them once into a q4
pack in xpu-serve's cache, about 24 minutes on an Arc Pro B60; later starts take ~10 seconds):

```bash
xpu-serve serve -hf Qwen/Qwen4-35B-A3B --device GPU
```

Optimized (q4 pack: 21.1 GB device weights at default `--group 32`, or 18.0 GB at `--group 128` for faster decode and
opt-in W4A8 prefill; MTP head adds 0.5 GB):

```bash
xpu-serve convert -hf Qwen/Qwen4-35B-A3B --out ~/models/Qwen4-35B-A3B-q4 --quant q4
xpu-serve serve ~/models/Qwen4-35B-A3B-q4 --device GPU --spec mtp --spec-k 2              # fastest decode
xpu-serve serve ~/models/Qwen4-35B-A3B-q4 --device GPU --ctx 49152                  # most accurate cache
xpu-serve serve ~/models/Qwen4-35B-A3B-q4 --device GPU --ctx 90112 --kv-dtype i8    # longest single-card context

# Group-128 pack + W4A8 prefill (18.0 GB device weights, faster plain decode and prefill, best on iGPUs):
xpu-serve convert -hf Qwen/Qwen4-35B-A3B --out ~/models/Qwen4-35B-A3B-q4-g128 --quant q4 --group 128
xpu-serve serve ~/models/Qwen4-35B-A3B-q4-g128 --device GPU --backend-opt w4a8=on --spec mtp --spec-k 2
```

Most accurate (q8 pack: 33.6 GiB device weights across two 24 GB cards):

```bash
xpu-serve convert -hf Qwen/Qwen4-35B-A3B --out ~/models/Qwen4-35B-A3B-q8 --quant q8
xpu-serve serve ~/models/Qwen4-35B-A3B-q8 --devices GPU.0,GPU.1 --ctx 262144
```

Key options and behavior:

- **Host n-gram table**: 21.8 GB at q8 in a pack (41 GB BF16 in the release), 16 rows of 128 read per token. A host
  with at least twice the table's size in RAM maps its pages at load (0.4 to 0.8 s from the page cache); a smaller
  host (such as a 32 GB laptop) demand-pages them as steps need them and logs that at load.
- **Context and sparse attention**: each token attends to 2,048 indexed tokens (512 groups of 4) plus its unfinished
  group. Up to `--ctx 2051` builds plain causal attention (exact, fastest decode); longer `--ctx` builds the sparse
  kernels. One 24 GB card holds up to 63,488 tokens in `f16` KV (23,680 B/tok) or 111,616 in `--kv-dtype i8`
  (13,600 B/tok, including indexer keys and group keys). Sparse attention supports `f16` and `i8`; TurboQuant formats
  are refused by name.
- **Thinking**: `reasoning_effort` accepts `xhigh`, `high` (default), `low`, or `off` at the request top level or in
  `chat_template_kwargs`; `enable_thinking: false` maps to `off`. Other values are refused by name. History preserves
  reasoning by default (`preserve_thinking: true`).
- **Prompt encoding**: ported directly from the checkpoint's `encoding_qwen4.py` (`chat/qwen4_encoding`). Message
  text is tokenized literally (`<think>` or `<|im_end|>` in user text becomes ordinary tokens); the Jinja template in
  `tokenizer-compat/` is not used.
- **Sampling defaults** (`generation_config.json`): `temperature: 1.0`, `top_k: 20`, `top_p: 0.95`.

#### Speed

Current throughput on Arc Pro B60 and Arc B390 (`q4` GPTQ pack and two-card `q8` pack, `bench`, greedy; round-by-round
kernel history in [docs/decisions/0047](docs/decisions/0047-xenithium-kernels.md)):

| Hardware & pack | Workload | Plain decode | MTP `k=2` decode | Prefill (plain / MTP) |
|---|---|---:|---:|---:|
| Arc Pro B60, q4 pack | 512t prompt (`f62047e`) | **119.0 tok/s** | **190.9 tok/s** (2.89/v) | 3,205 / 3,188 tok/s |
| Arc Pro B60, q4 g128 (`w4a8=on`) | 512t / 2,048t prompt | **128.5 / 118.7 tok/s** | **179.0 tok/s** (2.54/v) | **4,417 / 5,051 tok/s** |
| Arc Pro B60, q4 pack | chat prompts (`bench --prompts`) | 104 tok/s | 141.2 tok/s | 1,044 tok/s (MTP) |
| Arc Pro B60, q4 pack | 2,048t prompt | 98 tok/s | 176.9 tok/s | 3,783 / 3,658 tok/s |
| Arc Pro B60, q4 pack | 16,384t prompt | 97 tok/s | 134.4-174.0 tok/s | 3,386 / 3,301 tok/s |
| Two Arc Pro B60s, q8 pack | 2,048t prompt | 75.5 tok/s | 106.8 tok/s | 3,140 tok/s |
| Arc B390 iGPU (30 GB RAM), q4 pack | short chat (43t real) | **44.4 tok/s** | **63.8 tok/s** (2.28/v) | 355 tok/s |
| Arc B390 iGPU (30 GB RAM), q4 pack | 512t prompt | **44.15 tok/s** | **81.0 tok/s** (2.89/v) | 1,233 / 1,160 tok/s |
| Arc B390 iGPU (30 GB RAM), q4 pack | 2,048t prompt | **42.85 tok/s** | **76.45 tok/s** (2.82/v) | 1,278-1,444 tok/s* |
| Arc B390 iGPU (30 GB RAM), q4 g128 (`w4a8=on`) | short chat (43t real) | **49.4 tok/s** | **67.0 tok/s** (2.20/v) | **463 tok/s** (92.8 ms) |
| Arc B390 iGPU (30 GB RAM), q4 g128 (`w4a8=on`) | 512t prompt | **48.9 tok/s** | **80.6 tok/s** (2.70/v) | **1,554 / 1,564 tok/s** |
| Arc B390 iGPU (30 GB RAM), q4 g128 (`w4a8=on`) | 2,048t prompt | **47.5 tok/s** | **79.5 tok/s** (2.76/v) | **2,028 / 1,915 tok/s** |

*\*Arc B390 2,048t prefill: `1,278-1,406 tok/s` typical at default `--prefill-chunk 1024`, `1,444 tok/s` at
`--prefill-chunk 512`.*

- **Sampled decode on Arc Pro B60** (q4 pack, chat prompts, on-device candidate selection): **104 tok/s** plain at
  `temperature=0.8, top_k=40`, `temperature=1.0`, `top_p=0.95`, or `temperature=1.0, top_logprobs=5` (matching greedy);
  **139 tok/s** with MTP `k=2` at `temperature=1.0`.
- **Long-context decode on Arc Pro B60** (q4 pack, sparse attention past 2,051 tokens): **93 / 93 / 92 tok/s** plain
  at 2K / 16K / 32K (16K sparse attention takes 0.72 ms of a 9.8 ms device step), **161 tok/s** with MTP `k=2` at 32K.

#### Images

Images (`image_url` parts) work by default on one 24 GB card alongside the q4 pack. At load, the server reserves device
memory for the largest image that fits beside the requested context and refuses larger images with a `400` naming the
`--image-max-pixels` value that fits:

```bash
xpu-serve serve -hf Qwen/Qwen4-35B-A3B --device GPU                         # images up to 5,627 tokens
xpu-serve serve -hf Qwen/Qwen4-35B-A3B --device GPU --spec mtp --spec-k 2   # with MTP: up to 1,718-2,126 tokens
```

Maximum image size beside the q4 pack on one 24 GB card (`f16` KV cache, default `--prefill-chunk 1024`; packs from
`convert` revision 3 store the tower at q8, older packs in bf16):

| `--ctx` | Tower at q8 (default) | Tower in bf16 | With `--spec mtp --spec-k 2` (q8) |
|---|---|---|---|
| 8,192 (default) | 5,627 tokens | 4,010 tokens | 1,718-2,126 tokens* |
| 12,288 | - | 3,466 tokens | text only |
| 16,384 | 4,539 tokens | 2,875 tokens | text only |
| 20,480 | - | 2,280 tokens | text only |
| 24,576 | 3,450 tokens | text only | text only |
| 32,768 | 2,261 tokens | text only | text only |

*\*With the 32 MiB on-device MTP row buffer (`--prefill-chunk 1024`), pass `--kv-dtype i8` or `--prefill-chunk 512` to
keep up to 1,718-1,748 image tokens at `--ctx 8192 --spec mtp --spec-k 2`. "Text only" means fewer than 64 image
tokens fit, so vision is disabled with a warning. Pass `--no-vision` to reclaim tower memory for longer text
contexts.*

- **Memory**: the vision tower uses 574 MiB at q8 (852 MiB in bf16; its 4,304-column MLP outputs stay bf16 at group 32)
  and ~155 KB/token in the shared step workspace (an image of ~2,000 tokens fits inside the decoder's 0.3 GiB step
  workspace at no extra cost).
- **Token count and encode time**: 1 token per 32 x 32 pixels after Qwen2-VL resizing (65,536 to 16,777,216 pixels).
  A 640 x 480 photo is 300 tokens (70-120 ms on B60), an 800 x 520 receipt is 400 tokens, and a 2048 x 1365 photo is
  2,752 tokens (2.8 s on B60; pass `--image-max-pixels 2177024` to fit beside MTP at `--ctx 8192`).
- **Quality**: greedy visual answers (cats/remotes count, baseball players, full receipt line items and total, beach
  scene, receipt recall after 3,300 tokens of text past the sparse budget) match across bf16 tower, q8 tower, and MTP.
  Tower rows against transformers fp32 (f16 on B60): cosine `0.99994-0.999999` (bf16) and `0.99988-0.99995` (q8).

#### Pack accuracy

Measured against the fp32 checkpoint (`cpu-ref`, identical logits to transformers) on wikitext-2 test (8 windows of
512 tokens, 2,040 positions):

| Pack | Device weights | Perplexity (fp32: 6.99) | Mean KL from fp32 | Same top token |
|---|---:|---:|---:|---:|
| q8, two cards (`--devices`) | 33.6 GiB | 6.95 | 0.025 | 93.6 % |
| q4, `--method awq-gptq` | 21.1 GB | 7.00 | 0.087 | 86.7 % |
| q4 (GPTQ, default) | 21.1 GB | 6.96 | 0.096 | 86.4 % |
| q4, `--method rtn` | 21.1 GB | 7.31 | 0.152 | 83.8 % |

- Qwen4 is more sensitive to quantization than Qwen3 (q8 KL is 0.024 vs 0.0006 on Qwen3-8B; transformers shows the
  same shift under identical rounding). `--method awq-gptq` gives the closest q4 pack (~18 min convert on B60 vs
  17 min for GPTQ) for ~2 % decode speed.
- At 4,096-token windows (sparse attention past 2,051): q8 on two B60s has KL `0.018` (`94.4 %` top-token match); q4
  GPTQ with `--kv-dtype i8` moves KL from `0.0816` (`f16`) to `0.0824` (`i8`, perplexity 7.25 vs 7.27, fp32 7.20).
- On wikitext-2 test (4 chunks of 2,048 tokens, 4,092 scored positions): `q4 --group 128` GPTQ (18.0 GB device weights)
  scores perplexity `7.114` vs `7.042` for `q4 --group 32` (+1.03 %, saving 3.1 GB VRAM). Enabling
  `--backend-opt w4a8=on` on `q4 --group 128` shifts perplexity to `7.157` (ratio `1.006`, mean KL `0.0185`, median KL
  `0.0068`, `94.60 %` same top-1 token) while also saving 1.1 GiB of step dequantization scratch.

#### Long contexts and needle retrieval

Tested on Arc Pro B60 (single sequence, 1,024-token prefill chunks; needle = exact line lookup at start, middle, and
end of prompt with thinking off):

| Pack & hardware | `--kv-dtype` | `--ctx` | Tested prompt | Needles found | Notes |
|---|---|---:|---:|---|---|
| q4 GPTQ, one B60 | `f16` (auto) | 63,488 | 62,434 tokens | 3 / 3 | largest `f16` context on 24 GB |
| q4 GPTQ, one B60 | `i8` | 111,616 | 111,116 tokens | 2 / 3 (3 / 3 at 116k) | best single-card balance |
| q8, two B60s | `f16` (auto) | 262,144 | 260,492 tokens | 3 / 3 | 2.6 GiB left per card; KL 0.018 |

- Complete groups' indexer keys stay cached in the indexer slot (64 bytes/token across the 10 full-attention layers),
  so each decode step computes only newly completed groups and maintains near-constant decode speed out to 111k tokens.
- The server reserves the full KV cache, step arena, and scratch at load; any `--ctx` that does not fit is refused
  with the maximum that does.

#### Speculative decoding (MTP head)

Qwen4's MTP head (one sparse-attention MoE layer inside gated residuals, reading the last layer's streams;
[docs/decisions/0045](docs/decisions/0045-qwen4.md)) is quantized into the pack by `convert` (~0.5 GB on GPU, plus
16.1 MiB / 32.1 MiB for the on-device hidden ring at `--prefill-chunk 512 / 1024`). Older packs with a 1.7 GB bf16
MTP head do not fit one card beside the q4 trunk and must be re-converted.

Draft-count sweep (baseline pre-round-1 measurement over 24 chat prompts at `--ctx 2048` and three 15.8k prompts at
`--ctx 16384`; tokens/verify in parentheses, see [Speed](#speed) above for current throughput):

| Arc Pro B60 (sweep) | `spec off` | `k = 1` | `k = 2` | `k = 3` | `k = 4` | `--spec-adaptive` (`k <= 4`) |
|---|---:|---:|---:|---:|---:|---:|
| q4 pack (GPTQ), `--ctx 2048` | 68.5 | 89.8 (1.81) | **91.6** (2.21) | 89.6 (2.34) | 80.4 (2.38) | **96.8** (2.18) |
| q4 pack (GPTQ), 15.8k prompts | 66.2 | - | **90.3** (2.20) | - | - | - |
| GGUF UD-IQ4_XS, `--ctx 2048` | 57.2 | 80.0 (1.82) | **82.4** (2.24) | 76.1 (2.37) | 69.3 (2.45) | - |

- **Acceptance matches llama.cpp**: per-draft acceptance at `k = 1..4` is `0.824 / 0.623 / 0.460 / 0.364` on
  `UD-IQ4_XS` (`0.816 / 0.632 / 0.465 / 0.358` on llama.cpp CPU `--spec-type draft-mtp`) and `0.814 / 0.609 / 0.451 /
  0.349` on our q4 pack. Because chained drafts drop off quickly, `--spec-k 2` is the default sweet spot and
  `--spec-adaptive` adjusts per request.
- **Greedy text**: bit-identical to plain decode on `cpu-ref` (f32). On GPU f16, verify uses multi-row matrix-engine
  GEMVs while plain decode uses single-row GEMVs, causing occasional near-tie synonym splits; `--backend-opt
  gemv=vector` aligns 5 of 6 chat replies word for word.

#### Parity

- **Text vs transformers fp32** (`qwen4_moe` on main): tiny checkpoints (`make_tiny.py --arch qwen4_moe`, dense and
  16-token sparse budget) match within `3.6e-7` with 100 % greedy match on `cpu-ref` and B60 f32. Real checkpoint on
  `cpu-ref` f32: 7 prompts up to 1,703 tokens match at cosine `1.0` (32/32 greedy tokens each); past the sparse budget
  (2,995 tokens) cosine `0.9998` and 100 % greedy match (transformers itself shifts to cosine `0.9994` between chunked
  and token-by-token GDN).
- **Sparse attention vs fp64 cpu-ref**: within `4e-8` on `f16` KV and `1.5e-4` on `i8` KV
  (`device_sparse_attention.cpp`).
- **Tokenizer and chat**: checked against reference fixtures in `tests/fixtures/tokenizer/qwen4_cases.json` and
  `tests/fixtures/chat/qwen4_*`.
- **Images vs transformers fp32** (`hf_media_reference.py`, `media_parity.cpp`): tiny VL checkpoint (`qwen4_moe_vl`,
  16-token sparse budget) matches within `4e-7` and 100 % greedy tokens on `cpu-ref` and B60 f32/f16. Real release on
  `cpu-ref` f32: 3 photos + receipt (291-431 tokens) match at cosine `1.0` (16/16 greedy tokens); 2048 x 1365 photo
  (2,783 tokens, sparse) matches tower rows at cosine `1.0` (`2e-4`) and last logits at cosine `0.988` (cosine `0.9996`
  against token-by-token transformers) with 100 % greedy match.

### LFM3-1.7B

`LiquidAI/LFM3-1.7B` (`lfm3`; its tokenizer and chat template come under the LFM Open License v1.0, which limits
commercial use). Text; no drafter exists for it.

Reference:

```bash
xpu-serve serve -hf LiquidAI/LFM3-1.7B --device GPU
```

Optimized (its q8 pack: at q4 its reasoning runs long more often):

```bash
xpu-serve convert -hf LiquidAI/LFM3-1.7B --out ~/models/LFM3-1.7B-q8 --quant q8
xpu-serve serve ~/models/LFM3-1.7B-q8 --device GPU --kv-dtype i8
```

- Less VRAM: `--kv-dtype i8:turbo4`, then `turbo4`, `turbo3` and `turbo2` store the KV cache in fewer bits, each at a
  growing cost in accuracy; they need a head_dim that is a multiple of 128
  ([KV cache formats](#kv-cache-formats)).
- It thinks by default; `"chat_template_kwargs": {"enable_thinking": false}` in a request turns that off.

Measured:

| | f16 | q8 | q4 |
|---|---|---|---|
| Decode | 99 tok/s | 159 tok/s | 206 tok/s |

Prefill 12,000 tok/s. Run to 64k tokens of context. MMLU-Pro (25 questions): 60 %.

Checked against Hugging Face fp32 logits and greedy text (the checkpoint's own modeling code).

### Qwen3 (0.6B to 32B, 30B-A3B)

`Qwen/Qwen3-0.6B` to `Qwen/Qwen3-32B` (`qwen3`) and `Qwen/Qwen3-30B-A3B` (`qwen3_moe`, a mixture of experts, 3B of
its 30B parameters active a token; its experts stored one by one, joined into banks at load), Apache-2.0. Text. They
think by default; `"chat_template_kwargs": {"enable_thinking": false}` turns that off. The 2507 releases
(`-Instruct-2507`, `-Thinking-2507`) are the same model types. No drafter is published; prompt lookup
(`--spec ngram`) works with any of them.

Reference:

```bash
xpu-serve serve -hf Qwen/Qwen3-8B --device GPU
```

Optimized (Qwen3-8B at q8 keeps the original's answers; the MoE needs q4 to fit a 24 GB card):

```bash
xpu-serve convert -hf Qwen/Qwen3-8B --out ~/models/Qwen3-8B-q8 --quant q8
xpu-serve serve ~/models/Qwen3-8B-q8 --device GPU --kv-dtype i8
xpu-serve convert -hf Qwen/Qwen3-30B-A3B --out ~/models/Qwen3-30B-A3B-q4 --quant q4
xpu-serve serve ~/models/Qwen3-30B-A3B-q4 --device GPU --kv-dtype i8
```

- Less VRAM: `--kv-dtype i8:turbo4`, then `turbo4`, `turbo3` and `turbo2` store the KV cache in fewer bits, each at a
  growing cost in accuracy ([KV cache formats](#kv-cache-formats)).
- q4 is rounded by GPTQ (7 minutes for Qwen3-8B on the B60): KL from f16 on held-out text 0.032 against round to
  nearest's 0.085, 890 of 1,000 MMLU answers kept against 853; `--method awq-gptq` keeps 919 at 11 % less decode
  speed ([Quantized packs](#quantized-packs)). The table below is of round-to-nearest packs.
- With thinking on, a forced tool call (`tool_choice` required or named) or a `response_format` waits for the
  thought to close: Qwen 3's template leaves `<think>` to the model, which may open it before the answer.

Measured on the Arc Pro B60 (decode of 128 tokens after a 4,096-token prompt, and that prompt's prefill):

| | Decode | Prefill (4k tokens) |
|---|---|---|
| Qwen3-8B, f16 | 20.1 tok/s | 2,880 tok/s |
| Qwen3-8B, q8 pack | 33.9 tok/s | 2,440 tok/s |
| Qwen3-8B, q4 pack | 51.0 tok/s | 2,470 tok/s |
| Qwen3-30B-A3B, q4 pack | 55.5 tok/s | 1,800 tok/s |

Against Hugging Face fp32 on the CPU, six prompts (last-token logits; greedy tokens of 32):

| | Logits cosine | Greedy tokens equal |
|---|---|---|
| Qwen3-0.6B, f16 and f32 | 1 | 32 of 32 on all six |
| Qwen3-8B, f16 | 0.99999 or more | 32 of 32 on all six |
| Qwen3-8B, q8 pack | 0.9991 to 0.99997 | 32 of 32 on all six |
| Qwen3-8B, q4 pack (round to nearest) | 0.896 to 0.995 | 4 to 32 |
| Qwen3-8B, q4 AWQ pack | 0.951 to 0.9993 | 1 to 32 |
| Qwen3-30B-A3B, q4 pack (round to nearest) | 0.770 to 0.997 | 13 to 32 |

The model code: tiny dense and MoE checkpoints against Hugging Face at cosine 1 (cpu-ref and the GPU, f32).

### Llama 3 (3.1, 3.2, 3.3)

`meta-llama/Llama-3.1-8B-Instruct`, `Llama-3.2-1B-Instruct`, `Llama-3.2-3B-Instruct` (`llama`; gated: request
access on Hugging Face and pass a token, or use Unsloth's ungated copies `unsloth/Llama-3.1-8B-Instruct`,
`unsloth/Llama-3.2-1B-Instruct`, ...). Llama 3.3-70B is the same model type, but needs more memory than a 24 GB card
even at q4. Text. Llama 3's RoPE scaling (`rope_type` `llama3`) and the head tied (3.2) or not (3.1). No drafter here;
prompt lookup (`--spec ngram`) works.

Reference:

```bash
xpu-serve serve -hf unsloth/Llama-3.1-8B-Instruct --device GPU
```

Optimized:

```bash
xpu-serve convert -hf unsloth/Llama-3.1-8B-Instruct --out ~/models/Llama-3.1-8B-Instruct-q8 --quant q8
xpu-serve serve ~/models/Llama-3.1-8B-Instruct-q8 --device GPU --kv-dtype i8
```

- Less VRAM: `--kv-dtype i8:turbo4`, then `turbo4`, `turbo3` and `turbo2` store the KV cache in fewer bits, each at a
  growing cost in accuracy ([KV cache formats](#kv-cache-formats)).
- Tool calls: the template asks for a JSON object `{"name": ..., "parameters": {...}}` as the whole reply. A reply
  that starts with `{` (or holds `<|python_tag|>`) is read as calls only when the request has tools (vLLM's
  `llama3_json` rule); otherwise it is content. `tool_choice` required or named holds the reply to that syntax, `"; "`
  between calls. The 3.2 template renders one call per assistant turn in the history and refuses more.
- The template writes today's date into the system turn; `"chat_template_kwargs": {"date_string": "26 Jul 2024"}`
  fixes it (a prompt that changes each day is not reused from the prefix cache across days).

Measured on the Arc Pro B60 (decode of 128 tokens after a 4,096-token prompt, and that prompt's prefill):

| | Decode | Prefill (4k tokens) |
|---|---|---|
| Llama-3.2-1B-Instruct, f16 | 127 tok/s | 12,260 tok/s |
| Llama-3.2-3B-Instruct, f16 | 47.9 tok/s | 5,880 tok/s |
| Llama-3.1-8B-Instruct, f16 | 23.7 tok/s | 3,130 tok/s |
| Llama-3.1-8B-Instruct, q8 pack | 40.9 tok/s | 2,700 tok/s |
| Llama-3.1-8B-Instruct, q4 pack | 56.2 tok/s | 2,760 tok/s |

Against Hugging Face fp32 on the CPU, six prompts (last-token logits; greedy tokens, 32 or the reply's end):

| | Logits cosine | Greedy tokens equal |
|---|---|---|
| Llama-3.2-1B-Instruct, f16 and f32 | 0.999999 or more | all, on all six |
| Llama-3.1-8B-Instruct, f16 | 0.999999 or more | all, on all six |
| Llama-3.1-8B-Instruct, q8 pack | 0.99977 to 0.99994 | all on five; 9 of 32 on one |
| Llama-3.1-8B-Instruct, q4 pack | 0.970 to 0.991 | 0 to 32 |

The model code: a tiny checkpoint with Llama 3's RoPE scaling against Hugging Face at cosine 1 (cpu-ref and the GPU,
f32); the tokenizer (47 texts, the begin-of-text token) and the chat template (38 conversations) as transformers'.
Through the server, Llama-3.1-8B-Instruct (q4) called the tool itself under `auto`, and every forced choice
(required, named, two in parallel and one, streamed, Anthropic's `any`) gave well-formed calls.

### Inkling-2-Mini

`thinkingmachines/Inkling-2-Mini` (`inkling2_loop`; Apache 2.0): a mixture of experts of 26.4B parameters (128
experts, 8 a token) whose layers 6 to 17 run three times, 48 layer runs a token, without rotary positions
([docs/decisions/0026](docs/decisions/0026-inkling2.md)). Text and images: a pack of the checkpoint keeps its vision
tower (an image is one token per 40 x 40 pixels, not resized), and so does a GGUF file's import, from the
repository's `mmproj-BF16.gguf`, which `-hf` fetches with it. Its drafter (DSpark) is
inside the checkpoint and its packs, and a file of its GGUF repository ([DSpark](#dspark-inkling-2s-drafter)). Its
thinking comes back as `reasoning` (and `reasoning_content`) and its tool calls as `tool_calls`; a request's
`reasoning_effort` (none, minimal, low, medium, high, xhigh, max) sets how much it thinks, 0.9 (high) when left out.

Reference: the release stores its experts in NVFP4 and MXFP8, which a backend holds as f16 (49 GiB): more than a 24 GB
card or an Arc B390 has. The release's own values on one device are its lossless GGUF file, UD-Q8_K_XL (21.3 GiB: the
NVFP4 experts as stored, the rest in bf16; [Inkling-2-Mini GGUF](#inkling-2-mini-gguf)).

Two settings per device, from the measurements below: the closest to the release that fits, and the balance of
accuracy, speed and context. UD-Q4_K_M scores within 0.3 % of the lossless file's perplexity at 15.4 GiB.

| | Best accuracy: UD-Q8_K_XL | Balanced: UD-Q4_K_M |
|---|---|---|
| Arc Pro B60 (24 GB) | 35.5 tok/s, 39.3 with DSpark; text only: 63,488 tokens with an `i8` cache, 186,368 in `turbo3` | 43.2 tok/s, 47.1 with DSpark; 369,664 tokens in `i8`, 993,280 in `turbo3` (all 1,048,576 text only) |
| Arc B390 (30 GB of system memory) | 16.3 tok/s, 18.1 with DSpark; 262,144 tokens in `i8`, 524,288 in `turbo3` | 23.1 tok/s, 24.9 with DSpark; 524,288 tokens in `i8`, all 1,048,576 in `turbo3` |

Arc Pro B60:

```bash
xpu-serve serve -hf unsloth/Inkling-2-Mini-GGUF:UD-Q8_K_XL --device GPU --spec dspark --spec-k 1 \
    --kv-dtype i8 --ctx 28672 --no-vision                                            # best accuracy
xpu-serve serve -hf unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M --device GPU --spec dspark --spec-k 1 \
    --kv-dtype i8 --ctx 262144                                                       # balanced
```

Arc B390:

```bash
xpu-serve serve -hf unsloth/Inkling-2-Mini-GGUF:UD-Q8_K_XL --device GPU --spec dspark --spec-k 1 \
    --kv-dtype i8 --ctx 131072                                                       # best accuracy
xpu-serve serve -hf unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M --device GPU --spec dspark --spec-k 1 \
    --kv-dtype i8 --ctx 262144                                                       # balanced
```

`--ctx` is reserved when the model loads, and a context that does not fit is refused there with the most tokens that
do. On the Arc Pro B60 (strict bill: the KV cache of the whole context, each program's largest step, the vision
tower's arena):

| File, KV cache | Text and images | With DSpark | Text only (`--no-vision`) | Text only, with DSpark |
|---|---|---|---|---|
| UD-Q8_K_XL, `i8` | 1,024 | none | 63,488 | 28,672 |
| UD-Q8_K_XL, `turbo3` | 7,168 | none | 186,368 | 91,136 |
| UD-Q4_K_M, `i8` | 369,664 | 300,032 | 437,248 | 360,448 |
| UD-Q4_K_M, `turbo3` | 993,280 | 808,960 | all 1,048,576 | 967,680 |

The vision tower's arena holds a whole image's patches, which the lossless file cannot spare beside the drafter: its
best-accuracy setting on the B60 is text only. The drafter adds its weights (0.45 GiB from the repository's file, whose
head is folded through the output layer: [DSpark](#dspark-inkling-2s-drafter)), a ninth KV slot that grows
with the context and a verify's step; a long document decodes faster without it (below). The B390's contexts are the
longest run there, its memory shared with the system, before the load-time reservation: not yet checked against it.

Fastest (a q4 pack of the checkpoint with its drafter, perplexity +1.6 %: 57.7 tok/s over six chat prompts on the Arc
Pro B60, 26.7 on the Arc B390):

```bash
xpu-serve convert -hf thinkingmachines/Inkling-2-Mini --out ~/models/Inkling-2-Mini-q4 --quant q4
xpu-serve serve ~/models/Inkling-2-Mini-q4 --device GPU --spec dspark --spec-k 1 --kv-dtype i8
```

- Long contexts: forty of the 48 layer runs attend within 1,024 tokens and keep only that window, so the KV cache
  grows by 32 KiB a token at f16 (16.5 KiB in `i8`, 8.25 KiB in `turbo4`, 6.25 KiB in `turbo3`;
  [KV cache formats](#kv-cache-formats)). `i8` costs next to nothing here (perplexity +0.23 % on the lossless file),
  `turbo4` +0.28 % and `turbo3` +2.0 % (on UD-Q4_K_M, KL 0.010 and 0.024), more than the file's own +0.29 %: past
  65,536 tokens on the B60 the balanced file in `i8` or `turbo4` keeps more of the model than the lossless one in
  `turbo3`.
- Closer to the original than UD-Q4_K_M without the lossless file's size: the q8 pack (25.1 GiB, larger than the
  release's NVFP4 experts) fits the Arc B390 only, where it decodes at 16.5 tok/s.
- The drafter gains about a tenth: every draft verified reads the experts of its own token, and the first draft is
  accepted 63 % of the time, so one draft a round is the best.
- Several users: `--sequences N` decodes N requests at once; on the Arc Pro B60, AtomicChat's AD-Q4_K gives 70.7
  tok/s in all for two, 93.5 for four, 122.6 for eight (16.3 each), against 46.5 for one (with `--spec dspark` 76.0
  for two, less from four on)
  ([Several requests at once](#several-requests-at-once)): a mixture of experts reads the experts each token picks.

Measured over six chat prompts (greedy; 256 tokens each on the B60, 128 on the B390). Perplexity over 4,096 positions of
wikitext-2 (16 windows of 512 tokens, the last 256 of each scored; `tests/unit/model/kv_format_quality.cpp`); against
Hugging Face fp32 (transformers' `Inkling2Loop`), the last-token logits' cosine (lowest and mean of six prompts of up to
1,775 tokens) and how many of 32 greedy tokens stay equal, per prompt:

| | GPU memory | Decode | With DSpark | Prefill (512 tokens) | Perplexity | Logits cosine | Greedy tokens kept |
|---|---|---|---|---|---|---|---|
| Arc Pro B60, GGUF UD-Q8_K_XL | 21.3 GiB | 35.5 tok/s | 39.3 tok/s | 612 tok/s | 8.108 | 0.9999 / 1.0000 | 32 on all six |
| Arc Pro B60, GGUF UD-Q4_K_M | 15.4 GiB | 43.2 tok/s | 47.1 tok/s | 589 tok/s | 8.131 (+0.29 %) | 0.9995 / 0.9999 | 32, 31, 32, 26, 32, 32 |
| Arc Pro B60, q4 pack | 15.4 GiB | 51.9 tok/s | 57.7 tok/s | 604 tok/s | 8.240 (+1.63 %) | 0.9981 / 0.9991 | 32, 31, 22, 26, 4, 32 |
| Arc B390, GGUF UD-Q8_K_XL | 21.3 GiB | 16.3 tok/s | 18.1 tok/s | 216 tok/s | | 0.9999 / 1.0000 | 32, 31, 32, 32, 4, 32 |
| Arc B390, GGUF UD-Q4_K_M | 15.4 GiB | 23.1 tok/s | 24.9 tok/s | 220 tok/s | | 0.9997 / 0.9999 | 32, 32, 32, 26, 32, 32 |
| Arc B390, q4 pack | 15.4 GiB | 24.1 tok/s † | 26.7 tok/s † | 230 tok/s | | 0.9981 / 0.9991 | 32, 31, 22, 26, 4, 32 |
| Arc B390, q8 pack | 25.1 GiB | 16.5 tok/s † | 17.3 tok/s † | 208 tok/s | | 0.9998 / 0.9999 | 32, 32, 32, 32, 4, 32 |

† Measured before the decode fixes of [docs/decisions/0026](docs/decisions/0026-inkling2.md) (the routers' top-k,
RmsNorm, the block residual's transpose), which made a decode step 15 to 23 % faster on the B60 and 8 to 11 % on the
B390 where measured again.

DSpark at one draft a round. The fifth prompt parts at its fifth token on several variants (the lossless file on the
B390 too): two tokens there are within f16's rounding of each other, and the lossless file in float32 on the CPU keeps
all 32. Every GGUF file's numbers: [Inkling-2-Mini GGUF](#inkling-2-mini-gguf).

**Long contexts.** Each context filled with a prompt of that length, then 64 tokens decoded without a drafter
(measured before the decode fixes †):

| Device, file | Context | KV cache | Prefill | Decode |
|---|---|---|---|---|
| Arc Pro B60, UD-Q8_K_XL | 32,768 | `i8` | 732 tok/s | 25.0 tok/s |
| | 65,536 | `i8` | 673 tok/s | 22.1 tok/s |
| | 98,304 | `turbo4` | 606 tok/s | 17.1 tok/s |
| | 131,072 | `turbo3` | 557 tok/s | 16.0 tok/s |
| | 196,608 | `turbo3` | 479 tok/s | 13.1 tok/s |
| Arc Pro B60, UD-Q4_K_M | 32,768 | `i8` | 716 tok/s | 28.5 tok/s |
| | 131,072 | f16 | 569 tok/s | 19.0 tok/s |
| | 262,144 | `i8` | 418 tok/s | 14.0 tok/s |
| | 524,288 | `turbo4` | 280 tok/s | 6.5 tok/s |
| | 1,048,576 | `turbo3` | 169 tok/s | 4.0 tok/s |
| Arc B390, UD-Q8_K_XL | 131,072 | `i8` | 266 tok/s | 8.9 tok/s |
| | 262,144 | `i8` | 217 tok/s | 6.4 tok/s |
| | 524,288 | `turbo3` | 154 tok/s | 3.3 tok/s |
| Arc B390, UD-Q4_K_M | 131,072 | `i8` | 249 tok/s | 10.7 tok/s |
| | 524,288 | `i8` | 151 tok/s | 4.0 tok/s |
| | 524,288 | `turbo4` | 152 tok/s | 4.5 tok/s |
| | 1,048,576 | `turbo3` | 98 tok/s | 1.9 tok/s |

On the B60 the lossless file runs out of device memory at 262,144 tokens in `turbo3`. On the B390 the GPU's memory is
the system's (30.3 GiB): the most in use during a run, the system's own included, was 29.6 GiB for the lossless file at
262,144 tokens in `i8` and 28.4 at 524,288 in `turbo3`, 29.5 for the balanced one at 524,288 in `i8` and 27.9 at
1,048,576 in `turbo3`; with DSpark, 28.1 for the lossless file at 131,072 and 26.7 for the balanced one at 262,144 (both
`i8`).

DSpark at length (one draft a round, `i8`; before the decode fixes †): at 32,768 tokens on the B60 the lossless
file decodes at 30.0 tok/s with it (25.0 without) and the balanced one at 33.3 (28.5); at 131,072 the balanced one at
18.4 (19.8) and at 262,144 at 11.4 (14.0). Measured again on the balanced file with the decode fixes and a verify's
rows sharing their reads of the cache: at 32,768 tokens 38.7 tok/s with it (35.6 without), at 126,000 24.3 (28.4). On the B390 the lossless file decodes at 8.5 tok/s at 131,072 (8.9 without), the balanced one at 5.8 at 262,144.
Each row of a verify, and the drafter's block, reads the whole cache: between 32,768 and 131,072 tokens the drafter
turns from a gain into a loss. Prefill is the same with it.

Checked against transformers' `Inkling2Loop` in fp32: on a tiny checkpoint (cosine 0.999996 or better at f16, greedy
tokens equal, on cpu-ref and the GPU), and with the released weights through the lossless GGUF (cosine 1 and 32 of
32 greedy tokens on all six prompts on cpu-ref in f32). The drafter against a float64 port of its math
([DSpark](#dspark-inkling-2s-drafter)).

### ZAYA1.5-8B-Diffusion

Self-speculative diffusion mixture-of-experts model from Zyphra (`Zyphra/ZAYA1.5-8B-Diffusion`, Apache-2.0): 8.8B total
parameters (1.3B active) plus 0.67B built-in Markov draft heads (19.02 GB in BF16, packs to 6.42 GB in q4). Uses
Compressed Convolutional Attention (CCA), 16 routed experts + shared expert, and the `zaya` hybrid thinking /
`<zyphra_tool_call>` chat dialect. Runs standard autoregressive decode or lossless single-forward diffusion
(`--spec single_forward` / `--spec diffusion`, verifying 8 tokens and drafting a 16-mask canvas in one joint 24-row
forward pass — greedy output is identical to AR).

**Reference (original BF16 checkpoint, AR):**
```bash
xpu-serve serve -hf Zyphra/ZAYA1.5-8B-Diffusion --device GPU
```

**Optimized (q4 pack, single-forward diffusion):**
```bash
xpu-serve convert -hf Zyphra/ZAYA1.5-8B-Diffusion --out ~/models/zaya15-8b-q4 --quant q4
xpu-serve serve ~/models/zaya15-8b-q4 --device GPU --spec single_forward
```

Measured on an Intel Arc Pro B60 (24 GB) and an Intel Arc B390 (integrated GPU), greedy (`temperature=0`):

| Device, weights | GPU memory | Prefill | Decode (AR) | Single-forward (`--spec single_forward`) | Acceptance (`tok/pass`) |
|---|---|---|---|---|---|
| Arc Pro B60, original BF16 | 16.8 GiB | — | 88.5 tok/s | — | — |
| Arc Pro B60, q4 pack (mixed) | 5.6 GiB | 722–1,001 tok/s | 106–118 tok/s | 95.7 tok/s | 3.03 |
| Arc Pro B60, q4 pack (code) | 5.6 GiB | — | 106–118 tok/s | 128.3 tok/s | 4.26 (`0.48 ms/draft`) |
| Arc Pro B60, q4 pack (tool calling + thinking) | 5.6 GiB | — | 106–118 tok/s | 137.3 tok/s | 4.24 |
| Arc B390, q4 pack (code) | 5.6 GiB | — | 61.6 tok/s | 93.6 tok/s | 6.33 (1.52× AR) |
| Arc B390, q4 pack (SQL) | 5.6 GiB | — | 58.5 tok/s | 64.5 tok/s | 4.31 (1.10× AR) |
| Arc B390, q4 pack (aggregate, 4 prompts) | 5.6 GiB | — | 58.2 tok/s | 48.6 tok/s | 3.19 (0.84× AR) |

- Single-forward diffusion is a win on structured output (code, SQL, tool calling, reasoning) where acceptance exceeds
  ~3.9 tokens/pass; on open-ended prose, plain AR (`--spec off`, the default) is faster because a 24-row joint pass
  activates more of the 16 MoE experts per step.
- Parity verified against Hugging Face fp32 on a tiny checkpoint (cpu-ref and SYCL Arc Pro B60): cosine `1.000000`,
  max `|diff| 7.45e-7`, 32/32 greedy exact; single-forward canvas hidden states & Markov drafts exact to `1e-4`, and
  100% token-for-token AR == single-forward greedy match on cpu-ref and SYCL f32/f16.

### Nanbeige4.3-3B

Looped Llama-family chat model (`Nanbeige/Nanbeige4.3-3B`, `model_type: "nanbeige"`): 22 physical transformer layers
executed twice (`num_loops = 2`, 44 independent KV cache slots) with an inter-loop `model.norm`, `head_dim = 128`,
GQA 48/8, RoPE `theta = 120M`, `vocab_size = 166,144`, `Metaspace` `prepend_scheme = "first"`, and `qwen3_5` thinking
(`<think>...</think>`) + XML tool-call parsing (`reasoning_content` and `content` separated on `/v1/chat/completions`).

**Reference (original BF16 checkpoint):**
```bash
xpu-serve serve -hf Nanbeige/Nanbeige4.3-3B --device GPU
```

**Optimized (q4 pack):**
```bash
xpu-serve convert -hf Nanbeige/Nanbeige4.3-3B --out ~/models/nanbeige43-3b-q4 --quant q4 --method rtn
xpu-serve serve ~/models/nanbeige43-3b-q4 --device GPU
```

Measured on an Intel Arc Pro B60 (24 GB):

| Weights | Disk size | GPU memory | Prefill | Decode |
|---|---|---|---|---|
| Original BF16 | 8.34 GB | 7.8 GiB | 576.5 tok/s | 23.3 tok/s (317 GB/s across 2 loops) |
| q4 pack (`rtn`) | 2.83 GB | 2.6 GiB | 730.6 tok/s | 73.6 tok/s |

- Because each decode token traverses all 22 physical layers twice (44 effective layers), BF16 decode reads ~13.6 GB
  per token (`23.3 tok/s`); packing to q4 triples decode speed to `73.6 tok/s` while cutting VRAM to `2.6 GiB`.

## GGUF imports

### Importing a GGUF file

A GGUF file (llama.cpp's format) is imported into a pack in a few seconds. Each quantized tensor stays exactly as
the file stores it (nothing is decoded or quantized again), so the model has the file's weights and takes the file's
size in GPU memory. The pack is then served like any model, with the same `--spec` and `--kv-dtype` options.

`-hf <org/name:QUANT>` names a file of a repository by its quantization (`Q4_K_M` when none is given): it is downloaded
into the Hugging Face cache, imported once into a pack in xpu-serve's cache (`~/.cache/xpu-serve/packs`, or
`XS_CACHE_DIR`) and run from there, so it takes the file's size twice on disk. A Qwen3.5-family file that comes without
its MTP head gets the one its repository publishes apart (`MTP/mtp-*.gguf`), so `--spec mtp` works on it.

```bash
xpu-serve serve -hf unsloth/Qwen3.5-4B-GGUF:Q4_K_M --device GPU
xpu-serve convert -hf unsloth/Qwen3.5-4B-GGUF:Q4_K_M <pack-dir>       # the pack in a directory of your choice
```

A file on disk is served by its path, imported the same way into xpu-serve's cache (again when the file changes); a
file split into parts by its first part. The files beside it are read as its repository: the MTP head, drafter or
vision tower `-hf` would take comes from there, or from the file `--mtp` or `--mmproj` names. `convert` writes the
pack into a directory of your choice:

```bash
xpu-serve serve <file.gguf> --device GPU
xpu-serve serve <file-00001-of-00003.gguf> --device GPU        # a file split into parts
xpu-serve serve <file.gguf> --device GPU --mtp <mtp.gguf>      # a Qwen3.5-family file without its MTP head
xpu-serve convert <file.gguf> <pack-dir> [--mtp <mtp.gguf>] [--mmproj <mmproj.gguf>]
```

What is supported, and what a pack takes from the file: [README, From a GGUF file](README.md#from-a-gguf-file).
**[docs/gguf_models.md](docs/gguf_models.md) has every file's numbers**, what each file holds, the checks behind them
and the kernel rates; the sections below carry a few of them. Measured with every file of
[unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) (22) and
[unsloth/gemma-4-E2B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF) (21, and its drafter files), and the
20 files of [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) that fit the card. "Same as
f16" is how many of 300 MMLU-Pro questions get the answer the original checkpoint gives at f16.

What the measurements say:

- **Memory is the file's.** A Qwen file takes its size on the GPU (2.74 GB is 2.55 GiB); a Gemma 4 E2B file under
  half of it, because its per-layer embedding table is read on the host.
- **The import is exact.** Both BF16 files give the original checkpoint's answer on all 300 questions.
- **The kernels keep the file's values.** Read by the block kernels or decoded to f16 on upload
  (`--backend-opt block=f16`), a file gives the same answer on 298 to 300 of 300.
- **Accuracy follows the bits**, and is the file's: from 5 bits up a file answers like the original on about 9
  questions in 10, the 4-bit K-quants on about 4 in 5 (Qwen3.8-27B's on 9 in 10), the 2-bit files on fewer than half
  (Qwen3.8-27B's on about 3 in 5).
- **Speed.** Files decode at 1.3 to 2.3 times f16's speed. No format is bound by memory at these sizes, so a smaller
  file is not a faster one; the IQ4 formats are the slowest per weight.
- **Drafters.** A verify of several rows over a block format runs on the matrix engines (from 2 rows), so MTP pays
  over any file: 1.65 to 2.8 times on Qwen3.8-27B's, with the greedy text unchanged.
- **Tool calls and chat templates.** A pack renders the GGUF's own template. On the 23 tool-calling cases of
  `tests/e2e/tool_calls.py` (one turn and several, graded by a stronger model against `tool_calls_rubric.md`), the
  original checkpoint, its BF16 GGUF and its Q4_K_M GGUF score alike: Qwen3.5-4B 23 of 23 well-formed and right,
  Gemma 4 E2B 23 well-formed and 22 right, and the BF16 GGUF makes the original's calls in every case.

The decision models' files are in their own sections: [Clef-Flash](#clef-flash), [Clef](#clef), [Laya](#laya),
[Julia-1](#julia-1).

### Qwen3.5-4B GGUF

[unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF), all 22 files (2 to 16 bits a weight).
`-hf` (or the file served by its path, with the projector beside it) imports the repository's vision tower
(`mmproj-BF16.gguf`) with the model: images in, the tower's rows at cosine 0.99999 against the checkpoint's.

Reference (the BF16 file is the original checkpoint):

```bash
xpu-serve serve -hf unsloth/Qwen3.5-4B-GGUF:BF16 --device GPU
```

Optimized:

```bash
xpu-serve serve -hf unsloth/Qwen3.5-4B-GGUF:Q4_K_M --device GPU --kv-dtype i8
```

- Less VRAM: a smaller file, and `--kv-dtype i8:turbo4`, then `turbo4`, `turbo3` and `turbo2`
  ([KV cache formats](#kv-cache-formats)).
- These files hold no MTP head and the repository publishes none (`-hf` says so when it imports one), so
  `--spec mtp` needs the original checkpoint or a pack of it ([Qwen3.5-4B](#qwen35-4b)).
- A file is usually a mix of formats: `Q4_K_M` of Qwen3.5-4B is 57 % Q4_K, 24 % Q6_K and 18 % Q5_K, and a
  "dynamic" (`UD-`) file mixes up to fifteen.

Measured (decode 58 to 99 tok/s over all its files):

| Variant | File | GPU memory | Decode | Same as f16 |
|---|---|---|---|---|
| BF16 | 8.42 GB | 7.83 GiB | 43 tok/s | 300 |
| Q8_0 | 4.48 GB | 4.16 GiB | 74 tok/s | 294 |
| Q6_K | 3.53 GB | 3.27 GiB | 81 tok/s | 269 |
| Q5_K_M | 3.14 GB | 2.92 GiB | 84 tok/s | 271 |
| Q4_K_M | 2.74 GB | 2.54 GiB | 90 tok/s | 251 |
| Q4_0 | 2.58 GB | 2.39 GiB | 99 tok/s | 227 |
| Q3_K_M | 2.29 GB | 2.12 GiB | 90 tok/s | 198 |
| UD-IQ2_M | 1.76 GB | 1.63 GiB | 85 tok/s | 90 |
| *original, f16* | | 7.83 GiB | 44 tok/s | 300 |
| *our q4 pack* | | 2.49 GiB | 109 tok/s | 194 |

### Gemma 4 E2B GGUF

[unsloth/gemma-4-E2B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF), all 21 files, and its drafter
files (`MTP/mtp-*.gguf`, the assistant). Images through the repository's vision tower file (`mmproj-BF16.gguf`,
which `-hf` takes along; its audio tower is left out): Q4_K_M with it described a test picture as "a red circle on the
left and a blue square on the right". Gemma 4 E4B's files import the same way.

Reference (the BF16 file is the original checkpoint's text model):

```bash
xpu-serve serve -hf unsloth/gemma-4-E2B-it-GGUF:BF16 --device GPU
```

Optimized, with its drafter (`-hfd` of the repository takes its `MTP/mtp-*.gguf` file, Q8_0 by default, imported
as a drafter pack):

```bash
xpu-serve serve -hf unsloth/gemma-4-E2B-it-GGUF:Q4_K_M --device GPU --kv-dtype i8 \
    --spec mtp -hfd unsloth/gemma-4-E2B-it-GGUF
```

- Less VRAM: a smaller file, and `--kv-dtype i8:turbo4`, then `turbo4`, `turbo3` and `turbo2`
  ([KV cache formats](#kv-cache-formats)).
- The imported assistant scores the whole vocabulary, as llama.cpp does (the file has no centroid head), so its
  drafts can differ from the original assistant's; the output is the model's either way.

Measured:

| Variant | File | GPU memory | Decode | Same as f16 |
|---|---|---|---|---|
| BF16 | 9.31 GB | 4.25 GiB | 61 tok/s | 300 |
| Q8_0 | 5.05 GB | 2.29 GiB | 91 tok/s | 292 |
| Q6_K | 4.50 GB | 1.79 GiB | 109 tok/s | 276 |
| Q5_K_M | 3.36 GB | 1.54 GiB | 110 tok/s | 261 |
| Q4_K_M | 3.11 GB | 1.31 GiB | 120 tok/s | 237 |
| Q4_0 | 3.04 GB | 1.25 GiB | 127 tok/s | 195 |
| Q3_K_M | 2.54 GB | 1.06 GiB | 116 tok/s | 199 |
| UD-IQ2_M | 2.29 GB | 0.83 GiB | 114 tok/s | 122 |
| *original, f16* | | 4.25 GiB | 61 tok/s | 300 |
| *our q4 pack* | | 1.43 GiB | 121 tok/s | 227 |

With the drafter from its `MTP/` files the text is the same, at 230 to 270 tok/s on the Q4_0 file (125 without) and
200 to 235 on Q4_K_M (117), from session to session.

### Gemma 4 26B-A4B GGUF

[unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF): a `gemma4` file with
experts (the router and its scales, the gate and up banks fused, full-attention layers taking their keys as values),
imported as the checkpoint's layout; with `-hf` the repository's vision tower file (`mmproj-BF16.gguf`) comes along,
so images work.

```bash
xpu-serve serve -hf unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_M --device GPU --kv-dtype i8
```

Measured on the Arc Pro B60 (UD-Q4_K_M, 17.1 GB of weights and 1.1 GB of tower): decode 62.4 tok/s after a
4,096-token prompt, prefill 2,340 tok/s. Against Hugging Face fp32 of the original: six text prompts at logit cosine
0.9967 to 0.99999; four image prompts at 0.9990 to 0.9997, the tower's soft tokens at 0.99976 or more, the greedy
answer equal on three of four.

With its assistant (`--spec mtp --spec-k 2 -hfd google/gemma-4-26B-A4B-it-assistant`), describing eight photos in
256 tokens: 63 to 66 → 84 to 102 tok/s, 2.47 tokens a round (2.63 over a 6,741-token text prompt).

### Gemma 4 31B GGUF

[unsloth/gemma-4-31B-it-GGUF](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF): a dense `gemma4` file, its
full-attention layers taking their keys as values; with `-hf` the vision tower's file (`mmproj-BF16.gguf`, 1.1 GiB)
comes along. What fits a 24 GB card (22.7 GiB):

| File | Weights in use, with the tower | Context that fits | Decode | Prefill (4k tokens) |
|---|---|---|---|---|
| Q4_K_M (17.1 GiB) | 18.9 GiB | 65,536 tokens with `--kv-dtype i8`, 22,528 at f16 | 15.7 tok/s | 678 tok/s |
| Q5_K_M (20.2 GiB) | 22.0 GiB | none; 32,768 with `--no-vision --kv-dtype i8` | 13.7 tok/s | 677 tok/s |
| Q6_K and larger | | does not fit | | |

With the sliding layers keeping their window alone (`--sliding-kv window`, the default); keeping every key, Q4_K_M
fits 8,192 tokens with an i8 cache. A 32,768-token prompt with Q4_K_M: 512 tok/s, then 12.5 tok/s.

The Q4_K_S, Q4_1 and UD-Q4_K_XL files (16.2 to 17.8 GiB) are of Q4_K_M's size; they were not measured here.

```bash
xpu-serve serve -hf unsloth/gemma-4-31B-it-GGUF:Q4_K_M --device GPU --kv-dtype i8 --ctx 65536
```

Against Hugging Face fp32 of the original: Q4_K_M at logit cosine 0.947 to 0.9994 on six text prompts and 0.987 to
0.992 on four image prompts, the greedy answer equal on all four; Q5_K_M at 0.990 to 0.9998 on the text prompts.

With its assistant, from the repository's drafter file (`MTP/mtp-gemma-4-31B-it-Q8_0.gguf`, which `-hfd` imports), k =
2: 16.4 → 29 to 36 tok/s over eight photos, 2.48 tokens a round (2.77 over a 6,741-token text prompt). Q4_K_M with the
tower and the assistant leaves room for 49,152 tokens with `--kv-dtype i8`.

```bash
xpu-serve serve -hf unsloth/gemma-4-31B-it-GGUF:Q4_K_M --device GPU --kv-dtype i8 --ctx 40960 \
    --spec mtp --spec-k 2 -hfd unsloth/gemma-4-31B-it-GGUF
```

### Gemma 4 12B GGUF

[unsloth/gemma-4-12b-it-GGUF](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF): the text model as a `gemma4`
file; its `mmproj` file holds both embedders without a tower (projector types `gemma4uv` and `gemma4ua`), so `-hf`
brings images and audio. Q8_0 (11.8 GiB) and Q4_K_M were measured; the BF16 file (22.2 GiB) leaves no room for the
cache.

```bash
xpu-serve serve -hf unsloth/gemma-4-12b-it-GGUF:Q4_K_M --device GPU --kv-dtype i8
```

| File | Decode | Prefill (4k tokens) | Text vs HF fp32 | Images vs HF fp32 |
|---|---|---|---|---|
| Q8_0 | 26.5 tok/s | 1,670 tok/s | cosine 0.9988 to 0.99999 | |
| Q4_K_M | 35.1 tok/s | 1,690 tok/s | 0.977 to 0.9995 | 0.989 to 0.995, greedy equal on three of four |

With Q4_K_M and its projector the server described a test picture as "a red circle on the left and a blue square on
the right". With the repository's drafter file (`-hfd unsloth/gemma-4-12b-it-GGUF`, its Q8_0 `MTP/` file), k = 2:
Q4_K_M 37 → 70 to 81 tok/s over eight photos, 2.55 tokens a round.

### Qwen3.8-27B GGUF

[unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF): the 20 files that fit a 24 GB card (1.8
to 6.8 bits a weight, 6 to 23 GB). The original does not fit one card, so a file is the closest to the reference
that does: the larger the file, the closer. `-hf` imports the repository's vision tower (`mmproj-BF16.gguf`, 879 MiB
on the device) with the file: on the Q4_0 file it described a test picture right ("a red circle and a blue square"),
an image encoded in 111 ms; `--no-vision` leaves the tower off.

The Q8_0 file (30 GB) on two Arc Pro B60s (`--devices GPU.0,GPU.1`, the pipeline split) since the kernels adopted from
Xenithium (docs/decisions/0047): prefill 833 / 1,000 / 932 tok/s at prompts of 512 / 2,048 / 16,384 tokens (before
758 / 886 / 769), decode 13.9 / 13.8 / 13.4 tok/s (13.6 / 13.5 / 12.6); 14.0 / 14.0 / 13.6 tok/s since the hand-over
between the cards goes through pinned host memory (round 2); 14.3 / 14.3 / 13.9 since its Q8_0 head's argmax runs in
two stages over a q4 copy (round 2).

Closest to the reference on one card:

```bash
xpu-serve serve -hf unsloth/Qwen3.8-27B-GGUF:UD-Q6_K_M --device GPU
```

Optimized (the fastest file with its MTP head):

```bash
xpu-serve serve -hf unsloth/Qwen3.8-27B-GGUF:Q4_0 --device GPU --spec mtp --spec-k 4 --kv-dtype i8
```

The smallest files come without the MTP head; `-hf` takes it from the head's own file (`MTP/mtp-*.gguf`), and the
pack is the one a file with the head gives:

```bash
xpu-serve serve -hf unsloth/Qwen3.8-27B-GGUF:UD-IQ2_XXS --device GPU --spec mtp
```

From files on disk, `serve <file.gguf>` does the same with the `MTP/mtp-*.gguf` file beside it, or the one
`--mtp <mtp-file.gguf>` names.

- Less VRAM: a smaller file, and `--kv-dtype i8:turbo4`, then `turbo4`, `turbo3` and `turbo2`
  ([KV cache formats](#kv-cache-formats)).
- Long contexts (`--ctx N`): an f16 cache fits 64k tokens beside this file on a 24 GB card, `--kv-dtype i8` 128k, and
  `--kv-dtype turbo4` the model's whole 262,144
  ([measured on this pack](#measured-on-qwen38-27b-a-gguf-pack)):

```bash
xpu-serve serve -hf unsloth/Qwen3.8-27B-GGUF:Q4_0 --device GPU --spec mtp --spec-k 4 --ctx 262144 --kv-dtype turbo4
```

Measured. "Same as the reference" counts the answers the original gives in float32 on the CPU (190 of 300 of them
right). MTP is greedy decode over six chat prompts with the file's MTP head at the best of 1 to 5 drafts a round.
Over all its files: 15 to 21 tok/s decode, 25 to 47 with MTP.

| Variant | File | GPU memory | Decode | With MTP | Same as the reference | MMLU-Pro right (300) |
|---|---|---|---|---|---|---|
| UD-Q6_K_M | 23.09 GB | 21.16 GiB | 16 tok/s | 33 tok/s | 293 | 193 |
| UD-Q5_K_XL | 20.98 GB | 19.20 GiB | 17 tok/s | 33 tok/s | 288 | 193 |
| UD-Q4_K_XL | 17.66 GB | 16.11 GiB | 16 tok/s | 38 tok/s | 280 | 187 |
| Q4_0 | 16.06 GB | 14.65 GiB | 21 tok/s | 47 tok/s | 251 | 180 |
| UD-IQ4_XS | 14.35 GB | 13.03 GiB | 15 tok/s | 41 tok/s | 259 | 187 |
| UD-IQ3_XXS | 10.93 GB | 9.84 GiB | 18 tok/s | 37 tok/s | 236 | 182 |
| UD-Q2_K_XL | 9.95 GB | 8.93 GiB | 18 tok/s | 39 tok/s | 219 | 171 |
| UD-IQ2_XXS (head from its own file) | 7.21 GB | 6.70 GiB | 17 tok/s | 32 tok/s | 174 | 154 |
| *our q4 pack* | | 16.21 GiB | 22 tok/s | 51 tok/s | 245 | 185 |

On an Arc B390 the Q4_0 file decodes at 6.4 tok/s and at 17.4 with MTP (k = 6, 2.7 times; 17.2 at k = 5): a verify
of up to 8 rows costs about one decode step there.

On two cards, files larger than one holds: the Q8_0 file (29.05 GB; a 30 GB pack with the vision tower) with its
layers split across both B60s (docs/decisions/0046):

```bash
xpu-serve serve -hf unsloth/Qwen3.8-27B-GGUF:Q8_0 --devices GPU.0,GPU.1
```

Measured with layers 0-49 on GPU.0 and 50-63 and the head on GPU.1 (`--split-layers 50`, `--no-vision`, `--ctx 8192`:
20.6 and 6.7 GiB of weights), greedy: decode 13.6 tok/s (a prompt of 512 tokens and six chat prompts alike), the
prompt of 512 tokens at 759 tok/s. With the file's MTP head (`--spec mtp`, 3 drafts a round; `--split-layers 42`:
the head and the MTP head on GPU.0, 18.8 and 8.3 GiB of weights): 32.5 tok/s over the six chat prompts, 2.82 tokens a
verify.

### Ornith-1.5-35B-A3B GGUF

[ornith-ai/Ornith-1.5-35B-A3B-GGUF](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF) (`qwen35moe`): five
files, each with the MTP head inside. Only Q4_K_M (21.7 GB) fits a 24 GB card; Q5_K_M (25.3 GB), Q6_K, Q8_0 and BF16
hold more weights than the card has memory. The mmproj file (the vision tower) is not read.

Closest to the reference on one card, and with its whole context (`turbo4` cache):

```bash
xpu-serve serve -hf ornith-ai/Ornith-1.5-35B-A3B-GGUF:Q4_K_M --device GPU --spec mtp --spec-k 2 \
    --ctx 262144 --kv-dtype turbo4
```

- Its MTP head drafts as well as the DFlash drafter over this file (71 tok/s either way on the B60; the command above,
  with its `turbo4` cache, 75 tok/s in a later run), so no second download is needed. The DFlash drafter:
  `--spec dflash -hfd ornith-ai/Ornith-1.5-35B-A3B-DFlash --spec-k 3`.
- With a drafter the greedy text can part from plain decoding where two tokens are close: a verify of several tokens
  reads the activations in f16 (the matrix-engine GEMV over block formats), a single-token step in f32. With
  `--backend-opt gemv=vector` the two agree token for token (checked on both GPUs).
- Q4_K_M here is Q4_K for 82 % of the weights and Q6_K for 18 % (half the layers' down-projection expert banks, the
  output head, part of the attention), imported byte for byte: GPU memory is the file's size.

Measured, thinking off, six chat prompts of 256 greedy tokens (drafters at their best `--spec-k`):

| | GPU memory | Decode | With MTP | With the DFlash drafter | Prefill (1k / 4k tokens) |
|---|---|---|---|---|---|
| Arc Pro B60 | 19.7 GiB | 55 tok/s | 71 tok/s (k = 2) | 71 tok/s (k = 3) | 1,211 / 1,321 tok/s |
| Arc B390 | 19.7 GiB | 34 tok/s | 51 tok/s (k = 3) | 47 tok/s (k = 3) | 603 / 675 tok/s |

Accuracy: in [Ornith-1.5-35B-A3B](#ornith-15-35b-a3b), beside the packs (this file keeps 213 of the original's 300
answers, the q4 pack 163).

**Long contexts.** The KV cache of the model's ten full-attention layers takes 20,480 bytes a token at f16, 10,400 in
`i8` and 5,280 in `turbo4` (the other thirty layers keep a fixed-size state). On one Arc Pro B60, each context filled
with a prompt of that length and then 64 tokens decoded (no drafter):

| `--kv-dtype` | 32k | 64k | 128k | 256k (262,144, the model's whole context) |
|---|---|---|---|---|
| f16 | 21.6 GiB, 1,063 / 40.9 | 22.2 GiB, 871 / 34.7 | 23.5 GiB, 589 / 26.1 | out of device memory |
| `i8` | 21.4 GiB, 1,078 / 43.2 | 21.8 GiB, 873 / 35.7 | 22.5 GiB, 584 / 27.0 | 23.9 GiB, 321 / 2.3 (the card is full) |
| `turbo4` | 21.2 GiB, 898 / 40.3 | 21.5 GiB, 744 / 32.0 | 21.9 GiB, 532 / 24.3 | **22.8 GiB, 342 / 16.7** |

Each cell: peak GPU memory, then prefill and decode in tok/s. With `turbo4` the whole 262,144-token context fits a
24 GB card with about 1.2 GiB to spare (its prefill takes 12.8 minutes); an `i8` cache of that length fills the card,
and decode slows to a crawl. With the MTP head (`--spec mtp --spec-k 2`, the command above) in `turbo4`:
22.6 GiB and decode 29.4 tok/s at 128k, 23.5 GiB and 17.5 tok/s at 256k (2.86 tokens a round; at that length each
round's attention over the whole cache is most of its cost).

On the Arc B390 (its memory is the system's: 30 GB in the machine measured), `turbo4` also takes the whole context:
prefill 526, 271 and 150 tok/s and decode 26.4, 16.7 and 11.4 tok/s at 32k, 128k and 256k (that prefill takes 29
minutes).

### Inkling-2-Mini GGUF

[unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (`inkling2_loop`): all ten files of
the model (UD-IQ1_S to UD-Q8_K_XL, 7.8 to 22.9 GB) and the drafter's (`dspark-Inkling-2-Mini-Q8_0.gguf`, 500 MB).
`-hf` fetches the drafter's file with the model's and imports both into one pack, so `--spec dspark` works on every
file. The 4-bit and larger files keep the release's NVFP4 expert banks of 20 layers as they are (77 % of the weights)
and differ in the rest; the smaller ones quantize more of the banks further (NVFP4 is 57 % of UD-Q3_K_XL, 1 % of
UD-IQ1_S). `-hf` also fetches the vision tower's file (`mmproj-BF16.gguf`), so images
work from every file. Since 2026-11-23 the repository's files are in mainline llama.cpp's layout (`inkling2_loop`, as
[AtomicChat's](#inkling-2-mini-uncensored-gguf) are: the same tensors, byte for byte, under other names) and its
drafter in mainline's format (its head folded through the output layer; [DSpark](#dspark-inkling-2s-drafter)). The
earlier files, in Unsloth's layout (`inkling2`), are in `Old_Support/` as `.gguf_file` (the drafter also as
`dspark-Inkling-2-Mini-Q8_0_Old.gguf`) and import too, but not through `-hf`: downloaded and renamed to `.gguf`,
`serve <file.gguf> --mtp <drafter.gguf> --mmproj <mmproj.gguf>` (or `convert` with the same), with either drafter.
The two layouts of a file are the same model: every file measured again from the repository's new layout gave the
perplexity below within 0.13 % (f16's rounding) and the speeds below.

Closest to the reference, on either device (the release's own values; on a 24 GB card text only, with the drafter
28,672 tokens of context, 63,488 without; [what fits](#inkling-2-mini)):

```bash
xpu-serve serve -hf unsloth/Inkling-2-Mini-GGUF:UD-Q8_K_XL --device GPU --spec dspark --spec-k 1 --kv-dtype i8 \
    --ctx 28672 --no-vision
```

Balanced (perplexity +0.29 %, two thirds of the memory; long contexts in [Inkling-2-Mini](#inkling-2-mini)):

```bash
xpu-serve serve -hf unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M --device GPU --spec dspark --spec-k 1 --kv-dtype i8
```

Measured: perplexity over 4,096 positions of wikitext-2 as for [Inkling-2-Mini](#inkling-2-mini), the logits against
Hugging Face fp32 (the lowest and mean cosine of six prompts; greedy tokens kept of 6 x 32), and greedy decode over
six chat prompts without and with the drafter (k = 1, the best of 1 to 3 on every file):

| Variant | File | GPU memory | Perplexity | Logits cosine | Greedy kept (192) | B60 decode | With DSpark | B390 decode | With DSpark |
|---|---|---|---|---|---|---|---|---|---|
| UD-Q8_K_XL | 22.9 GB | 21.27 GiB | 8.108 | 0.9999 / 1.0000 | 192 | 35.5 tok/s | 39.3 tok/s | 16.3 tok/s | 18.1 tok/s |
| UD-Q4_K_XL | 17.6 GB | 16.34 GiB | 8.129 (+0.27 %) | 0.9994 / 0.9999 | 163 | 43.1 | 47.3 | 20.7 † | 23.4 † |
| UD-Q4_K_M | 16.6 GB | 15.39 GiB | 8.131 (+0.29 %) | 0.9995 / 0.9999 | 185 | 43.2 | 47.1 | 23.1 | 24.9 |
| UD-IQ4_XS | 15.7 GB | 14.57 GiB | 8.136 (+0.34 %) | 0.9997 / 0.9999 | 163 | 43.3 | 46.2 | 21.6 † | 24.5 † |
| UD-Q3_K_XL | 13.6 GB | 12.62 GiB | 8.176 (+0.84 %) | 0.9908 / 0.9964 | 131 | 43.1 | 45.4 | 22.4 † | 25.3 † |
| UD-IQ3_XXS | 11.7 GB | 10.78 GiB | 8.306 (+2.44 %) | 0.9937 / 0.9965 | 128 | 43.5 | 45.8 | 23.6 † | 26.3 † |
| UD-Q2_K_XL | 9.14 GB | 8.43 GiB | 8.551 (+5.47 %) | 0.9766 / 0.9879 | 98 | 45.4 | 48.4 | 24.9 † | 28.6 † |
| UD-IQ2_XXS | 8.49 GB | 7.82 GiB | 8.724 (+7.60 %) | 0.9636 / 0.9851 | 100 | 44.8 | 48.8 | 25.6 † | 29.3 † |
| UD-IQ1_M | 8.02 GB | 7.39 GiB | 8.799 (+8.53 %) | 0.9952 / 0.9973 | 139 | 44.9 | 48.1 | 26.0 † | 29.9 † |
| UD-IQ1_S | 7.76 GB | 7.15 GiB | 8.862 (+9.31 %) | 0.9815 / 0.9882 | 48 | 45.6 | 48.8 | 26.1 † | 30.4 † |
| *our q4 pack* | | 15.44 GiB | 8.240 (+1.63 %) | 0.9981 / 0.9991 | 147 | 51.9 | 57.7 | 24.1 † | 26.7 † |

† Measured before the decode fixes of [Inkling-2-Mini](#inkling-2-mini), which made the files measured again 8 to 11 %
faster on the B390. The B60's columns are the files of the repository's new layout, with its new drafter.

Prefill of 512 tokens: 568 to 596 tok/s on the B60 and 215 to 232 on the B390 for every file (UD-Q8_K_XL: 590 on the
B60 and 216 on the B390, its four layers of bf16 experts read by the grouped GEMM). Perplexity is the sharper
measure: six prompts decide little between files whose cosine is 0.999 or better, and greedy tokens part at the first
near tie. Between the 4-bit files the differences (0.07 %) are within what f16 rounding moves (the attention kernels'
order alone moved the lossless file's by 0.1 %); an `i8` KV cache moves each file's by 0.3 % or less.

- **Speed.** A decode step is bound by the device, not by its launches: on the B60 two thirds of it reads the
  weights a token goes through, the rest is some 3,400 small kernels of 1 to 3 us
  ([docs/decisions/0026](docs/decisions/0026-inkling2.md)). So a smaller file is faster by less than its size: 35.5
  tok/s for UD-Q8_K_XL, 43.2 for UD-Q4_K_M, 45.6 for UD-IQ1_S at a third of the lossless file's size. On the B390,
  whose memory is slower, size counts for more.
- **Memory is the file's**, the drafter's (0.45 GiB) and the vision tower's when they are loaded; the contexts each
  file takes are in [Inkling-2-Mini](#inkling-2-mini).

### Inkling-2-Mini Uncensored GGUF

[AtomicChat/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF)
(`inkling2_loop`, mainline llama.cpp's layout; Apache 2.0): Inkling-2-Mini with a rank-1 edit that removes each
layer's refusal direction (attention outputs, routed experts and the embedding), merged into the weights, so it
answers requests the original refuses. Three files (AD-Q4_K 16.5 GB, AD-IQ3_S 13.3 GB, AD-IQ2_M 8.67 GB), the
drafter's (`dspark-Inkling-2-Mini-Q8_0.gguf`, in mainline llama.cpp's format) and the vision tower's, which `-hf`
fetches with any of them: images and `--spec dspark` work. Its adapter file (`Inkling-2-Mini-Uncensored-LoRA.gguf`,
44 MB: the same edit for any GGUF of the model) applies with `--lora`, each change added where the model reads the
weight it changes, which stays as the file stores it: Unsloth's files then keep their NVFP4 experts.

Arc Pro B60:

```bash
xpu-serve serve -hf AtomicChat/Inkling-2-Mini-Uncensored-GGUF:Q4_K --device GPU --spec dspark --spec-k 1 \
    --ctx 131072                                                                     # closest to the model
xpu-serve serve -hf AtomicChat/Inkling-2-Mini-Uncensored-GGUF:IQ2_M --device GPU --spec dspark --spec-k 1 \
    --kv-dtype i8                                                                    # smallest
```

Measured on the Arc Pro B60: perplexity over 4,096 positions of wikitext-2 as for [Inkling-2-Mini](#inkling-2-mini),
against the original's lossless file (8.108), so it holds the edit's change and the file's rounding together; what an
`i8` KV cache changes in it; greedy decode over six chat prompts of 256 tokens without and with the drafter (k = 1);
prefill of 512 tokens:

| File | Size | GPU memory | Perplexity | With an `i8` cache | Decode | With DSpark | Prefill (512 tokens) |
|---|---|---|---|---|---|---|---|
| AD-Q4_K | 16.5 GB | 15.36 GiB | 8.177 (+0.85 %) | +0.09 %, KL 0.003 | 45.8 tok/s | 51.9 tok/s | 600 tok/s |
| AD-IQ3_S | 13.3 GB | 12.40 GiB | 8.321 (+2.6 %) | −0.16 %, KL 0.003 | 39.8 tok/s | 42.2 tok/s | 597 tok/s |
| AD-IQ2_M | 8.67 GB | 8.04 GiB | 9.014 (+11.2 %) | +0.10 %, KL 0.003 | 46.0 tok/s | 50.1 tok/s | 630 tok/s |

- **Answers.** Through the server on AD-IQ3_S and AD-IQ2_M: 17 x 23, why Canberra and not Sydney, a tool call and the
  answer from its result, the shapes and colours of a picture and the text in another, a 150-word story; on AD-Q4_K
  with the drafter, 17 x 23, a picture, a tool call and the story. Every answer was right, the tool calls well formed
  and the stories coherent (a story thinks long at the default effort: give it room, 6,000 tokens or so).
- **Their experts are i-quants.** The edit changes every routed expert, and these files store them as IQ3_S and
  IQ4_NL (AD-IQ3_S) or IQ2_XXS, Q2_0 and IQ4_NL (AD-IQ2_M), where Unsloth's files keep the release's NVFP4. AD-IQ3_S
  scores below UD-Q3_K_XL (13.6 GB, +0.84 %, its experts mostly NVFP4); how much of that is the edit's own change
  these measurements cannot tell.
- **Contexts.** AD-Q4_K with images and the drafter holds 131,072 tokens in f16 on the B60 (0.7 GiB to spare); the
  smaller files take less memory than UD-Q4_K_M, so they hold at least its [contexts](#inkling-2-mini).
- **The adapter** on Unsloth's UD-Q4_K_M (Arc Pro B60, 512 + 128 tokens): decode 40.8 to 39.1 tok/s, prefill 588 to
  515 tok/s (in the repository's new layout, the one the adapter was written for; 38.8 to 37.2 and 589 to 514 on the
  earlier one, where the model then answered what it declined without it).

```bash
curl -LO https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF/resolve/main/Inkling-2-Mini-Uncensored-LoRA.gguf
xpu-serve serve -hf unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M --device GPU --kv-dtype i8 \
    --lora Inkling-2-Mini-Uncensored-LoRA.gguf
```

### Qwen4-35B-A3B GGUF

[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`qwen4exp`): each quant is two files
(the trunk, 9.8 GB `UD-IQ1_S` to 38.2 GB `Q8_0`, plus the host n-gram table: 11.5 GB `IQ4_NL`, 15.4 GB `Q5_1`, or
21.8 GB `Q8_0`). `-hf` fetches both parts (`UD-Q4_K_M` by default) and `mmproj-BF16.gguf` (0.9 GB vision tower) and
imports them once into a cache pack (~60 s for `UD-IQ4_XS` with vision). Only the trunk goes to GPU memory, so quants
up to `UD-Q4_K_XL` fit one 24 GB card and larger quants split across two (`--devices GPU.0,GPU.1`).

```bash
xpu-serve serve -hf unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS --device GPU --ctx 2048
xpu-serve serve -hf unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS --device GPU.0 --ctx 16384   # images up to 2,752 tokens
xpu-serve serve <quant>-00001-of-00002.gguf --ple engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file --device GPU
```

- **External n-gram table (`--ple`)**: replaces the quant's table at import (the original split file must still exist
  on disk).
- **Encoding, thinking, MTP, and images**: uses the same `Qwen4Tokenizer` encoding, thinking controls, sampling
  defaults, and MTP drafting (`--spec mtp --spec-k 2`) as [Qwen4-35B-A3B](#qwen4-35b-a3b). With `UD-IQ4_XS` (18.9 GB)
  and `mmproj-BF16.gguf` on one 24 GB card, `--ctx` reaches 91,136 tokens in `f16` or 160,768 in `i8` (`--mmproj`
  selects another projector; `--no-vision` disables vision).

#### Speed (Arc Pro B60)

Current throughput (`bench`, 2,048-token prompt, [docs/decisions/0047](docs/decisions/0047-xenithium-kernels.md)):

| Quant & hardware | Plain decode | MTP `k=2` decode | Prefill (2,048t) |
|---|---:|---:|---:|
| `UD-IQ4_XS`, one B60 | 69-72 tok/s | 103 tok/s | 2,233 tok/s |
| `Q8_0`, two B60s (`--devices GPU.0,GPU.1`) | 70-73 tok/s | 104 tok/s | 2,788 tok/s |
| Our q8 pack, two B60s (reference) | 72-76 tok/s | 107 tok/s | 3,140 tok/s |

#### Accuracy and footprint

Measured via `xpu-serve perplexity --kl-base` on wikitext-2 against the fp32 release (8 windows of 512 tokens;
`Q8_0` two-B60 row on 4,096-token windows):

| Format | Device weights | Host table | Perplexity (fp32: 6.99) | Mean KL from fp32 | Same top token |
|---|---:|---|---:|---:|---:|
| `UD-IQ4_XS` | 18.9 GB (3.6 GiB free) | `IQ4_NL` 11.5 GB | 7.00 | 0.064 | 89.9 % |
| `UD-IQ4_XS` + `--ple Q8_0` | 18.9 GB | `Q8_0` 21.8 GB | 7.00 | 0.061 | 90.1 % |
| `Q8_0` (512t windows) | 37.0 GB (two cards) | `Q8_0` 21.8 GB | 7.03 | 0.022 | 93.8 % |
| `Q8_0` (4,096t windows) | 37.0 GB (two cards) | `Q8_0` 21.8 GB | 7.16 (fp32: 7.20) | 0.017 | 94.4 % |
| Our q4 pack (GPTQ) | 21.1 GB | `q8` 21.8 GB | 6.96 | 0.096 | 86.4 % |

- **Tensor parity**: imported `Q8_0` tensors match the release within Q8_0 rounding (mean relative RMS error `0.0066`,
  max `0.011`, BF16 tensors exact); `UD-IQ4_XS` expert banks are within `0.086` and `IQ4_NL` table within `0.076`
  (`tests/unit/convert/gguf_qwen4_real_file.cpp`). On the 7 parity prompts (`cpu-ref` f32), `Q8_0` matches
  transformers fp32 at mean cosine `0.95` (matching our q8 pack's `0.955`).

## Drafters

### Speculative decoding

`--spec` (on `run`, `serve` and `bench`) drafts with the model's drafter and verifies the drafts in one step; greedy
output stays the model's own and sampling keeps its distribution (rejection sampling).

| `--spec` | Drafter | Where it comes from |
|---|---|---|
| `mtp` | the MTP head of a Qwen3.5-family or Qwen4 checkpoint | inside the model (and its pack) |
| `mtp` | a Gemma 4 assistant | `-hfd google/gemma-4-*-it-assistant` (or `--drafter <dir>`) |
| `dflash` | a DFlash or DFlash 2 block drafter | `-hfd z-lab/Qwen3.8-27B-DFlash2` (or `--drafter <dir>`) |
| `dspine` | a DSpine block drafter | `-hfd tencent/Qwen3.8-27B-DSpine-b16` (or `--drafter <dir>`) |
| `dspark` | Inkling 2's DSpark block drafter | inside the checkpoint and its packs; the GGUF repository's `dspark-*.gguf`, which `-hf` imports with the model's file |

Which model takes which technique. A drafter is trained for one model, so a technique works only where a drafter
for that model exists (`–`: none does, and the option is refused by name). Each cell is the decode speed in tok/s
without → with that technique, and the `--spec-k` (drafts per round) that gave it, which is the one to use:

| Model | Measured on | `mtp` | `dflash` | `dspine` | `dspark` |
|---|---|---|---|---|---|
| Gemma 4 E2B | q4, Arc Pro B60 | 140 → 174, k = 1 | – | – | – |
| Gemma 4 E4B | q4, Arc Pro B60 | 84 → 126, k = 2 | – | – | – |
| Gemma 4 26B-A4B | q4, Arc Pro B60 | 67 → 91, k = 2 | – | – | – |
| MedGemma 2 E4B | q4, Arc Pro B60 | 76 → 111, k = 2 (Gemma 4 E4B's assistant) | – | – | – |
| MedGemma 2 26B-A4B | q4, Arc Pro B60 | 81 → 93, k = 2 (Gemma 4 26B-A4B's assistant) | – | – | – |
| Qwen3.5 4B | q4, Arc Pro B60 | 104 → 149, k = 2 | – | – | – |
| Qwen3.5 9B | q4, Arc Pro B60 | 62 → 108, k = 4 | – | – | – |
| SenseNova-Loop-9B | q4, Arc Pro B60 | 34 → 56, k = 2 | – | – | – |
| Qwen3.6-35B-A3B | q4, Arc Pro B60 | 62 → 94, k = 3 | – | – | – |
| Qwen4-35B-A3B | q4, Arc Pro B60 | 68 → 92, k = 2 (97 adaptive; 24 prompts) | – | – | – |
| Qwen4-35B-A3B | GGUF UD-IQ4_XS, Arc Pro B60 | 57 → 82, k = 2 (24 prompts) | – | – | – |
| Ornith-1.5-35B-A3B | q4, Arc Pro B60 | 61 → 83, k = 2 | 61 → 89, k = 3 | – | – |
| Ornith-1.5-35B-A3B | q4, Arc B390 | 36 → 55, k = 2 | 36 → 48, k = 3 | – | – |
| Ornith-1.5-35B-A3B | GGUF Q4_K_M, Arc Pro B60 | 55 → 71, k = 2 | 55 → 71, k = 3 | – | – |
| Qwen3.8-27B | q4, Arc Pro B60 | 22 → 50, k = 4 | 22 → 61, k = 7 | 22 → 51, k = 7 | – |
| Qwen3.8-27B | q4, Arc B390 | 6.6 → 18, k = 5 | 6.6 → 20, k = 7 | 6.6 → 17.5, k = 7 | – |
| LFM3-1.7B | | – | – | – | – |
| Inkling-2-Mini | q4, Arc Pro B60 | – | – | – | 51.9 → 57.7, k = 1 |
| Inkling-2-Mini | q4, Arc B390 | – | – | – | 24.1 → 26.7, k = 1 (before the decode fixes) |
| Inkling-2-Mini | GGUF UD-Q8_K_XL, Arc Pro B60 | – | – | – | 35.5 → 39.3, k = 1 |
| Inkling-2-Mini | GGUF UD-Q8_K_XL, Arc B390 | – | – | – | 16.3 → 18.1, k = 1 |

Greedy decode over six chat prompts of up to 256 new tokens (`bench --prompts`); the drafters as q4 packs, the Gemma 4
assistants as their checkpoints. DFlash 2 and DSpine checkpoints are released for Qwen3.8-27B; a DFlash one
(the original format) for Ornith-1.5-35B-A3B. With thinking on a drafter does better than in this table (reasoning
text is easier to predict): Ornith-1.5-35B-A3B's q4 pack with its DFlash drafter decodes on the B60 while it
reasons (102 tok/s, the median over 50 answers).

- A drafter checkpoint is served as it is (`-hfd <org/name>`), or from a pack of its own, which is smaller and drafts
  faster: `convert -hf <drafter> --target <model> --out <dir>`, then `--drafter <dir>`.
- `--spec-k` is 3 by default and 7 for a block drafter, which proposes up to its whole block in one pass and runs only
  the rows a round asks for ([docs/design-spec-decode.md](docs/design-spec-decode.md)); the table has the value to
  pass per model.
- An MTP head picks each draft among 64 tokens that a one-bit sketch of the output layer shortlists
  (`--draft-shortlist`, 0 to read the whole layer).
- `bench --prompts file` measures over real prompts, since acceptance depends on the text, and prints where a round's
  time goes (a line may be a JSON string, for prompts of several lines).
- `--spec-adaptive` lets each round pick its drafts, up to `--spec-k`, from the request's acceptance and what rounds
  cost on the device: give the largest count the drafter takes ([below](#adaptive-draft-counts)).

### Prompt lookup (any model)

`--spec ngram` drafts from the text itself: the tokens that followed the first earlier occurrence of the last 5 tokens
(`--ngram-min`, `--ngram-max`), up to `--spec-k` of them (7 by default). Any language model takes it, with no drafter;
it pays where the reply repeats the prompt or itself (code edits, JSON transforms, quoting), and costs nothing where it
does not (a round without a match is a decode step):

```bash
xpu-serve serve -hf unsloth/Qwen3.5-4B-GGUF:Q4_K_M --device GPU --spec ngram
xpu-serve serve -hf LiquidAI/LFM3-1.7B --device GPU --spec ngram --spec-k 7
```

Arc Pro B60, greedy decode tok/s over six copy-heavy prompts (a module returned with type hints or a class renamed, a
C++ fix, a JSON array with a field added, sentences quoted, a table to CSV) and six chat prompts, up to 512 new tokens:

| Model | copy prompts: none → ngram | chat prompts: none → ngram |
|---|---|---|
| Qwen3.5-4B, unsloth Q4_K_M | 82.5 → 211.3 | 87.8 → 87.7 |
| Qwen3.5-4B, bf16 | 42.0 → 112.2 | 43.0 → 43.5 |
| Gemma 4 E2B, unsloth Q4_K_M | 88.3 → 189.2 | 102.1 → 106.1 |
| LFM3-1.7B, bf16 | 97.1 → 201.9 | 98.7 → 98.4 |
| Qwen3.8-27B, unsloth Q4_0 | 23.1 → 72.3 | 23.3 → 24.1 |

Where a model has its own drafter, that drafter is faster on chat (Qwen3.8-27B with MTP: 51.9) and about as fast on
copies (82.2 at k = 4). [docs/decisions/0034](docs/decisions/0034-prompt-lookup.md).

### Adaptive draft counts

The best `--spec-k` depends on the text: copying accepts seven drafts in a row, chat two or three, and each draft of a
chain drafter (an MTP head, an assistant) is a run of its own. With `--spec-adaptive` and `--spec-k` the most the
drafter takes, each round picks the count by the request's acceptance and the measured cost of rounds:

| Model, drafter | copy: recipe k / max / adaptive | chat: recipe k / max / adaptive |
|---|---|---|
| Qwen3.5-4B bf16, MTP (max 7) | 124.3 / 165.2 / 169.2 | 80.2 / 68.5 / 83.9 |
| Gemma 4 E2B Q4_K_M, assistant (max 4) | 123.4 / 206.5 / 204.2 | 120.9 / 126.4 / 134.4 |
| Qwen3.8-27B Q4_0, MTP (max 7) | 82.2 / 109.3 / 110.3 | 51.9 / 50.7 / 54.0 |

```bash
xpu-serve serve -hf unsloth/Qwen3.8-27B-GGUF:Q4_0 --device GPU --spec mtp --spec-k 7 --spec-adaptive
```

### Gemma 4 assistants

`google/gemma-4-E2B-it-assistant`, `google/gemma-4-E4B-it-assistant`, `google/gemma-4-26B-A4B-it-assistant`,
`google/gemma-4-31B-it-assistant`, `google/gemma-4-12b-it-assistant` (`gemma4_unified_assistant`): each drafts for
its own model, from its checkpoint as it is, or from the `MTP/mtp-*.gguf` file of the model's Unsloth repository.
An assistant drafts from the last token and the target's state before it, reading the target's KV: an image in the
prompt reaches it that way, and the photos draft as well as text does (2.5 tokens a round at k = 2 for 26B-A4B,
31B and 12B). Its sliding layers read the target's last sliding_window + 1 keys, as transformers masks them.
The E4B and 26B-A4B assistants also draft for MedGemma 2 E4B and 26B-A4B, Gemma 4 models trained further: 2.05
and 2.31 tokens a round at k = 2 ([MedGemma 2 E4B](#medgemma-2-e4b)).

```bash
xpu-serve run -hf google/gemma-4-E2B-it --device GPU --spec mtp --spec-k 1 -hfd google/gemma-4-E2B-it-assistant
```

`--spec-k`: 1 for E2B, 2 for E4B, 26B-A4B, 31B and 12B ([the table above](#speculative-decoding)).

Greedy output with an assistant is the plain output token for token at f32 with an f32 cache (26B-A4B and 12B, ten
prompts of up to 6,741 tokens). At f16, and with an i8 cache, a verify's rows and a decode step round differently,
and an i8 key rounded to the other side of a step moves later log-probabilities further: where an output departed
from the plain one, the two tokens were within 0.11 of each other's log-probability in the plain run in seven cases
of eight, and 0.47 in one (a 6,741-token prompt with an i8 cache).

### DFlash 2 and DSpine drafters for Qwen3.8-27B

`z-lab/Qwen3.8-27B-DFlash2` (blocks of 8) and `tencent/Qwen3.8-27B-DSpine-b16` (blocks of 16), for the q4 pack of
[Qwen3.8-27B](#qwen38-27b) (`~/models/Qwen3.8-27B-q4`). A drafter checkpoint is served as it is:

```bash
xpu-serve serve ~/models/Qwen3.8-27B-q4 --device GPU --spec dflash -hfd z-lab/Qwen3.8-27B-DFlash2
xpu-serve serve ~/models/Qwen3.8-27B-q4 --device GPU --spec dspine -hfd tencent/Qwen3.8-27B-DSpine-b16
```

or from a pack of its own, which is smaller and drafts faster:

```bash
xpu-serve convert -hf z-lab/Qwen3.8-27B-DFlash2 --target ~/models/Qwen3.8-27B-q4 \
    --out ~/models/Qwen3.8-27B-DFlash2-q4
xpu-serve serve ~/models/Qwen3.8-27B-q4 --device GPU --spec dflash --drafter ~/models/Qwen3.8-27B-DFlash2-q4

xpu-serve convert -hf tencent/Qwen3.8-27B-DSpine-b16 --target ~/models/Qwen3.8-27B-q4 \
    --out ~/models/Qwen3.8-27B-DSpine-q4
xpu-serve serve ~/models/Qwen3.8-27B-q4 --device GPU --spec dspine --drafter ~/models/Qwen3.8-27B-DSpine-q4
```

Measured in [Qwen3.8-27B](#qwen38-27b): 22 → 61 tok/s with DFlash 2 and 22 → 51 with DSpine on the Arc Pro B60, at the
default of 7 drafts a round.

Images too: the vision tower loads beside a block drafter, whose context holds the target's hidden states of an
image's rows at the cache's positions (docs/decisions/0038). Unsloth's Q4_0 file with its mmproj, eight photos
described in 256 tokens: DFlash 2 keeps 3.26 tokens a round (39 to 62 tok/s), DSpine 2.93 (33 to 60 tok/s); the MTP
head, k = 3, 2.92.

```bash
xpu-serve serve -hf unsloth/Qwen3.8-27B-GGUF:Q4_0 --device GPU --spec dflash -hfd z-lab/Qwen3.8-27B-DFlash2
```

### The DFlash drafter for Ornith-1.5-35B-A3B

`ornith-ai/Ornith-1.5-35B-A3B-DFlash` (blocks of 16; five sliding-window layers under a full-attention one), for
[Ornith-1.5-35B-A3B](#ornith-15-35b-a3b) and its GGUF file. As it is, or as a pack of its own (231 MB at q4):

```bash
xpu-serve serve ~/models/Ornith-1.5-35B-A3B-q4 --device GPU --spec dflash --spec-k 3 \
    -hfd ornith-ai/Ornith-1.5-35B-A3B-DFlash
xpu-serve convert -hf ornith-ai/Ornith-1.5-35B-A3B-DFlash --target ~/models/Ornith-1.5-35B-A3B-q4 \
    --out ~/models/Ornith-1.5-35B-A3B-DFlash-q4
```

Over the six chat prompts with the q4 target on the B60: 89, 86 and 79 tok/s at k = 3, 5 and 7 (2.46, 2.75 and 2.85
tokens a round); the checkpoint as it is drafts a little slower (86, 83, 77). Its acceptance matches its reference:
z-lab's own code over the float32 target accepts 2.79 tokens a round on the same prompts at its whole block, this
engine 2.87 over the q4 target, and the drafter proposes 74 to 80 % of the reference's drafts round by round.

### DSpark, Inkling 2's drafter

Inkling-2-Mini's own block drafter: three decoder layers that read four of the target's hidden states fill a block of
8 rows in one pass, and a recurrent head picks the drafts from it one after another, each from the token before it
([docs/decisions/0026](docs/decisions/0026-inkling2.md)). It is inside the checkpoint (`mtp.safetensors`) and every
pack `convert` makes of it, and a file of its own in the GGUF repositories, which `-hf` imports with any model file. The
file is in mainline llama.cpp's format since 2026-11-23 (its head's correction folded through the output layer:
`dspark-Inkling-2-Mini-Q8_0.gguf` of Unsloth's and AtomicChat's repositories), or Unsloth's earlier one
(`dspark-Inkling-2-Mini-Q8_0_Old.gguf`); both import:

```bash
xpu-serve serve ~/models/Inkling-2-Mini-q4 --device GPU --spec dspark --spec-k 1
xpu-serve serve -hf unsloth/Inkling-2-Mini-GGUF:UD-Q8_K_XL --device GPU --spec dspark --spec-k 1
```

From files on disk: `serve <model.gguf>` with `dspark-Inkling-2-Mini-Q8_0.gguf` beside it, or named with `--mtp`.

Over the six chat prompts with the q4 pack on the Arc Pro B60 (41.7 tok/s without, a decode step 24 ms; before the
decode fixes of [Inkling-2-Mini](#inkling-2-mini), after which k = 1 gives 51.9 → 57.7):

| `--spec-k` | 1 | 2 | 3 | 4 | 7 |
|---|---|---|---|---|---|
| Decode | 50.1 tok/s | 50.3 | 46.9 | 43.2 | 34.5 |
| Tokens a verify | 1.63 | 1.98 | 2.16 | 2.26 | 2.38 |
| A verify | 30.1 ms | 36.1 | 41.8 | 47.2 | 61.9 |

Each row of a verify costs about 5.4 ms more: its token picks 8 experts of its own, whose weights the verify reads
too, where a dense model's rows share every weight. Past the second draft, a draft is accepted less often than its
row costs; the default is 2 drafts, one is as fast and the better choice on the B390 and the GGUF files. The head
reads the whole output layer for each draft: the MTP heads' shortlist of 64 rows lowered the first draft's acceptance
from 63 % to 56 %. With the folded head of mainline's file, the output layer reads the block's rows once and each
draft reads the fold (98 MiB): on UD-Q4_K_M (Arc Pro B60, the same target, two runs each) one draft gives 47.6 tok/s
against 48.0 with the earlier file, two 45.0 against 44.4, the drafts accepted the same (612 of 917 at one).

Checked against a float64 port of the drafter's math over transformers' target on a tiny checkpoint: the same drafts
on all 1,050 of them on cpu-ref and the GPU in f32 (no public module exists to compare with). On the released weights
the drafter reads the target's states its config names (the stream entering layer runs 5, 23 and 41, and the final
normed state): k = 2 accepts 49 % of its drafts, and 43 to 44 % with any of them moved one layer run.

## Decision models

A decision model answers typed questions about a state instead of writing text. `serve` puts one behind the System
One API ([README](README.md#decisions-the-system-one-api) has the schema's rules and errors). Every model below takes
the request of the next section; where a model wants something else of it, its section says so.

### The System One request

```bash
xpu-serve serve -hf Cloudflare/clef-flash --device GPU --ctx 16384
curl -s http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "Cloudflare/clef-flash",
  "state": "Customer message: I was charged twice for my order last week and nobody has replied.",
  "questions": {
    "route":   {"type": "choice", "instructions": "Which team should handle this?",
                "criteria": {"billing": "Charges and refunds", "shipping": "Delivery and tracking", "technical": null}},
    "angry":   {"type": "noul", "instructions": "Is the customer angry?"},
    "urgency": {"type": "score", "instructions": "How urgent is this?", "criteria": ["can wait", "this week", "today"]}
  }
}'
```

```json
{"model": "Cloudflare/clef-flash",
 "answers": {
  "route":   {"type": "choice", "choice": "billing", "confidence": 0.966,
              "probabilities": {"billing": 0.977, "shipping": 0.014, "technical": 0.009}},
  "angry":   {"type": "noul", "noul": 0.423},
  "urgency": {"type": "score", "score": 1.621, "confidence": 0.431, "legend": {"0": "can wait", "1": "this week", "2": "today"},
              "probabilities": {"0": 0.048, "1": 0.284, "2": 0.669}}},
 "usage": {"input_tokens": 320, "output_tokens": 0}}
```

(Clef-Flash's answer, rounded here to three digits; it took 117 ms on an Arc Pro B60.) Every model answers in this
shape: a `choice` with the chosen option and each option's probability, a `noul` with the probability of yes, a
`score` with the expected level and each level's probability.

Without a server, `run` answers one request file and `bench` times one (its own sample by default, `--state-tokens N`
to grow the state):

```bash
xpu-serve run   -hf Cloudflare/clef-flash --device GPU --request request.json
xpu-serve bench -hf Cloudflare/clef-flash --device GPU --ctx 16384 --state-tokens 4096 --runs 7
python3 tests/e2e/systemone_eval.py --url http://127.0.0.1:8080      # 25 decisions: answers, API shape, latency
```

The per-decision times below are medians over 25 test decisions, one question a request.

### Clef-Flash

`Cloudflare/clef-flash` (9B: a Qwen3.5 decoder with a joint schema head). Every question of a request is answered in
one pass; a transformer head scores the options. Questions sent together can move each other's answers.

Reference:

```bash
xpu-serve serve -hf Cloudflare/clef-flash --device GPU --ctx 16384
curl -s http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' \
  -d '{"model": "Cloudflare/clef-flash", "state": "The build failed twice on the same test.",
       "questions": {"retry": {"type": "noul", "instructions": "Is it worth retrying the build?"}}}'
```

Optimized for memory (f16 where it fits: on a discrete GPU a pack is smaller but slower):

```bash
xpu-serve convert -hf Cloudflare/clef-flash --out ~/models/clef-flash-q8 --quant q8
xpu-serve serve ~/models/clef-flash-q8 --device GPU --ctx 16384
```

Or one of its GGUF files, [ggml-org/Clef-Flash-GGUF](https://huggingface.co/ggml-org/Clef-Flash-GGUF) (BF16, Q8_0,
Q4_K_M):

```bash
xpu-serve serve -hf ggml-org/Clef-Flash-GGUF:Q8_0 --device GPU --ctx 16384
```

Measured:

| | f16 | q8 pack | q4 pack | GGUF BF16 | GGUF Q8_0 | GGUF Q4_K_M |
|---|---|---|---|---|---|---|
| On the device | 15.0 GiB | 7.7 GiB | 5.1 GiB | 15.0 GiB | 8.0 GiB | 5.3 GiB |
| Per decision (p50) | 89 ms | 145 ms | 138 ms | 96 ms | 147 ms | 150 ms |

- 89 ms per decision (p50; 109 ms p95) on prompts of 150 to 262 tokens; 323 ms at 1,024 tokens
  ([by prompt length](#decision-models-latency-by-prompt-length-and-what-a-pack-changes)).
- Its GGUF files give the same answer as the original's own code on 299, 295 and 287 of 300 MMLU-Pro questions at
  BF16, Q8_0 and Q4_K_M ([docs/gguf_models.md](docs/gguf_models.md)); its q8 and q4 packs the f16 answer on 292 and
  262 of 300.

Checked against its own Python code in fp32: the same prompt tokens, probabilities within 0.0007 (GPU f16); 25 of 25
test decisions right and equal to that code's.

### Clef

`Cloudflare/clef` (27B: Qwen3.8-27B with Clef-Flash's head), served from its GGUF file
[ggml-org/Clef-GGUF](https://huggingface.co/ggml-org/Clef-GGUF) Q4_K_M. The original at f16 does not fit a 24 GB
card and has not been run here; the Q4_K_M file is the form that fits (its Q8_0 and BF16 files do not).

```bash
xpu-serve serve -hf ggml-org/Clef-GGUF:Q4_K_M --device GPU --ctx 16384
curl -s http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' \
  -d '{"model": "ggml-org/Clef-GGUF:Q4_K_M", "state": "The build failed twice on the same test.",
       "questions": {"retry": {"type": "noul", "instructions": "Is it worth retrying the build?"}}}'
```

Measured: 443 ms per decision (p50) on prompts of about 180 tokens; 16.9 GiB on the device.

Checked against the original's own code in fp32: 25 of 25 test decisions right and equal; 281 of 300 MMLU-Pro answers
equal, probabilities within 0.11 (p95).

### pplx-decider-flash-v1.2

`perplexity-ai/pplx-decider-flash-v1.2` (4B: a Qwen3.5 decoder with a read-out per question). Every question of a
request is answered in one pass, each read at a marker after its options, calibrated with the checkpoint's
temperature. Questions sent together can move each other's answers: Perplexity's card recommends one question per
request unless the questions are facets of one decision.
A request longer than `--ctx` is answered in parts (its questions split, each part with the whole state), as its own
code does.

Reference:

```bash
xpu-serve serve -hf perplexity-ai/pplx-decider-flash-v1.2 --device GPU --ctx 16384
curl -s http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' \
  -d '{"model": "perplexity-ai/pplx-decider-flash-v1.2", "state": "The build failed twice on the same test.",
       "questions": {"retry": {"type": "noul", "instructions": "Is it worth retrying the build?"}}}'
```

Optimized for memory (f16 where it fits: on a discrete GPU a pack is smaller but slower):

```bash
xpu-serve convert -hf perplexity-ai/pplx-decider-flash-v1.2 --out ~/models/pplx-decider-flash-v1.2-q8 --quant q8
xpu-serve serve ~/models/pplx-decider-flash-v1.2-q8 --device GPU --ctx 16384
```

Measured:

| | f16 | q8 pack | q4 pack |
|---|---|---|---|
| On the device | 7.8 GiB | 4.0 GiB | 2.7 GiB |
| Per decision (p50) | 39 ms | 66 ms | 62 ms |

39 ms per decision (p50; 57 ms p95) on prompts of 92 to 230 tokens; 214 ms at 1,024 tokens
([by prompt length](#decision-models-latency-by-prompt-length-and-what-a-pack-changes)).

Checked against its own Python package in fp32: the same prompt tokens, probabilities within 0.0009 (GPU f16); 25 of
25 test decisions right and equal to that code's.

### OpenJev

`openjev/openjev` (27B, a tuned Qwen3.8-27B; weights CC BY-NC 4.0). A language model: its directory serves as one
unless `--readout` asks for decisions. A prompt per question; the output layer's scores of the option letters at the
first output position, calibrated as its helper does.

Reference (its f16 weights do not fit a 24 GB card):

```bash
xpu-serve serve -hf openjev/openjev --device GPU --ctx 16384 --readout openjev
```

Optimized (the q4 pack, the form a 24 GB card takes it in):

```bash
xpu-serve convert -hf openjev/openjev --out ~/models/openjev-q4 --quant q4
xpu-serve serve ~/models/openjev-q4 --device GPU --ctx 16384 --readout openjev
curl -s http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' \
  -d '{"model": "openjev-q4", "state": "The build failed twice on the same test.",
       "questions": {"retry": {"type": "noul", "instructions": "Is it worth retrying the build?"}}}'
```

- `--readout openjev` reads the letters with the calibration of OpenJev's serving guide (temperature 0.85, the yes /
  no slope 1.829074); `--readout letters` reads any chat model the same way without calibration, and
  `--readout-temperature`, `--readout-noul-temperature` and `--readout-noul-bias` set the numbers.
- Each question is a prompt of its own, so its answer does not depend on the other questions; the state is read once
  per request, and a request about the state of the one before reads only its questions. A question with more than
  52 options takes several passes, as in the helper.
- OpenJev needs `instructions` in every question.

Measured (q4 pack, 16.2 GiB on the device): 266 ms per decision (p50; 478 ms p95) on prompts of 67 to 198 tokens,
143 ms for another question about the state just read; 1.46 s for three questions on a 1,024-token prompt
([by prompt length](#decision-models-latency-by-prompt-length-and-what-a-pack-changes)). Against its checkpoint's
float32 answers on 300 MMLU-Pro questions: 265 of 300 the same and 218 right against 222, with 1 of the 138 answers
held at 0.9 or more changed.

Checked against its own helper code over transformers in fp32: tiny-checkpoint parity (the same prompts,
probabilities within 0.0024 on the GPU at f16); the q4 pack against the checkpoint in fp32: 25 of 25 test decisions
right and equal, probabilities within 0.0095.

### d1-2B

`LiquidAI/d1-2B` (2B, LFM3-VL's text model; weights under the LFM Open License v1.0, commercial use only below $10M
annual revenue). Up to 16 questions are packed after one state, as its own code packs them: on the full-attention
layers the state sees everything and each question the state and itself; the output layer's scores of each option's
code tokens at its answer, calibrated (T = 1.3374).

Reference:

```bash
xpu-serve serve -hf LiquidAI/d1-2B --device GPU
curl -s http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' \
  -d '{"model": "LiquidAI/d1-2B", "state": "The build failed twice on the same test.",
       "questions": {"retry": {"type": "noul", "instructions": "Is it worth retrying the build?"},
                     "cause": {"type": "choice", "instructions": "What is the likely cause?",
                               "criteria": {"flaky": "A test that fails at random", "bug": "A defect in the change"}}}}'
```

Optimized for memory:

```bash
xpu-serve convert -hf LiquidAI/d1-2B --out ~/models/d1-2B-q8 --quant q8
xpu-serve serve ~/models/d1-2B-q8 --device GPU
```

- `--set-size N` changes how many questions share a pack; `--set-size 1` reads each question alone, as llama.cpp
  does. A pack longer than `--ctx` is refused.

Measured:

| | f16 | q8 pack | q4 pack |
|---|---|---|---|
| On the device | 3.2 GiB | 1.7 GiB | 1.1 GiB |
| Same answer as its own code, of 300 MMLU-Pro questions | 299 | 295 | 257 |

14 ms per decision (p50; 72 ms p95) on prompts of 35 to 209 tokens; 15.5 ms for three questions packed after one
state (124 tokens).

Checked against its own code in fp32, up to 16 questions packed after one state as it packs them (and one at a
time): the same prompt tokens, probabilities within 0.0005 (GPU f16) and 5e-6 (f32), all 43 packed answers equal; 25
of 25 test decisions right and equal.

### Laya

`convaiinnovations/laya` (421M: ModernBERT-large and a scoring head; Apache-2.0). A sequence per question: the
question, each option at a mask token, then the state (cut to 512 tokens, as its own code cuts it); a two-layer head
scores each mask, calibrated by the number of options.

Reference:

```bash
xpu-serve serve -hf convaiinnovations/laya --device GPU
curl -s http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' \
  -d '{"model": "convaiinnovations/laya", "state": "The build failed twice on the same test.",
       "questions": {"retry": {"type": "noul", "instructions": "Is it worth retrying the build?"}}}'
```

Optimized for memory, from its GGUF files [ggml-org/Laya-GGUF](https://huggingface.co/ggml-org/Laya-GGUF) (BF16,
Q8_0); `convert` writes no q8 or q4 pack of it:

```bash
xpu-serve serve -hf ggml-org/Laya-GGUF:Q8_0 --device GPU
```

Measured: 8 ms per decision (p50) on the 25 test decisions; 19 ms for three questions (158 tokens in all); 0.78 GiB
on the device at f16.

Checked against its own code in fp32: the same token sequences, probabilities within 0.004 (GPU f16) and 1e-5 (f32);
the 25 test decisions answered as it answers them (19 right, as it gets); all 300 MMLU-Pro answers equal; its GGUF
files: 299 (BF16) and 293 (Q8_0).

### Julia-1

`SupersonicLabs/Julia-1` (144M: mmBERT-small and Laya's head; Apache-2.0). Laya's design, each option read as its
description; what its own code would cut (a long state or option) is refused, as its policy says.

Reference (every option of a choice needs a description):

```bash
xpu-serve serve -hf SupersonicLabs/Julia-1 --device GPU
curl -s http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "SupersonicLabs/Julia-1",
  "state": "Customer message: I was charged twice for my order last week and nobody has replied.",
  "questions": {
    "route": {"type": "choice", "instructions": "Which team should handle this?",
              "criteria": {"billing": "Charges and refunds", "shipping": "Delivery and tracking",
                           "technical": "Bugs, errors and outages"}},
    "angry": {"type": "noul", "instructions": "Is the customer angry?"}
  }
}'
```

Optimized for memory, from its GGUF files [ggml-org/Julia-1-GGUF](https://huggingface.co/ggml-org/Julia-1-GGUF)
(BF16, Q8_0); `convert` writes no q8 or q4 pack of it:

```bash
xpu-serve serve -hf ggml-org/Julia-1-GGUF:BF16 --device GPU
```

Measured: 7 ms per decision (p50) on the 25 test decisions; 9 ms for three questions (128 tokens in all); 0.27 GiB
on the device at f16.

Checked against its own code in fp32 under its strict policy: the same refusals, probabilities within 0.0039 (GPU
f16) and 7e-6 (f32); the 17 test decisions it takes answered as it answers them (8 right, as it gets); 294 of 295
MMLU-Pro answers equal; its GGUF files: 292 (BF16) and 271 (Q8_0).

### Decision models: latency by prompt length, and what a pack changes

Latency is the time to read the prompt, so it grows with the state (three questions, p50; for OpenJev, whose three
questions are three prompts, also the time when the state was read by the request before):

| Prompt tokens | sample | 512 | 1,024 | 2,048 | 4,096 | 8,192 | 16,000 |
|---|---|---|---|---|---|---|---|
| Clef-Flash | 123 ms (325 tokens) | 165 ms | 323 ms | 643 ms | 1.34 s | 2.74 s | 5.89 s |
| pplx-decider-flash-v1.2 | 46 ms (170 tokens) | 104 ms | 214 ms | 456 ms | 1.07 s | 2.53 s | 7.31 s |
| OpenJev (q4), a new state | 538 ms (84 tokens) | 1.03 s | 1.46 s | 2.54 s | 4.75 s | 9.47 s | 19.6 s |
| OpenJev (q4), the same state again | 429 ms | 434 ms | 434 ms | 440 ms | 455 ms | 475 ms | 523 ms |

`convert` writes packs of the two flash checkpoints as of any model. On the Arc Pro B60 a pack saves memory, not
time: reading a prompt from quantized weights dequantizes them at every step, 50 to 65 ms a step for Clef-Flash,
which a language model wins back in decode and a decision model never does. What a pack changes in the answers, on
300 MMLU-Pro questions (one choice of up to ten options each, which the models get right about two times in three)
against the f16 answers:

| | Clef-Flash f16 | q8 | q4 | pplx-decider f16 | q8 | q4 |
|---|---|---|---|---|---|---|
| On the device | 15.0 GiB | 7.7 GiB | 5.1 GiB | 7.8 GiB | 4.0 GiB | 2.7 GiB |
| Latency p50, the 25 test decisions | 89 ms | 145 ms | 138 ms | 39 ms | 66 ms | 62 ms |
| Right, of 300 | 198 | 194 | 193 | 192 | 193 | 184 |
| Same answer as f16, of 300 | | 292 | 262 | | 298 | 265 |
| Changed among answers f16 gives 0.9 or more | | 0 of 41 | 0 of 41 | | 0 of 119 | 3 of 119 |
| Largest change of a probability per question: mean, 95th percentile | | 0.005, 0.02 | 0.06, 0.20 | | 0.007, 0.02 | 0.08, 0.31 |

q8 keeps the answers: the few that change are ones the model itself is unsure of. q4 (groups of 32, round to
nearest) moves one answer in eight on questions this hard and shifts probabilities by 0.06 to 0.08 on average, though
answers the model is confident of stay; on the 25 easy test decisions every pack gives the f16 answers (probabilities
within 0.003 at q8, 0.05 at q4). So f16 where it fits, q8 where memory is short, and q4 only where an unsure answer
is treated as unsure anyway. An AWQ-calibrated q4 of the decoder narrows the shift by a quarter to a third and
changes four fewer answers of the 300: better, not q8
([docs/decisions/0015](docs/decisions/0015-decision-models.md)).

## Speech recognition

A speech recognition model is served behind OpenAI's transcription API ([README](README.md#transcriptions)), its
realtime API ([README](README.md#realtime-transcription)), and (for Qwen3-ASR) as `input_audio` parts in chat. WAV, MP3
and FLAC at any sample rate. Audio longer than a piece is cut at quiet points and transcribed piece by piece: 30–35 s
energy-split chunks for Cohere Transcribe 2.0, or up to 20 minutes for Qwen3-ASR (capped by `--ctx`). Cohere
Transcribe 2.0 and 2.0 Nano also run a built-in 2-stage forced-alignment head (CTC + dilated Conv1d word-boundary head)
for 10 ms word/segment timestamps (`verbose_json`, `srt`, `vtt`, `timestamp_granularities[]`) and `transcript_mode`
(`verbatim` or `clean`).

### Cohere Transcribe 2.0

`CohereLabs/cohere-transcribe-2.0` (`cohere_asr_v2`, Apache-2.0, 2.15B parameters): a 48-layer Macaron FastConformer
encoder (`D=1280`, 8 heads, `hd=160`, QK-RMSNorm + RoPE, SwiGLU with `0.5×` residual scale, GLU + depthwise conv
`k=9` with folded BatchNorm, 8× Conv2d subsampling over 128 Slaney log-mel bins), an 8-layer Transformer decoder
(`D=1024`, GQA `8/4` self-attention, pre-cached MHA `8/8` cross-attention, SwiGLU, tied 16,384 vocab), and a built-in
2-stage alignment head (CTC at encoder layer 8 + 4-block dilated Conv1d + `GroupNorm(1)` word-boundary refiner at layer
24). Supports 14 languages (`ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh`) plus automatic language detection
when `language` is omitted, and `transcript_mode` (`verbatim` keeps disfluencies, `clean` removes them).

Serve (OpenAI `/v1/audio/transcriptions` + `/v1/realtime` WebSocket):

```bash
xpu-serve serve -hf CohereLabs/cohere-transcribe-2.0 --device GPU

# Standard JSON transcript (auto-detect language, or pass -F language=en)
curl -s http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@speech.wav -F language=en

# Word + segment timestamps (10 ms precision via built-in 2-stage alignment head)
curl -s http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@speech.wav -F language=en \
  -F response_format=verbose_json \
  -F "timestamp_granularities[]=word" \
  -F "timestamp_granularities[]=segment"

# Subtitles (SRT or WebVTT) and clean transcript mode
curl -s http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@speech.wav -F language=en -F transcript_mode=clean -F response_format=srt

# Server-Sent Events streaming (transcript.text.delta / transcript.text.done)
curl -sN http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@speech.wav -F language=en -F stream=true
```

One-shot CLI & benchmark:

```bash
xpu-serve run   -hf CohereLabs/cohere-transcribe-2.0 --device GPU --audio speech.wav --language en --format verbose_json
xpu-serve run   -hf CohereLabs/cohere-transcribe-2.0 --device GPU --audio speech.wav --language en --mode clean --format srt
xpu-serve bench -hf CohereLabs/cohere-transcribe-2.0 --device GPU --audio speech.wav --language en --timestamps --warmup 2 --runs 5
```

Measured on an Intel Arc Pro B60 (`xpu-serve bench`, p50 of 5 runs after 2 warmup; Kokoro-82M English speech, 8.43 s
single-chunk and 49.40 s multi-chunk energy-split):

| Setting | Clip | Total | RTF | Speed | Encode | Decode | Align (2-stage) | Weight VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `f16` (default) | 8.43 s (35 tok) | **91.8 ms** | **0.0109** | **91.8× real time** | 47.5 ms | 42.5 ms (`800 tok/s`) | — | 4.10 GiB |
| `f16` + word timestamps | 8.43 s (35 tok) | **109.2 ms** | **0.0130** | **77.1× real time** | 55.0 ms | 42.8 ms (`794 tok/s`) | 9.6 ms | 4.10 GiB |
| `f16` + word timestamps | 49.40 s (171 tok, 2 chunks) | **496.8 ms** | **0.0101** | **99.4× real time** | 229.3 ms | 220.5 ms (`771 tok/s`) | 43.6 ms | 4.10 GiB |
| `f32` + word timestamps | 8.43 s (35 tok) | 170.4 ms | 0.0202 | 49.4× real time | 86.9 ms | 73.0 ms (`466 tok/s`) | 8.3 ms | 8.19 GiB |

Parity: `f16` and `f32` on the Arc Pro B60 produce byte-identical transcripts and identical 2-stage word timestamps
(`0.000 s` max word start/end difference across all 22 words on the 8.43 s clip; exact auto-detect match when
`language` is omitted; 0 dropped words across 49.40 s energy-split chunk boundaries).

### Cohere Transcribe 2.0 Nano

`CohereLabs/cohere-transcribe-2.0-nano` (`cohere_asr_v2`, Apache-2.0, 456M parameters): the compact sibling of Cohere
Transcribe 2.0 with a 24-layer FastConformer encoder (`D=768`, 8 heads, `hd=96`, MLP `2304`), a 4-layer Transformer
decoder (`D=1024`, GQA `8/4`), and the same 2-stage alignment head (CTC at layer 8, word-boundary head at layer 18) in
under 0.9 GiB VRAM.

Serve, run & benchmark:

```bash
xpu-serve serve -hf CohereLabs/cohere-transcribe-2.0-nano --device GPU
xpu-serve run   -hf CohereLabs/cohere-transcribe-2.0-nano --device GPU --audio speech.wav --language en --format srt
xpu-serve bench -hf CohereLabs/cohere-transcribe-2.0-nano --device GPU --audio speech.wav --language en --timestamps --warmup 2 --runs 5
```

Measured on an Intel Arc Pro B60 (same 8.43 s and 49.40 s clips, p50 of 5 runs after 2 warmup):

| Setting | Clip | Total | RTF | Speed | Encode | Decode | Align (2-stage) | Weight VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `f16` (default) | 8.43 s (34 tok) | **50.0 ms** | **0.0059** | **168.3× real time** | 26.5 ms | 22.6 ms (`1,460 tok/s`) | — | 0.87 GiB |
| `f16` + word timestamps | 8.43 s (34 tok) | **72.8 ms** | **0.0086** | **115.7× real time** | 36.6 ms | 24.7 ms (`1,335 tok/s`) | 10.0 ms | 0.87 GiB |
| `f16` + word timestamps | 49.40 s (171 tok, 2 chunks) | **307.7 ms** | **0.0062** | **160.6× real time** | 142.4 ms | 121.4 ms (`1,400 tok/s`) | 41.9 ms | 0.87 GiB |
| `f32` + word timestamps | 8.43 s (34 tok) | 83.1 ms | 0.0099 | 101.4× real time | 34.8 ms | 39.1 ms (`845 tok/s`) | 7.9 ms | 1.74 GiB |

Parity: exact transcript and `0.000 s` max word-timestamp difference across `cpu-ref` fp32, SYCL `f32`, and SYCL `f16`
on Arc Pro B60.

### Qwen3-ASR-1.7B

`Qwen/Qwen3-ASR-1.7B` (`qwen3_asr`): an audio encoder (convolutions over the log-mel features, attention within
windows of 8 seconds) and a Qwen3 decoder; 30 languages and 22 Chinese dialects, found by the model or forced with
`language`. No timestamps (they need Qwen3-ForcedAligner, not supported yet).

Reference:

```bash
xpu-serve serve -hf Qwen/Qwen3-ASR-1.7B --device GPU
curl -s http://127.0.0.1:8080/v1/audio/transcriptions -F file=@speech.wav -F language=en
```

Optimized (its q8 pack: 1.5 times as fast as f16 at nearly the same word error rate; larger prefill steps for long
audio):

```bash
xpu-serve convert -hf Qwen/Qwen3-ASR-1.7B --out ~/models/Qwen3-ASR-1.7B-q8 --quant q8
xpu-serve serve ~/models/Qwen3-ASR-1.7B-q8 --device GPU --prefill-chunk 8192
```

- `"stream": "true"` in the form sends the text as it is decoded (`transcript.text.delta` events).
- q4 is faster still and transcribed every clip here, but in a 10-minute piece (`--ctx 32768`) it missed the end of
  the speech and began the clip again, until the reply's limit of 4,096 tokens; f16 and q8 stopped where the speech
  did. q8 is the safer pack for long pieces.

Measured on an Arc Pro B60 with the commands above (`--prefill-chunk 8192`, the default `--ctx`), through the API,
each request a clip the server had not seen (no cached prompt). Word error rate on LibriSpeech's 73 clips of
`hf-internal-testing/librispeech_asr_dummy` (481 s, 1,169 words; Whisper's English text normalizer on both sides);
the longer clips are those clips joined:

| | f16 | q8 | q4 |
|---|---|---|---|
| Word error rate | 3.34 % | 3.51 % | 4.11 % |
| A clip of 6.6 s on average (median) | 235 ms | 157 ms | 118 ms |
| All 73 clips, one after another | 20.2 s (24x real time) | 13.2 s (36x) | 10.2 s (47x) |
| 33 s clip | 1.42 s | 0.92 s | 0.70 s |
| 120 s clip | 4.79 s | 3.01 s | 2.31 s |
| 600 s clip (two pieces) | 24.6 s (24x) | 15.8 s (38x) | 12.2 s (49x) |
| First streamed text: 33 s / 120 s / 600 s | 149 / 351 / 926 ms | 160 / 361 / 986 ms | 157 / 365 / 985 ms |
| Decode (a 120 s clip's reply) | 79 tok/s | 133 tok/s | 182 tok/s |
| GPU memory, the 600 s clip | 7.6 GB | 5.8 GB | 5.1 GB |

Where a 600 s clip's time goes (q8): the encoder 0.52 s (75 windows of 8 s: 8 a run, then one a run), prefill of
7,837 prompt tokens 0.86 s, decoding 1,786 tokens 14.1 s, the log-mel features about 0.08 s on the CPU. The first text
comes after the first piece's encoder and prefill.

Checked against transformers' Qwen3-ASR in fp32: log-mel features, the encoder's rows, the prompt, last-token logits
and greedy text, on LibriSpeech clips of 6 to 120 s (one to fifteen windows) and synthetic ones; f32 on the GPU:
every greedy token equal; f16: logits cosine 0.999997 or more, every greedy token equal.

Realtime (`/v1/realtime`, q8, LibriSpeech read aloud at real time in 100 ms pieces): with the server's VAD a turn ends
500 ms (`silence_duration_ms`) after the speech does; from then, the first text about 50 ms and the whole
transcript 130 to 250 ms later for turns of 3 to 7 s. With the client committing at the end of the speech instead:
first text 55 to 150 ms after the commit, the whole transcript 145 to 345 ms after it for 5 to 12 s of speech, 780 ms
for 29 s.

### Qwen3-ASR-0.6B

`Qwen/Qwen3-ASR-0.6B` (`qwen3_asr`): the same model, smaller (a 1,024-wide decoder), served the same way.

```bash
xpu-serve serve -hf Qwen/Qwen3-ASR-0.6B --device GPU --prefill-chunk 8192
```

Measured as Qwen3-ASR-1.7B, at f16: word error rate 3.93 %; a clip of 6.6 s in 107 ms (median), all 73 clips in 9.4 s
(51x real time); 33 s in 0.68 s, 120 s in 2.30 s, 600 s in 12.0 s; first streamed text after 111 / 266 / 776 ms;
decode 167 tok/s. At f16 it is about as fast as the 1.7B's q4, with a lower word error rate.

## Omni models

### Qwen3-Omni-30B-A3B-Instruct

`Qwen/Qwen3-Omni-30B-A3B-Instruct` (`qwen3_omni_moe`): its thinker, Qwen's audio encoder, Qwen3-VL's vision tower
and a Qwen3 mixture-of-experts decoder (48 layers, 128 experts, 8 a token, 3B active). Text, audio (`input_audio`
parts: WAV, MP3 or FLAC) and images (`image_url` data URLs) in, text out, tool calls (JSON, the `qwen3` dialect).
Video and speech out are not supported yet: the talker the checkpoint holds is not read ([decision
0025](docs/decisions/0025-qwen3-omni.md)). The other releases of the thinker (`-Thinking`, `-Captioner`) are the same
model type.

The checkpoint is 70.5 GB in bf16: on a 24 GB card it runs as a q4 pack, its encoders at q8 (`--scope all`):

```bash
xpu-serve convert -hf Qwen/Qwen3-Omni-30B-A3B-Instruct --out ~/models/Qwen3-Omni-30B-A3B-q4 --quant q4 --scope all
xpu-serve serve ~/models/Qwen3-Omni-30B-A3B-q4 --device GPU --image-max-pixels 1048576
```

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "input_audio", "input_audio": {"data": "'"$(base64 -w0 speech.flac)"'", "format": "flac"}},
    {"type": "text", "text": "Describe the speaker and summarize what they say."}]}]
}'
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$(base64 -w0 photo.jpg)"'"}},
    {"type": "text", "text": "What is in this picture?"}]}]
}'
```

- The device holds 19.6 GB of weights: the thinker (18.3 GB), the vision tower (0.67 GB) and the audio encoder
  (0.66 GB), the encoders at q8. The pack (26 GB) also keeps the talker and Code2Wav, for when they are read.
- `--image-max-pixels 1048576` resizes an image to at most a megapixel, about 1,000 tokens: the checkpoint's own
  bound is 12.8 megapixels (12,544 tokens), which a 24 GB card does not hold beside the weights and whose vision tower
  takes seconds (its attention spans every patch of the image). At the default `--ctx 8192` and that bound, a
  2048 x 2048 photo peaked at 23.3 GB. Without the encoders' q8 (the default `--scope`, encoders in f16) a megapixel
  image peaked at 24.1 GB and the same photo at its full size ran the card out of memory. The f16 tower is the more
  faithful one: its rows against transformers' at cosine 0.99999, the q8 tower's at 0.991 to 0.997 (the answers
  below were right with both).
- Text and audio alone: `--no-vision` frees the vision tower, and up to `--ctx 16384` fits.
- Sampling defaults: greedy (its generation_config.json sets only the talker's).

Measured on an Arc Pro B60 (q4):

| Prompt | 512 | 2,048 | 4,096 | 8,000 | 16,000 |
|---|---|---|---|---|---|
| Prefill | 1,028 tok/s | 1,546 tok/s | 1,473 tok/s | 1,282 tok/s | 1,003 tok/s |
| Decode | 64 tok/s | 65 tok/s | 58 tok/s | 50 tok/s | 41 tok/s |

| Image | Tokens | Vision tower | The whole answer |
|---|---|---|---|
| a 640 x 360 invoice: "Read the invoice number and the total." | 239 | 70 ms | 0.95 s, both read right |
| the Hugging Face docs' cat photo | 648 | 0.30 s | 1.4 s: "a Pallas's cat, also known as a manul" |
| the same at 2048 x 2048, resized to a megapixel | 1,043 | 0.73 s | 3.0 s |
| the same at 2048 x 2048, not resized (no `--image-max-pixels`) | 4,114 | 9.1 s | 13.5 s |

A short chat decodes at about 70 tok/s. Asked about LibriSpeech's first clip ("What is said in this audio?") it
quoted it word for word in 1.6 s; asked to describe a 12 s clip's speaker and summarize it, it wrote 85 tokens in
2.0 s. A prompt of a few hundred tokens takes 0.5 to 0.75 s to prefill, about what 512 tokens do: a mixture of
experts reads nearly every expert for any step of more than a few tokens.

Checked against transformers' thinker on the original weights, asked about two LibriSpeech clips and a text prompt:
on cpu-ref in f32, the log-mel features, the encoder's rows (cosine 1, within 8.6e-7) and every greedy token equal;
last logits within 1.5e-5 but for the 12 s clip's, cosine 0.99939, the amount transformers' own float32 differs from
its float64 on that prompt (a router's top-8 decided within float32 rounding). Asked to describe the cat photo and the
invoice: the processor's patches within 6e-8, the vision tower's rows and the last logits at cosine 1, every greedy
token equal. The q4 pack on the GPU: the audio encoder's rows cosine 1, last logits cosine 0.967 to 0.986 with the same
top token; its answers are worded otherwise from the first tokens on (both correct).

## Document OCR

### Granite Docling V2 2B

`ibm-granite/granite-docling-v2-2b` (`granite_docling`, Apache-2.0, 2.2B model / 2.68B stored weights including
separate `lm_head` and 3 MTP heads): converts document page images into **DocLang** XML (headings, reading-order text,
`<location value="..."/>` 512×512 bounding boxes, `<otsl>` tables, LaTeX formulas, code, and picture captions) and
clean Markdown via `POST /v1/ocr`.

Architecture: 27-layer SigLIP-style vision tower (`D=1152`, 16 heads, `hd=72`, 512×512 tiles of 16×16 patches with
aspect-ratio optimal tiling `1..32` / spread rule up to `54` tiles + 512×512 global thumbnail), `pixel_shuffle(2)`
coarse connector (`256` tokens/tile) with fixed 2D sinusoidal `[columns | rows]` position embeddings and 3 DeepStack
mergers tapped at layers `[8, 16, 24]`, feeding a 24-layer Granite 4.0 decoder (`D=2048`, GQA `16/4`, `hd=128`,
SwiGLU `8192`, `embedding_multiplier=12`, `attention_multiplier=1/128`, `residual_multiplier=0.22`,
`logits_scaling=8.0`, with exact `1/64` SwiGLU `down_proj` prescaling to prevent `f16` GEMM prefill overflow).

**Serve & CLI:**

```bash
# Serve directly from Hugging Face (f16, ~5.6 GiB VRAM at 16k context)
xpu-serve serve -hf ibm-granite/granite-docling-v2-2b --device GPU --ctx 16384

# Single-page CLI extraction (raw DocLang on stdout)
xpu-serve run -hf ibm-granite/granite-docling-v2-2b --device GPU --ctx 16384 \
  --image page.png --prompt "<doclang>" --temperature 0 --max-tokens 4096
```

**OCR API (`POST /v1/ocr` — Mistral OCR schema + multipart):**

```bash
# Standard Mistral OCR JSON (returns pages[0].markdown, pages[0].doctags, dimensions, usage_info)
IMG_B64=$(base64 -w0 page.png)
curl http://localhost:8080/v1/ocr \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"granite-docling-v2-2b\",\"document\":{\"type\":\"image_url\",\"image_url\":\"data:image/png;base64,$IMG_B64\"}}"

# Multipart file upload shorthand (plus optional task prompts)
curl -F "file=@page.png" http://localhost:8080/v1/ocr
curl -F "file=@page.png" -F "prompt=<doclang> [<table>]" http://localhost:8080/v1/ocr
curl -F "file=@page.png" -F "prompt=<doclang> [<detailed>]" http://localhost:8080/v1/ocr
```

Supported Granite Docling V2 task prompts: `<doclang>` (full page), `<doclang> [<table>]`,
`<doclang> [<table>, <formula>]`, `<doclang> [<ocr>, <layout>]`, `<doclang> [<detailed>]` (adds picture descriptions).
Standard OpenAI/vLLM clients can also call `POST /v1/chat/completions` with `image_url` data URLs.

**Measured on Arc Pro B60** (`docling_technical_report_p1.png`, `1224×1584`, `13` tiles = `3,368` prompt tokens,
`564` output tokens, `--ctx 16384`, oneAPI 2026.2):

| Precision | Vision encode (13 tiles) | Prefill (`3,368` tok) | Decode (`564` tok) | Total page | VRAM (`16k` ctx) | Parity |
|---|---|---|---|---|---|---|
| **`f16` (default)** | **`475–489 ms`** (`37 ms`/tile) | **`6,873–7,755 tok/s`** (`0.43–0.49 s`) | **`98.4–98.6 tok/s`** (`5.71 s`) | **`6.63 s`** | **`5.6 GiB`** (`0.9` vis + `3.8` dec + `0.8` KV) | 100% token-exact vs `f32` & `cpu-ref` |
| `f32` (`--precision f32`) | `1,808 ms` (`139 ms`/tile) | `2,372 tok/s` (`1.42 s`) | `53.3 tok/s` (`10.6 s`) | `13.8 s` | `11.7 GiB` | exact reference |

## Embedding models

A sentence-transformers checkpoint, served behind OpenAI's embeddings API
([README](README.md#embeddings)). f16 only: `convert` writes no pack of an embedding model. `xpu-serve bench -hf
<org/name>` reports the latency of one text at several lengths and the throughput of a batch; `run -hf <org/name>
--prompt "..."` prints one embedding.

### all-MiniLM-L6-v2

`sentence-transformers/all-MiniLM-L6-v2` (`bert`). Mean pooling, normalized; inputs of up to 256 tokens.

```bash
xpu-serve serve -hf sentence-transformers/all-MiniLM-L6-v2 --device GPU
curl -s http://127.0.0.1:8080/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input": ["What is a GPU?", "A graphics processing unit runs many threads at once."]}'
```

Measured: 1.9 ms per text (16 to 256 tokens); 651 texts/s of 128 tokens.

Checked against sentence-transformers in fp32 on 15 texts up to 256 tokens: the same token ids from the text;
embeddings within 1 - cosine 3.4e-7 (GPU f16), 4e-13 (GPU f32).

### bge-small-en-v1.5

`BAAI/bge-small-en-v1.5` (`bert`). CLS pooling, normalized; inputs of up to 512 tokens.

```bash
xpu-serve serve -hf BAAI/bge-small-en-v1.5 --device GPU
curl -s http://127.0.0.1:8080/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input": ["What is a GPU?", "A graphics processing unit runs many threads at once."]}'
```

```json
{"object": "list", "model": "BAAI/bge-small-en-v1.5",
 "data": [{"object": "embedding", "index": 0, "embedding": [0.0113, 0.0305, -0.0081, ...]},
          {"object": "embedding", "index": 1, "embedding": [-0.0246, -0.0259, 0.0025, ...]}],
 "usage": {"prompt_tokens": 20, "total_tokens": 20}}
```

(Its answer on an Arc Pro B60, 384 values each, shortened and rounded here.)

Measured: 1.9 ms per text of 16 tokens, 2.1 ms at 128, 5.3 ms at 512; 471 texts/s of 128 tokens.

Checked as all-MiniLM-L6-v2 on 15 texts up to 512 tokens: 6.9e-8 (f16), 5e-13 (f32).

### nomic-embed-text-v1.5

`nomic-ai/nomic-embed-text-v1.5` (`nomic_bert`). Mean pooling, not normalized; inputs of up to 8,192 tokens. It
expects its task prefixes in the text (`search_query: `, `search_document: `).

```bash
xpu-serve serve -hf nomic-ai/nomic-embed-text-v1.5 --device GPU
curl -s http://127.0.0.1:8080/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input": ["search_query: What is a GPU?", "search_document: A graphics processing unit runs many threads at once."]}'
```

Measured: 2.0 ms per text of 16 tokens, 3.1 ms at 128, 9.6 ms at 512, 627 ms at 8,192; 306 texts/s of 128 tokens.

Checked as all-MiniLM-L6-v2, with its own modeling code, on 16 texts up to 8,192 tokens: 5.4e-7 (f16), 1.1e-10
(f32).

## Text to image

A diffusers pipeline served behind OpenAI's images API ([README](README.md#images)).

### Qwen-Image 2.1

`Qwen/Qwen-Image-2.1` (QwenImage21Pipeline, Qwen Research License): a 7B single-stream DiT, stock Qwen3-VL-8B-Instruct as
its text encoder, a VAE that decodes RGBA at 16 times the latent grid. 33 GB in bf16, 31 GB on the device at f16: the
denoiser and the decoder (14.7 GB) on one 24 GB card, the text encoder (16.4 GB) on a second.

```bash
xpu-serve serve -hf Qwen/Qwen-Image-2.1 --device GPU.0 --text-encoder-device GPU.1
curl -s http://127.0.0.1:8080/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"prompt": "A lighthouse on a cliff in a storm at dusk, oil painting", "size": "1024x1024", "seed": 7}'
xpu-serve run -hf Qwen/Qwen-Image-2.1 --device GPU.0 --text-encoder-device GPU.1 --size 1536x1024 \
  --prompt "A koi pond at night seen from above, ukiyo-e woodblock print" --out koi.png
xpu-serve bench -hf Qwen/Qwen-Image-2.1 --device GPU.0 --text-encoder-device GPU.1 --size 1024x1024 --runs 2
```

Defaults are the pipeline's: 1024 x 1024, 40 steps, no guidance (`true_cfg_scale` with a `negative_prompt` turns it
on and runs each step twice).

Measured on two Arc Pro B60s (b60-dgpu, 2026-11-30, before the long-attention kernel; the text encoder on the
second), a 1024 x 1024 image of 40 steps: 73.2 s (text encoder 0.15 s, prefix 0.24 s, 1.73 s a flow step, decoder
3.8 s). For scale, on the same cards:
diffusers 0.42 in bf16 on one B60, 48 s (1.19 s a step, decoder 0.7 s); vLLM-Omni 0.34 with both B60s (tensor
parallel 2, its text encoder too), 54.5 s; 2048 x 2048, 240 s.

Checked against diffusers 0.42 in float32 on the CPU (`tests/parity/image/qwen_image_reference.py`), 256 x 256 and
384 x 256, 2 to 4 steps, one case with guidance: the prompt's tokens identical, the first step's velocity cosine
1.0000 (max |diff| 0.010) and the decoder's image cosine 1.0000 at f16, latents end to end cosine 0.99998 to 1.0000,
RGBA bytes mean |diff| 0.02 to 0.38. On a tiny pipeline of the same code (two layers, random weights) at f32 the
bytes are identical.

#### Qwen-Image 2.1 GGUF

The default way to serve it on one 24 GB card, as llama.cpp serves a GGUF model:

```bash
xpu-serve serve -hf unsloth/Qwen-Image-2.1-GGUF:Q8_0 --device GPU.0
xpu-serve run -hf unsloth/Qwen-Image-2.1-GGUF:Q8_0 --device GPU.0 --prompt "A red fox asleep in snow" --out fox.png
xpu-serve bench -hf unsloth/Qwen-Image-2.1-GGUF:Q8_0 --device GPU.0 --size 2048x2048 --steps 2 --runs 2
```

unsloth's file is the DiT alone, without even its config, so `-hf` finds the rest of the pipeline the first time and
imports it into xpu-serve's cache once (`~/.cache/xpu-serve/packs/models--unsloth--Qwen-Image-2.1-GGUF/<commit>/`):

- the pipeline its repository's model card names as `base_model`, `Qwen/Qwen-Image-2.1`: its VAE, processor,
  scheduler and configs (1.3 GB), none of the release's DiT or text encoder weights;
- the text encoder from `unsloth/Qwen3-VL-8B-Instruct-GGUF` at the DiT file's quantization, else its Q8_0 (the
  release's text encoder is stock Qwen3-VL-8B-Instruct, its tensors as released; the import checks the file's
  metadata against the release's text_config). For `:Q8_0` that is `Qwen3-VL-8B-Instruct-Q8_0.gguf`.

`--text-encoder <file.gguf | org/name[:QUANT]>` names another text encoder file (unsloth's model card suggests
`unsloth/Qwen3-VL-8B-Instruct-GGUF:UD-Q4_K_XL` beside a 4-bit DiT), `--base <dir | org/name>` another pipeline. A DiT
file on disk works the same way with `--base` (the text encoder's file is taken from beside it):

```bash
xpu-serve serve ~/models/qi-gguf/qwen-image-2.1-Q8_0.gguf --base Qwen/Qwen-Image-2.1 --device GPU.0
xpu-serve convert -hf unsloth/Qwen-Image-2.1-GGUF:Q8_0 ~/models/qwen-image-q8   # the same pipeline, in a folder
```

Measured on b60-dgpu (2026-12-02), starting from an empty cache: the first `run -hf unsloth/Qwen-Image-2.1-GGUF:Q8_0`
downloaded 16.7 GB (the DiT 7.2, the text encoder 8.2, the release's VAE and configs 1.3), imported them and made its
image in 552 s in all; the next `serve` listened after 16 s and served its first image once its warm-up had run (one
1024 x 1024 image, 42 s). The image is bit-identical to the one of the pipeline `convert` makes from the same three
files by hand, and `convert -hf` writes the same files as the cache's pack. Without a quantization (`-hf
unsloth/Qwen-Image-2.1-GGUF`) it takes Q4_K_M, as llama.cpp does, and the text encoder's Q4_K_M with it (a step 1.04 s
at 1024 x 1024; LPIPS 0.086 against bf16, where Q8_0 is 0.007, so `:Q8_0` is the recipe's).

The pack is 17.7 GB (the DiT 7.2, the text encoder 8.2, the VAE 1.3 at fp32); on the device 15.4 GB of weights (the
DiT 7.1 GiB, the text encoder 7.5, the decoder 0.5). Measured on one Arc Pro B60 (2026-12-01), 40 steps:

| Size | A flow step | Decoder | The image | vLLM-Omni 0.34, two B60s |
|---|---|---|---|---|
| 1024 x 1024 | 1.02 s | 0.56 s | 42.2 s | 54.5 s |
| 1536 x 1024 | 1.61 s | 0.90 s | about 65.4 s | 83 s |
| 2048 x 2048 | 5.41 s | 2.7 s | 219.6 s | 240 s |

Every size up to 2528 x 1696 fits the one card: the decoder's up blocks run over windows of rows sized to the memory
left (decision 0042); at 2048 x 2048 the device peaks at 22.5 of its 23.1 GB. Against the release at f16 with the
same seed and prompt (two cards): PSNR 43.3 dB, mean |pixel difference| 0.47 of 255. How each change got there, and
the kernels compared on the way, are below.

#### Qwen-Image 2.1 speed: each change and the comparisons behind it

All on b60-dgpu (Arc Pro B60, driver 25.44, oneAPI 2026.2), the Q8_0 pipeline on one card unless named. A step and
the decoder are p50s of `xpu-serve bench --steps 2 --runs 2 --warmup 1`; an image is a 40-step `run`.

| Commit | Change | Step 1024² | Step 2048² | Decoder 1024² / 1536x1024 / 2048² | Image 1024² / 2048² |
|---|---|---|---|---|---|
| e57c4bc | GGUF import (FlashKernel attention, decoder whole) | 1.78 s | 17.8 s | 3.7 s / device lost / device lost | 75.1 s / - |
| 70cacab | decoder in windows of rows, a device-memory guard | 1.81 s | 17.8 s | 3.3 / 9.7 / 29.4 s | 75 s / about 750 s |
| 25a7a76 | long attention on the matrix engines | 1.17 s | 6.31 s | 3.3 / 9.7 / 29.4 s | 50.9 s / about 282 s |
| d4ff48d | decoder: channel norms in place, stage hand-offs on the device | 1.18 s | 6.32 s | 2.1 / 3.4 / 10.6 s | about 49.5 s / about 263 s |
| 81484bf | decoder: convolutions on the matrix engines, upsampling fused | 1.18 s | 6.28 s | 0.56 / 0.90 / 2.7 s | 48.2 s / 254.7 s |
| ad8ae82 | the step's values in f16 between matrix-engine kernels (`Graph::min_tokens`) | 1.02 s | 5.41 s | 0.56 / 0.90 / 2.7 s | 42.2 s / 219.6 s |

References on the same cards: diffusers 0.42 in bf16 on one B60, 48 s at 1024² (1.19 s a step, its decoder 0.7 s);
vLLM-Omni 0.34 on both B60s (tensor parallel 2, VAE tiling), 54.5 s at 1024², 83 s at 1536x1024, 240 s at 2048².

**Attention over the image's tokens** (32 heads at head_dim 128, every query over every key; q and out f32, k and v
f16; median of 10 launches). Two kernels were written side by side against FlashKernel, built standalone from the
repo; the first is in the repo (`sycl_long_attention.cpp`):

| T, N | FlashKernel (8 rows a sub-group) | K Q^T, O split between sub-group pairs | K/V staged in SLM, a 3-buffer ring |
|---|---|---|---|
| 4096, 4109 | 22.5 ms, 12.3 TFLOPS | 4.27 ms, 64.6 | 4.14 ms, 66.6 |
| 4096, 4608 | 25.4 ms, 12.2 | 4.61 ms, 67.0 | 4.57 ms, 67.6 |
| 6144, 6157 | 49.3 ms, 12.6 | 9.25 ms, 67.0 | 9.17 ms, 67.6 |
| 16384, 16397 | 421 ms, 10.4 | 62.9 ms, 70.0 | 60.2 ms, 73.1 |

The SLM ring also takes head_dim 64 and 80 and runs f16 q at 67.9 TFLOPS (the other 50.8), at 64 KB of local memory
a work-group against 34 KB; 3% at 2048² was not worth its split barrier. Both match FlashKernel's error against fp64
and are bit-identical run to run.

**The VAE decoder's convolutions** (x f32, weights f16, TFLOPS = 2 k² C O H W / time; the up2 columns read the input
at half the size). The patch path is sycl_conv.cpp (im2col + oneMKL) in the engine; the SLM kernel is in the repo
(`sycl_conv_xmx.cpp`), the other read x by 2D block loads straight from global memory:

| C x H x W -> O | patches + oneMKL | SLM-staged rows, 1024 / up2 / 2048 / up2 | 2D loads, 1024 / up2 / 2048 / up2 |
|---|---|---|---|
| 144 x 1024² -> 144 | 94 ms, 4.1 | 61.6 / 64.1 / 56.7 / 63.6 | 66.6 / 64.8 / 52.1 / 65.6 |
| 288 x 512² -> 288 | 46 ms, 8.5 | 74.8 / 78.8 / 74.9 / 80.7 | 72.8 / 79.7 / 74.4 / 81.6 |
| 288 x 1024² -> 288 | 182 ms, 4.2 | 74.9 / 80.4 / 71.0 / 79.5 | 74.6 / 81.8 / 53.0 / 81.5 |
| 288 x 1024² -> 144 | 166 ms, 2.3 | 66.4 / 81.2 / 62.8 / 78.9 | 68.9 / 71.4 / 49.8 / 72.0 |
| 576 x 256² -> 576 | 25 ms, 15 | 79.5 / 88.2 / 77.2 / 88.7 | 69.1 / 82.8 / 71.0 / 83.6 |
| 1152 x 128² -> 1152 | 15 ms, 26 | 84.4 / 88.9 / 84.0 / 90.7 | 59.7 / 63.2 / 61.4 / 77.1 |
| 576 x 512² -> 576 | 101 ms, 15 | 77.0 / 89.1 / 79.4 / 88.5 | 70.1 / 84.0 / 71.7 / 83.5 |
| 576 x 512² -> 288 | 91 ms, 8.5 | 78.1 / 88.5 / 78.1 / 88.5 | 66.7 / 83.4 / 70.0 / 86.8 |
| 1152 x 256² -> 1152 | 58 ms, 27 | 84.3 / 91.1 / 80.2 / 88.4 | 61.4 / 77.7 / 58.2 / 75.6 |
| 144 x 1024² -> 4 (conv_out) | 76 ms | 1.77 / 1.24 / 6.55 / 3.74 ms | 1.70 / 0.93 / 6.53 / 3.52 ms |

At 2048² an f32 channel is 2^24 bytes, the limit of a 2D block message's pitch: both kernels fall back there (the
2D-load one to a half-plane kernel, hence its 50 to 53). Both are bit-identical run to run with errors of x rounded to
f16 (2e-4 to 2.6e-4 of the largest output).

**The DiT's matmuls** at 2048² (M = 16384 tokens, f16, random data, median of 8): oneMKL 92 to 94 TFLOPS on 4096 x
4096 and 12288 x 4096, but 56 on the MLP's down projection (N 4096, K 12288: 29.5 ms; splitting N or M does not help);
the repo's packed GEMM (sycl_packed_gemm.cpp) runs that one at 78.7 TFLOPS (21.0 ms) and the others at 79 to 85. In
the engine the Q8_0 weights are dequantized each call (and x is f16 since ad8ae82). Tried and not kept: the down
projection on the packed GEMM, its weight dequantized and packed each call (2.8 ms of packing): a 2048² step went 5.41
-> 5.94 s in the engine although the kernel alone measured faster.

**Hand-offs through the host** (before d4ff48d): this box's PCIe link moves 1 GiB host to device in 302 ms pinned and
390 ms pageable, device to host in 375 and 400 to 900 ms, so a 2048² decode spent 13 of its 23.5 s moving its stages'
maps.

What each of unsloth's DiT files keeps, measured with diffusers on one B60 (1024 x 1024, 40 steps, 4 prompts, a seed,
LPIPS against bf16; the same weights computed in fp16 instead of bf16 differ by 0.011): F16 (14.2 GB) 0.005, Q8_0
(7.6 GB) 0.007, Q6_K_XL 0.011, Q6_K 0.013, Q5_K_M 0.024, Q5_K_S 0.062, Q4_K_M (4.2 GB) 0.086, Q3_K_M 0.178, Q2_K
(2.5 GB) 0.348, its lettering broken. Any of them imports the same way.

### Ideogram 4.6 dev (NF4)

`ideogram-ai/Ideogram-4.6-dev-nf4` (`Ideogram46Pipeline`, gated — accept the Ideogram 4.6 license on Hugging Face and
set `HF_TOKEN`): a CFG-free 12-step single-stream bidirectional DiT (34 layers, 18 heads × `head_dim=256`, interleaved
3-axis MRoPE, resolution-shifted logit-normal schedule), Qwen3-VL 8B text encoder (13 tapped layers interleaved into
53,248-dim conditioning), and `AutoencoderKLFlux2` encoder + decoder (`32` latent channels, 2×2 output patches, 4×4
reference patches) with native C++ `diff_snapback`. Runs both **text-to-image** and **multi-reference image editing** on
a single 24 GB GPU via native `BlockFormat::NF4` (`10.2 GiB` VRAM total: `4,914 MiB` text encoder + `5,422 MiB` DiT +
`159 MiB` VAE encoder/decoder).

Only the compact NF4 release (`10.7 GB`, optional `magic_prompt_lora/` skipped by `-hf`) is supported; passing
`-hf ideogram-ai/Ideogram-4.6-dev` or `-hf ideogram-ai/Ideogram-4.6-dev-fp8` (or full `https://huggingface.co/...` URLs)
automatically redirects to `ideogram-ai/Ideogram-4.6-dev-nf4` with a warning.

```bash
# Serve directly from Hugging Face (set HF_TOKEN for the gated repo)
xpu-serve serve -hf ideogram-ai/Ideogram-4.6-dev-nf4 --device GPU.0

# 1. Text-to-image (OpenAI POST /v1/images/generations)
curl -s http://127.0.0.1:8080/v1/images/generations -H 'Content-Type: application/json' -d '{
  "prompt": "A vintage movie poster for a cozy cafe with bold gold typography reading XPU SERVE COFFEE",
  "size": "1024x1024", "num_inference_steps": 12, "seed": 42
}' | python3 -c 'import json,sys,base64; open("poster.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'

# 2. Image editing — standard multipart (OpenAI POST /v1/images/edits)
curl -s http://127.0.0.1:8080/v1/images/edits \
  -F "image=@fox.png" \
  -F "prompt=Put a cozy knitted bright red wool scarf around the fox neck, keeping everything else the same" \
  -F "num_inference_steps=12" -F "seed=7" \
  | python3 -c 'import json,sys,base64; open("fox_edit.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'

# 3. Image editing — JSON base64 data URL (1 or more reference images)
IMG_B64=$(base64 -w0 fox.png)
curl -s http://127.0.0.1:8080/v1/images/edits -H 'Content-Type: application/json' \
  -d "{\"prompt\":\"Add a small knitted blue winter beanie hat\",\"images\":[\"data:image/png;base64,$IMG_B64\"],\"num_inference_steps\":12}" \
  | python3 -c 'import json,sys,base64; open("fox_beanie.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'

# 4. One-shot CLI (text-to-image and editing with --image)
xpu-serve run -hf ideogram-ai/Ideogram-4.6-dev-nf4 --device GPU.0 --size 1024x1024 --steps 12 --seed 42 \
  --prompt "A vibrant red fox sitting in snowy pine forest" --out fox.png
xpu-serve run -hf ideogram-ai/Ideogram-4.6-dev-nf4 --device GPU.0 --image fox.png --steps 12 --seed 7 \
  --prompt "Put a cozy knitted bright red wool scarf around the fox neck" --out fox_edit.png
```

Measured on one Arc Pro B60 (`b60-dgpu`, driver 25.44, oneAPI 2026.2, `10.2 GiB` VRAM, 12 steps):

| Mode | Size | Text encode | Prefix / Ref VAE | 12 DiT steps (per step) | VAE decode (+ snapback) | Total |
|---|---|---|---|---|---|---|
| Text-to-image | 512 × 512 | 1.66 s | 4 ms | 7.26 s (0.61 s) | 0.37 s | **9.29 s** |
| Image edit (1 ref) | 512 × 512 | 1.62 s | 0.29 s | 7.40 s (0.62 s) | 0.35 s | **9.66 s** |
| Text-to-image | 1024 × 1024 | 2.72 s | 6 ms | 30.76 s (2.56 s) | 0.85 s | **34.34 s** |

## Text to speech

A text-to-speech model served behind OpenAI's speech API as vLLM-Omni serves it ([README](README.md#speech)).

### Fish Audio S2 Pro

`fishaudio/s2-pro` (fish_qwen3_omni, Fish Audio Research License: research and non-commercial use): a 4B Qwen3
backbone that picks a frame's semantic code (or the end of the speech) over the text, a 4-layer code predictor (0.4B)
that picks the frame's nine residual codes, and Fish's DAC codec (10 codebooks, 21.5 frames a second, 2048 samples
each at 44.1 kHz). Speaker tags (`<|speaker:0|>`, `<|speaker:1|>`) and free-form delivery tags (`[laughing]`,
`[whisper]`, `[pause]`) go in the text. Voice cloning reads a clip of at most 30 s and its transcript, one for each
speaker if wanted.

```bash
xpu-serve serve -hf ggml-org/s2-pro-GGUF --device GPU.0           # its Q8_0 and mmproj-s2-pro-BF16 (6.3 GB)
xpu-serve serve -hf ggml-org/s2-pro-GGUF:BF16 --device GPU.0      # its BF16 and the same mmproj (10.1 GB)
xpu-serve serve -hf fishaudio/s2-pro --device GPU.0               # the release: safetensors and codec.pth (11 GB)
xpu-serve run -hf ggml-org/s2-pro-GGUF --prompt "Hello! [laughing] It is a sunny day." --out hello.wav
xpu-serve run -hf ggml-org/s2-pro-GGUF --prompt "Now in your voice." --voice-audio me.wav --voice-text "What I said."
xpu-serve bench -hf ggml-org/s2-pro-GGUF --device GPU.0 --runs 3
curl -s http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "<|speaker:0|>Did you remember the bread? <|speaker:1|>Of course [laughing] it is here."}' -o d.wav
curl -sN http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "Streamed as it is made.", "stream": true, "response_format": "pcm"}'      # speech.audio.* events
curl -s http://127.0.0.1:8080/v1/audio/voices -F audio_sample=@me.wav -F consent=me -F name=me \
  -F ref_text="What I said."
curl -s http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "Cloned by name.", "voice": "me"}' -o me.wav
# a voice per speaker: entry i is <|speaker:i|>'s (an uploaded voice, or a clip with its transcript; null for none)
curl -s http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' -d '{
  "input": "<|speaker:0|>Did you bring the map?\n<|speaker:1|>It is in my bag.",
  "voice": ["me", "default"], "ref_audio": [null, "data:audio/wav;base64,..."], "ref_text": [null, "Her words."]}'
```

- **Both forms, the same model.** The release is read in place: the backbone and the predictor from its safetensors,
  the codec from `codec.pth` (a PyTorch checkpoint, read without Python: its weight norms folded, its quantizer's
  projections folded into tables, its transposed convolutions laid out as their phases). ggml-org's GGUF files are
  imported into a pack (`qwen3` with the speech tokens, the mmproj's code predictor and codec): every one of the
  pack's 950 tensors equals the release's within bfloat16's rounding (the worst 0.35 % of a tensor's peak),
  llama.cpp's reorderings undone or followed (q and k rows in rotate-half order: the model rotates that way, said in
  config.json). `-hf ggml-org/s2-pro-GGUF` takes Q8_0 (no Q4_K_M there, as llama.cpp's `-hf` picks).
- **Sampling, as vLLM-Omni's deployment sets it**: temperature 0.8, top-p 0.9, top-k 30 for the backbone's token
  and for the predictor's codes (the predictor reads the 1024 entries of the residual codebooks), no repetition
  penalty, seed 42 when a request names none: the same text gives the same audio, byte for byte. A request changes
  them with `temperature`, `repetition_penalty`, `seed` and `extra_params` (`top_p`, `top_k`); temperature 0 picks
  the largest logit.
- **The prompt is vLLM-Omni's** (the same token ids): a system turn "convert the provided text to speech" (with a
  reference: its transcript, speaker tag added, and the clip's frames between `<|audio_start|>` and `<|audio_end|>`),
  the text as the user turn, then `<|voice|>`. A control token other than a speaker tag or a phoneme marker is
  refused by name.
- **Streaming is exact.** The codec's first part (its tables and an 8-layer transformer, causal within 128 frames)
  runs over the new frames through KV slots; its convolutions over windows of 26 latent rows, 16 new ones and 10
  before them, past their receptive field (9.15 rows): audio made in pieces is the audio made at once, and a streamed
  reply's bytes are the whole reply's. Each piece holds 16 frames (0.74 s), so it is made (16 frames and a codec
  run, about 0.65 s from Q8_0) before the one before it has played: a player that starts 100 ms after the first
  piece never waits (`bench` reports those waits). With pieces of 54 frames after a first one of 8, the second piece
  took 2 s to make while the first played 0.37 s: one audible gap near the start.
- **A voice per speaker.** `<|speaker:0|>` and `<|speaker:1|>` ask for another voice, but without a reference the
  model picks the voices itself and mostly keeps one: in a four-turn dialogue a second voice came out for 1 of 13
  seeds as typed and 2 of 13 with each turn on its own line, the default seed 42 one voice both ways (ECAPA speaker
  embeddings, same-speaker turns against cross-speaker ones); fish-speech's own pipeline does the same. So `voice`,
  `ref_audio` and `ref_text` also take arrays, entry i speaker i's (beyond vLLM-Omni, whose S2 Pro takes one
  reference; fish-speech's own API takes several): the prompt is fish-speech's multi-reference one (each transcript
  tagged with its speaker, the transcripts joined by newlines, the clips' frames one after another) in vLLM-Omni's
  clone prompt, the same ids as fish-speech's own `Conversation` gives but the `<|audio_start|>` and `<|audio_end|>`
  vLLM-Omni adds (it has neither for one reference either). With two voices the model made (ECAPA cosine 0.16) as
  speakers 0 and 1, 15 of 16 turns (4 seeds, turns on their own lines) sound like their own speaker's reference,
  and swapping the references swaps them; as typed, a window every 0.5 s follows the turns A, B, A, B. A speaker
  takes an uploaded voice or a clip, not both; at most 16 speakers (entries that name nothing may run past them: a
  client sends arrays up to the text's largest tag); an error's `param` names the entry (`ref_text[1]`). xs-chat's
  Speech tab has a row per speaker in the text (a voice, a clip, or the model's pick); the audio it played for a
  dialogue followed the turns (ECAPA windows A, B, A, B against the two references).

Checked against fish-speech in float32 (`tests/parity/tts/fish_s2_reference.py`; its rotary tables in float32, as
vLLM-Omni's and llama.cpp's are, where fish-speech rounds them to bfloat16), B60:

| | release f32 | release f16 | GGUF BF16 f32 | GGUF Q8_0 f16 |
|---|---|---|---|---|
| prompt ids (4 texts, a clone) | equal | equal | equal | equal |
| backbone logits, 155 frames teacher-forced | 2.9e-5, argmax 155/155 | 7.3e-3, 155/155 | 3.1e-5, 155/155 | 0.31, 153/155 |
| predictor logits, 1386 steps | 2.3e-5, 1386/1386 | 8.5e-3, 1381/1386 | 2.1e-5, 1386/1386 | 0.15, 1363/1386 |
| codec: 154 frames to audio | SNR 115 dB | 115 dB | 59 dB | 59 dB |
| codec: a clip to frames (44.1 kHz, from 24 kHz) | 870/870 codes | 870/870 | 870/870 | 870/870 |
| greedy frames, text / clone | 48/48, 24/24 | 48/48, 24/24 | 48/48, 24/24 | (quantized) |
| a voice per speaker: prompt ids, greedy frames | equal, 24/24 | equal, 24/24 | | |

(max |logit difference|; the codec always runs at f32; the GGUF's codec holds some weights in float16, which the
59 dB is.) Every reply of the API test, all five formats, both streams, a speed change and both kinds of cloning, was
transcribed back by Qwen3-ASR-1.7B served by xpu-serve: the text each time.

Measured, B60 (b60-dgpu, one card), f16, a 98-word paragraph with delivery tags (about 35 s of audio), streamed,
p50 of 3:

| | a frame (46 ms of audio) | backbone | code predictor | real-time factor | first audio | a player waits |
|---|---|---|---|---|---|---|
| GGUF Q8_0 | 34.8 ms | 14.2 ms | 20.6 ms | 0.86 | 668 ms | never |
| GGUF BF16 | 43.1 ms | 22.5 ms | 20.6 ms | 1.04 | 765 ms | 35 times, 1.1 s |
| release | 43.0 ms | 22.4 ms | 20.6 ms | 1.04 | 768 ms | 33 times, 1.0 s |

(2026-12-03, the xs container, oneAPI 2026.2, driver 25.44; the player starts 100 ms after the first piece.) Only
Q8_0 is faster than real time, so only it streams without gaps; a reply that is not streamed plays whole either way.
The codec takes about 0.1 s a second of audio. Cloning
adds the reference's encoding once per clip (cached by voice, or by the clip's content): 1.1 s, the encoder's
convolutions running over the longest clip (30 s).

- **The code predictor's nine steps are one program** (`kPredictorFrame`), each code drawn on the device by the
  `Sample` op from the host sampler's own stream (`Sampler::uniform`): no round trip a code. With the steps a program
  each and the draws on the host, the predictor took 22.6 ms a frame (Q8_0) to 24.7 ms (release); now 20.6 ms. Its
  device time is the weight reads: 19.1 of 22.2 ms is its matmuls, the bfloat16 weights read at 370 to 410 GB/s
  (0.8 GB a step, the B60's 456 GB/s), RoPE, attention, norms and the nine draws (0.46 ms) the rest. At f32 a
  sampled utterance's 64 frames equal the host steps' (seed 42); at f16 they part after 19 frames (the program keeps
  the predictor's keys in f32, a slot in f16), the same distribution. Greedy frames still equal fish-speech's.
- Next: a q8 predictor (half the bytes; opt-in, as the publishers keep it in BF16), the codec's 1-D convolutions on a
  kernel of their own (now the generic im2col path), buckets for the reference encoder (TODO.md).

### Kokoro-82M

`hexgrad/Kokoro-82M` (Apache-2.0, 82M parameters, StyleTTS 2 + iSTFTNet, 24 kHz): non-autoregressive text-to-speech
running straight from the upstream PyTorch checkpoint (`kokoro-v1_0.pth`, 313 MB) and `voices/*.pt` style packs (54
voices via `-hf hexgrad/Kokoro-82M`). Includes an embedded zero-dependency C++ Misaki US/GB English G2P engine (with
`/phoneme/` passthrough for raw IPA), native `speed` control (`--speed` / `"speed"`), and comma-separated voice
blending (`--voice af_heart,af_bella`).

**Reference (f32 precision):**
```bash
xpu-serve serve -hf hexgrad/Kokoro-82M --device GPU.0 --precision f32
```

**Optimized (f16 XMX precision — default; 155 MiB GPU weights, >100× real-time):**
```bash
xpu-serve serve -hf hexgrad/Kokoro-82M --device GPU.0
xpu-serve run   -hf hexgrad/Kokoro-82M --device GPU.0 --voice af_heart --prompt "Hello world!" --out hello.wav
xpu-serve bench -hf hexgrad/Kokoro-82M --device GPU.0 --voice af_heart --runs 5 --warmup 2
```

Measured (p50 of 5 runs after 2 warmup runs, streamed, seed 42, voice `af_heart`):

| Device, precision | Utterance | Audio | Total latency | Real-time factor | Speedup vs real-time | Prefill (`kTextDur`) | Prosody + DSP | Decoder + iSTFT |
|---|---|---|---|---|---|---|---|---|
| **Arc B390 iGPU** (`ptl-86`), f16 | 12-word sentence | 4.45 s | **39 ms** | **0.009** | **114×** | 6.3 ms | 5.3 ms | 27 ms |
| **Arc B390 iGPU** (`ptl-86`), f16 | 23-word sentence | 11.12 s | **105 ms** | **0.009** | **106×** | 14.2 ms | 13.3 ms | 78 ms |
| **Arc B390 iGPU** (`ptl-86`), f32 | 12-word sentence | 4.45 s | **101 ms** | **0.023** | **44×** | 11.6 ms | 7.1 ms | 82 ms |
| **Arc Pro B60** (24 GB), f16 | 12-word sentence | 4.45 s | **44 ms** | **0.010** | **101×** | 7.0 ms | 7.1 ms | 29 ms |
| **Arc Pro B60** (24 GB), f16 | 23-word sentence | 11.12 s | **110 ms** | **0.010** | **101×** | 15.5 ms | 17.8 ms | 74 ms |
| **Arc Pro B60** (24 GB), f32 | 12-word sentence | 4.45 s | **96 ms** | **0.022** | **46×** | 12.7 ms | 12.5 ms | 70 ms |

- **Why Arc B390 iGPU (`39 ms`) beats discrete Arc Pro B60 (`44 ms`):** Kokoro runs 7 lightweight dynamic-length
  programs (`155 MiB` total weights); unified memory eliminates PCIe host-device copies between stages while direct
  implicit-GEMM 1D XMX convolutions (`sycl_conv1d_xmx.cpp`) keep DRAM traffic minimal.
- **SYCL optimizations applied (3.64× speedup from initial 160 ms → 44 ms on B60):**
  1. Direct implicit-GEMM 1D XMX DPAS conv (`sycl_conv1d_xmx.cpp`: arbitrary `kw` & `dilation`, even/odd `L`, zero `im2col` traffic; `kGenPost` 25 convs `59.1 ms → 5.97 ms`, **9.9× faster**).
  2. Fused `AdaIN1d (+ Snake | LeakyRelu)` (`instance_norm_adain` + `plan_adain`: `12.9 ms → 1.84 ms` on `kGenPost`).
  3. Double-buffered 1-barrier 128-bit vectorized `BiLstm` (`sycl_lstm.cpp`: `7.48 ms → 2.40 ms` on `F=178`).
  4. Zero-alloc parallel SplitMix64/Box-Muller `SourceModuleHnNSF` + Hermitian-symmetric STFT/iSTFT (`kokoro_dsp.cpp`: `55 ms → ~6 ms`).
- **Parity & quality:** Exact duration/frame match (`62/62` frames on `həlˈO wˈɜɹld!`) vs upstream `hexgrad/kokoro`
  PyTorch fp32 (`cpu-ref` vs `sycl f32` waveform cosine `0.9996`, SNR `30.9 dB`; `sycl f32` vs `f16` cosine `0.9985`,
  SNR `25.2 dB`; zero-noise vs PyTorch cosine `0.9918` / `0.9866`, within `atan2` unvoiced-bin sensitivity); unit test
  `kokoro` ops GPU vs `cpu-ref` max err `2.75e-4`; generated English `f16` WAV transcribed cleanly by `Qwen3-ASR-1.7B`.

## Robot policy

### π0.5

`lerobot/pi05_base` (LeRobot `pi05`). It maps camera images, the robot state and an instruction to 50 x 32 actions
in 10 flow steps, behind the policy API ([README](README.md#robot-policy)). It reads PaliGemma's tokenizer, which its
repository does not publish: `-hf` puts `tokenizer.json` of `google/paligemma-3b-pt-224` beside it. That repository
is gated, so set `HF_TOKEN` to an access token of an account that accepted PaliGemma's terms on the Hub; without one
the download stops before the weights. (A local directory needs that `tokenizer.json` beside the checkpoint.)

Reference:

```bash
xpu-serve bench -hf lerobot/pi05_base --device GPU.0 --precision f16 --cameras 3 --steps 10 --runs 10
xpu-serve serve -hf lerobot/pi05_base --device GPU.0 --cameras 2    # warm up for the first 2 cameras
```

Optimized (its q8 pack quantizes the action expert, which runs 50 tokens per flow step):

```bash
xpu-serve convert -hf lerobot/pi05_base --out ~/models/pi05_base-q8 --quant q8
xpu-serve serve ~/models/pi05_base-q8 --device GPU.0
```

Measured, a 3-camera call:

| | f16 | q8 pack |
|---|---|---|
| Arc B390 | 174.7 ms | 160.0 ms |
| Arc Pro B60 | 101.3 ms | 101.6 ms |

(pi05_libero_finetuned_v044, the same network with a shorter prompt, 2026-11-30; docs/design-vla.md 6.3.)

On the Arc B390 the q8 pack's actions are within cosine 0.99999 of LeRobot's; q4 is faster still (194 ms) but misses
the 0.999 accuracy gate (cosine 0.998), so q8 is the setting for policies. (These are times for calls with pauses
between them; a laptop that runs the policy back to back for longer than its short-term power budget lasts slows
down, see [docs/design-vla.md](docs/design-vla.md) §6.1.)

Checked against LeRobot fp32 actions: max error 5e-6 (cpu-ref), 1e-3 (GPU f16).

#### π0.5 on LIBERO

`lerobot/pi05_libero_finetuned_v044` is LeRobot's LIBERO fine-tune of π0.5: two 256 x 256 cameras (the scene and the
wrist) and an empty third, an 8-value state, 7 actions. Its processors normalize the state and unnormalize the actions
with mean and standard deviation, which xpu-serve reads beside the weights; a camera may come at any size (LeRobot's
LIBERO environment renders 360 x 360) and is resized as LeRobot resizes it (docs/decisions/0041).

```bash
xpu-serve serve -hf lerobot/pi05_libero_finetuned_v044 --device GPU.0 --cameras 2
xpu-serve convert -hf lerobot/pi05_libero_finetuned_v044 --out ~/models/pi05_libero-q8 --quant q8
```

Checked against LeRobot 0.7.0's whole pipeline in fp32 (raw state and images in, actions in the robot's units out;
the cameras at their declared sizes, one camera, and at 360 x 360 and 320 x 240): max |action difference| 4.5e-6 on
cpu-ref, 3.6e-6 on the B60 at f32, 1e-3 at f16; the q8 pack 0.004 (cosine 0.999998), the q4 pack 0.02 to 0.04
(0.9998 to 0.9999).

The success rate runs through LeRobot's own evaluation loop with xpu-serve as the policy
(`tests/parity/policy/libero_eval.py`, in a Python environment with `lerobot[libero]`, MuJoCo rendering on EGL): its
environments (360 x 360 cameras, each task's 50 fixed initial states, hard resets), its success check and step limits,
a new chunk every 10 steps as LeRobot's published LIBERO numbers use, and a noise seed per episode and chunk, so two
packs play the same episodes:

```bash
xpu-serve serve -hf lerobot/pi05_libero_finetuned_v044 --device GPU.0 --port 8301 --cameras 2 &
MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 python tests/parity/policy/libero_eval.py --servers http://127.0.0.1:8301 \
    --policy-dir <the checkpoint> --suite libero_spatial --tasks all --episodes 50 --batch 5 --tag f16 --out f16.jsonl
```

Each LIBERO scene holds about 650 MB of the GPU it renders on (MUJOCO_EGL_DEVICE_ID picks it): ten scenes beside two
servers fit a 24 GB B60; forty on one card ran it out of memory until the device was lost. On the Arc B390 each LIBERO
process also holds about 1.7 GB of system memory: five beside one server fit a 30 GB laptop, ten did not.

Measured on the Arc B390 (ptl-86, 2026-11-30; LIBERO-Spatial's 10 tasks x 50 initial states, the same episodes and
noise seeds for each pack; LeRobot reports 97.0 % for the checkpoint):

| | f16 | q8 pack | q4 pack |
|---|---|---|---|
| LIBERO-Spatial success | 96.6 % (483 / 500) | 96.8 % (484 / 500) | 96.8 % (484 / 500) |
| Episodes that differ from f16 | | 4 lost, 5 gained | 6 lost, 7 gained |
| A call, 3 cameras, p50 | 270.8 ms | 251.3 ms | 245.2 ms |

f16 on LIBERO-Object: 99.6 % (498 / 500; LeRobot 99.0 %). One task (spatial 5, 37 or 38 of 50 at every precision
and on the Arc Pro B60 too) holds the suite below 100 %. The packs change no outcome beyond chance (exact McNemar
p = 1.0). The calls are slower than above because of the GPU driver: compute runtime 26.44 (IGC 2.43.9) left the
SigLIP attention kernel's accumulators in memory (6.6 ms a call became 57.9). Since its loops are unrolled in the
source, a call takes 219.6 ms at f16 on 26.44 as on 26.35, and after the third latency pass (docs/design-vla.md 6.3)
174.7 ms (q8 160.0).

### SmolVLA

`lerobot/smolvla_base` (LeRobot `smolvla`, Apache-2.0, 0.45 B): SmolVLM2-500M's vision tower and the first 16 layers
of its text model over up to three cameras, the instruction and the robot state, and a 720-wide action expert that
runs 10 flow steps over 50 x 32 actions (6 of them the robot's), behind the policy API
([README](README.md#robot-policy)). It reads the tokenizer of the VLM its config names; `-hf` puts `tokenizer.json`
of `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` beside it (not gated). There are no GGUF files of it.

```bash
xpu-serve bench -hf lerobot/smolvla_base --device GPU.0 --precision f16 --cameras 3 --steps 10 --runs 20
xpu-serve serve -hf lerobot/smolvla_base --device GPU.0 --cameras 3
```

A camera of any size is resized to SmolVLM's 512 x 512 with the padding on the left and the top, as SmolVLA's
`resize_with_pad` does; the instruction gets its trailing newline; the state and the actions go through the
checkpoint's normalization (smolvla_base carries statistics for neither, so its values pass as they come, as LeRobot
passes them). A fine-tune of it loads the same way. A q8 pack changes almost nothing: the expert's matrices are 720
columns wide, not a multiple of the 64-value group, so `convert --quant q8` keeps 484 of its 500 tensors.

Measured, a call at f16 (p50 of 20 after the warm-up; the host's part is the cameras' resize and the prompt):

| Cameras | Arc Pro B60 (b60-dgpu) | Arc B390 (ptl-86) |
|---|---|---|
| 1 | 45.8 ms (device 42.0) | 54.3 ms (device 52.6) |
| 2 | 59.3 ms (device 51.5) | 71.9 ms (device 68.6) |
| 3 | 72.5 ms (device 62.3) | 91.7 ms (device 87.8) |

(2026-12-02; the B60 in the xs container, oneAPI 2026.2, driver 25.44, its host a two-socket Xeon; ptl-86 on
compute runtime 26.44, oneAPI 2025.3.) The program is about 4,100 small ops, most of them the flow steps' (16
expert layers, 10 times): the B60 spends 28 ms of its 62 on the steps, which are launch-bound, and 37 on the prefix,
half of that the vision tower's attention (three 1,024-patch images at head_dim 64, about 21 TFLOPS on the fused
flash kernel).

Checked against LeRobot 0.7.0's whole pipeline in fp32 (`tests/parity/policy/lerobot_reference.py`: its
preprocessor, predict_action_chunk, postprocessor; the three cameras at 256 x 256, one camera, and cameras at
360 x 360 and 320 x 240), max |action difference|:

| | cpu-ref f32 | B60 f32 | B60 f16 | B390 f32 | B390 f16 |
|---|---|---|---|---|---|
| actions (values about 0.1 to 1) | 1.4e-6 | 2.3e-6 | 8.1e-4 | 2.3e-6 | 8.2e-4 |

LeRobot itself runs SmolVLM2 in the checkpoint's bfloat16 unless it is cast; that run is 0.022 from the fp32 one,
27 times further than xpu-serve at f16.
