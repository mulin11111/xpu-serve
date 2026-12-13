# TODO

The working plan for [DESIGN.md](DESIGN.md). Phases match DESIGN.md section 17.
**Backends: OpenVINO first (Phases 1 to 3), then SYCL (Phase 4). 2026-11-07: after the first comparison SYCL became
the GPU backend (`docs/decisions/0007`) and the OpenVINO backend was removed (`docs/decisions/0008`). Open
OpenVINO-only items were dropped; the rest live in Phase 4. OpenVINO GenAI stays as an external speed baseline.**

**v0.1 (2026-11-06):** Gemma 4 E2B text, served end to end on OpenVINO, weights loaded from the HF checkpoint (convert
skipped for now, by decision), KV as OpenVINO state rather than engine-owned pages (`docs/decisions/0002`). Ticked items
below are done and tested; the parity numbers are in `tests/unit/model/model_parity.cpp`.

**v0.3 (2026-11-07):** Qwen3.5 dense text (Gated DeltaNet + gated full attention, `docs/decisions/0006`), byte-level BPE
tokenizer with NFC, Qwen3.5 chat template parity and output parser.

**v0.2 (2026-11-07):** image input for Gemma 4 E2B/E4B (OpenAI `image_url` data URLs), checked against Hugging Face
end to end (`docs/decisions/0005`, `tests/unit/model/vision_parity.cpp`). `CLAUDE.md` maps the code.

Legend: `[x]` done · `[ ]` to do · **Done when** = the check that closes the item.

---

## Bootstrap

- [x] Repo created with MIT license
- [x] README
- [x] DESIGN.md and TODO.md
- [x] Review of DESIGN.md (approved 2026-11-06); decisions so far in `docs/decisions/0001`–`0004`

---

## Phase 0: Foundations

Everything that does not depend on a GPU backend. All tests run on the CPU reference backend.

### 0.1 Skeleton
- [x] CMake project (C++20), one `xpu-serve` binary, options `XS_WITH_SYCL` (on with icpx), `XS_SYCL_TARGETS`
- [x] CLI dispatcher: `convert`, `serve`, `run`, `bench`, `info` (`src/cli/main.cpp`)
- [ ] `check`: validate a pack (manifest, every tensor's format and shape, the memory bill) without loading it
- [x] Vendored deps in `third_party/`: nlohmann/json, cpp-httplib; `NOTICE` started
- [x] CTest wiring (`ctest` runs `xs_tests`)
- [ ] GitHub Actions job (Linux, CPU): build + unit tests
- [x] `.clang-format`, `.gitignore`
- **Done when:** a clean checkout builds and `ctest` passes in CI.

### 0.2 Measurement setup (before writing any kernel)
- [ ] `bench/hardware.md`: Arc B390 (Panther Lake) and Arc Pro B60: driver, OS, kernel, memory, theoretical bandwidth
- [ ] Bandwidth probe on both devices (large read kernel) → measured roofline numbers
- [ ] OpenVINO GenAI baseline for Gemma 4 26B-A4B int4: decode tok/s and TTFT at 1k / 8k / 32k / 64k, batch 1,
      with and without the MTP drafter → `bench/baselines.md` with full setup
- [ ] Fixed prompt sets in `bench/prompts/` (code, tool calling, chat) at each context length
- **Done when:** every later perf number has a baseline and a ceiling to compare with.

### 0.3 Safetensors and packs
- [x] Safetensors reader (mmap, header JSON, dtypes incl. BF16/F16/U8/I8/F32), sharded index
- [x] Safetensors writer (streamed, sharding ≤ 4 GB, index file)
- [x] Pack format documented in DESIGN.md 6.3 / 6.4: `q8` (symmetric), `q4` (affine, f16 scale + bias), manifest
- [x] Pack reader: manifest, per-tensor formats as Q8 / Q4 views, refuses unknown formats and versions by name
- **Done when:** round-trip tests (write → read → identical bytes) pass for every format.

### 0.4 Quantizers
- [x] RTN `q8` (symmetric) and `q4` (affine), groups 32 / 64 / 128 (`src/quant/`)
- [x] Dequantization used by tests and the CPU reference backend
- [x] Unit tests: known vectors, nibble order (planted bug), all-zero and constant groups, bad shapes refused by name
- **Done when:** quantize → dequantize error matches the analytic bound for each format.

### 0.5 `convert`
- [x] Hugging Face download: resumable, `HF_TOKEN`, pinned revision, sha256 checked (`-hf`, docs/decisions/0021)
- [x] Local-directory input
- [x] What to quantize comes from the model's own step graph (matmul weights; gather tables at q8), no per-arch code;
      `--q8 name,...` keeps chosen weights at q8
- [x] Copy config / tokenizer / chat template / generation config unchanged; write `xpu_pack.json`
- [x] End to end on a tiny Qwen3.5 written to disk (plan, layout, exact values, logits, GPU vs cpu-ref)
- [ ] Quantize Gemma 4's per-layer embedding table (read on the host) and vision towers
- [x] A drafter checkpoint to a pack of its own: `convert <drafter> --target <model>`
- [ ] Reproducibility test: same input + options → same bytes
- **Done when:** `xpu-serve convert google/gemma-4-26B-A4B-it --quant q4_sym` produces a pack that `xpu-serve check`
  accepts, with a correct memory bill.

### 0.6 Step graph and CPU reference backend
- [x] `graph/`: nodes, symbolic dims (tokens, sequences), builder API, outputs, topological order
- [x] Backend interface (`backend/backend.h`): `upload`, `make_kv_pool`, `compile`, `Program::run`, capabilities
- [x] CPU reference backend: every op in DESIGN.md 8.4, fp32 (fp64 in contracts)
- [x] Kernel contract framework: fp64 reference, shape sweeps, dtype tolerances, **planted-bug controls that must fail**
- **Done when:** every op has a passing contract on the CPU reference backend, and every planted bug is caught.

### 0.7 Tokenizer and chat templates
- [x] `tokenizer.json` reader: BPE with byte fallback (Gemma), byte-level BPE (Qwen, Llama 3), normalizers,
      pre-tokenizer regex, added/special tokens
- [x] WordPiece (BERT-family encoders: BertNormalizer, BertPreTokenizer, WordPiece decoder) and TemplateProcessing's
      special tokens (`with_special_tokens`); parity on all-MiniLM-L6-v2, bge-small-en-v1.5, nomic-embed-text-v1.5
- [x] ByteLevel with the GPT-2 regex (ModernBERT) and Metaspace (mmBERT, Gemma's vocabulary): the tokenizers of Laya
      (three) and Julia-1
- [x] Slow tokenizer files without tokenizer.json (vocab.json, merges.txt, tokenizer_config.json) read as the
      tokenizer.json transformers builds from them: Qwen2Tokenizer, parity on Qwen3-ASR
- [x] Regex engine: none; the pre-tokenizers' patterns (GPT-2, Qwen, Llama 3, o200k) are written by hand
      (`tokenizer/regex_split.h`), checked over every code point against Hugging Face `tokenizers`
- [x] Parity corpus vs Hugging Face (code, CJK, emoji, whitespace runs, special tokens)
- [x] Jinja renderer (minja candidate) → `docs/decisions/`; parity vs `apply_chat_template` incl. tools
- **Done when:** both parity suites pass for Gemma 4 (and Qwen 3 as the second family).

### 0.8 Gemma 4 model code
- [x] `models/gemma4/config.cpp`: parse (`text_config` first, then root), validate, memory bill
- [x] `models/common/`: attention, GeGLU MLP, MoE, RMSNorm, RoPE variants (`blocks.h`; Gemma 4 and Qwen3.5 built
      from them; MoE = router + top-k + ExpertMatMul over a stacked bank, cpu-ref and SYCL)
- [x] `models/gemma4/model.cpp`: sliding + global attention, K=V global layers, MoE + dense MLP, tied head, softcap
- [ ] `models/gemma4/README.md`: quirks, references, tested packs
- [ ] `tests/parity/make_tiny.py`: tiny random Gemma 4 (sliding + global + MoE + K=V) → weights + fp32 logits and
      hidden states; also a "fake-quant" reference run with dequantized weights
- **Done when:** tiny Gemma 4 on the CPU reference backend matches Hugging Face: bf16 cos ≥ 0.9999 and same top-1;
  q8/q4 against the fake-quant reference within contract tolerance.

### 0.9 Minimal generate loop
- [x] Engine skeleton: one slot, contiguous KV, greedy sampling, stop on EOS
- [x] `xpu-serve run` on the CPU reference backend with the tiny model
- **Done when:** the tiny model generates the same greedy tokens as Hugging Face.

---

## Phase 1: first backend (OpenVINO, since removed), Gemma 4 end to end

- [x] Step graph → `ov::Model` (opset), dynamic token dims; weights as Constants over the mmapped safetensors
- [ ] Embedding gather from the quantized table; tied LM head; logits only for the rows we sample from
- [ ] Fill in the capabilities table (DESIGN.md 8.5) with what was actually verified
- [x] Real parity vs Hugging Face fp32 — done for Gemma 4 **E2B** (6 prompts, logits + 32-token greedy) on cpu-ref and
      OpenVINO CPU; 26B-A4B needs MoE + K=V support first
- [ ] Bench Gemma 4 26B-A4B q4 on B390 and B60 vs the GenAI baseline

---

## Phase 2: Server and engine

- [x] Engine thread + request queue + per-request token channel; cancel on disconnect
- [ ] Paged KV: block allocator, pools per attention kind (sliding / global), sliding-window block release,
      KV-shared layers read their source pool
- [x] int8 KV option (`--kv-dtype i8`): int8 codes + an f32 scale per (token, KV head), opt-in (docs/decisions/0010)
- [x] TurboQuant KV formats (`--kv-dtype turbo4 | turbo3 | turbo2`, or `i8:<turbo>`): rotated groups of 128 values,
      a 4 / 3 / 2 bit code a value and an f16 norm per group, opt-in (docs/decisions/0020)
- [ ] TurboQuant KV: head dims that are not multiples of 128 (a rotation of 64); a format per layer (the first and
      last layers' values kept at int8, as TurboQuant+ finds helps turbo2); values whose attention weight is negligible
      skipped in decode; prefill without the f16 copy of one layer's keys and values; a verify step's queries
      sharing one decode of each key (with MTP at 64k tokens on Qwen3.8-27B the TurboQuant formats decode at 0.76 to
      0.84 of f16's speed)
- [x] Refuse a `--ctx` whose KV cache and largest step cannot fit the device, at load and by name: the KV cache of
      the whole context and the arena of the largest step (a prefill chunk, a verify) are allocated when the session
      compiles (`SessionOptions::max_step_tokens`); a refusal gives the bill and the most tokens that fit
- [x] Chunked prefill that yields to decode at chunk boundaries: `--sequences N` requests in flight, each on a
      sequence of the session, advanced in turn (decision 0027)
- [x] Continuous batching: the decode steps of the sequences in flight as one step, a segment of rows a sequence
      (`Session::run_segments`, the stateful ops acting on each segment's sequence; decision 0028)
- [x] Batched speculative rounds: the verifies of the requests in flight as one step, a segment of k + 1 rows each,
      sharing a budget of rows (decision 0028)
- [x] A verify's stateful ops as one launch over the segments, each keeping its inputs for the truncate
- [x] A chain drafter's steps of several sequences as one: the MTP head's program over every row's outputs
      (`Speculation::batch_draft_graph`, a shortlist a row), one run a depth for all (`Engine::propose_together`);
      Qwen3.5-4B with MTP, 4 requests: 161 to 178 tok/s in all on the B60
- [ ] The same for a Gemma 4 assistant (it reads its target's KV: `KvRead` within segments) and for block drafters
      (attention within each segment's block)
- [x] One launch over a batched step's segments for its stateful ops: the convolutions, the gated delta rule, the KV
      appends and decode attention, each segment reading and writing its sequence's cache in any format (decision 0028)
- [x] Prefix reuse for models with conv or recurrent state: a snapshot of the sequence's state where a chat's messages
      end, restored when the next prompt shares the tokens up to it (decision 0029)
- [x] A prefix and its snapshot copied from another sequence (decision 0029)
- [ ] Paged KV blocks shared between sequences (DESIGN.md 9.4): deferred while memory is not the limit (decision 0029)
- [x] Memory bill at load; refuse by name when it does not fit (the weights, the KV cache, the largest step and its
      scratch for the expert matmuls and sparse attention; other scratch that grows with a kernel's needs is not
      billed)
- [x] Sampling: temperature, top-k, top-p, min-p, penalties, seed; device-side argmax / top-k
- [x] A sampled row's candidates on the device (graph.h Candidates: the k largest, the sums of exp in f64, a draw from
      the whole row) in place of the row, the row fetched where they do not tell; log-probabilities from them
      (docs/decisions/0047, round 2)
- [x] A q8 head's argmax in two stages over a q4 copy, certified, at 1 or 2 rows (decision 0047, round 2)
- [ ] The two-stage head at 3 rows or more (a verify on the matrix-engine GEMV); the candidates' selection faster
      (0.1 ms a row; a scan-placed gather on 1,024 work-items measured slower); penalties served from the candidates
- [x] OpenAI API: `/v1/chat/completions` (stream + non-stream, tools, reasoning), `/v1/completions`, `/v1/models`,
      `/health`
- [ ] `/metrics` (Prometheus): requests, tokens, latency, speculative acceptance
- [x] Gemma 4 tool-call and reasoning dialect (`chat/`)
- [x] `tool_choice` required and named functions, `parallel_tool_calls`, strict tools, `response_format` beside tools
      (calls or the answer): the calls held to each dialect's own syntax (docs/decisions/0035); Anthropic's `any` /
      `tool`
- [x] One summary log line per request
- [x] E2E tests with an OpenAI client: streaming, tools, stop strings, cancellation, concurrency
- **Done when:** E2E suite passes; a multi-turn agent session shows prefix-cache hits; 64k context runs on B390
  without OOM.

---

## Phase 3: Speculative decoding

- [x] `engine/spec/` + `Engine::spec_round`: verify of k+1 positions, greedy acceptance, rejection sampling, rollback
      of KV and of conv / recurrent state (`Session::truncate` inside a step of `rewind_tokens`), sessions of several
      programs sharing weights and slots, `KvRead` (docs/design-spec-decode.md)
- [x] Qwen3.5-family MTP head (`mtp.*`, dense and MoE) as the drafter; `convert` quantizes it
- [x] Prompt lookup (n-gram) drafter (`--spec ngram`, any model, verified by its batch graph; vLLM's options and
      matching: the longest suffix of min to max tokens, at its first occurrence; docs/decisions/0034)
- [x] Gemma 4 assistants (E2B and 26B-A4B, `--drafter <dir>`): query-only layers over the target's KV, centroid
      LM head; drafts equal transformers' after every parity prompt (E2B)
- [x] A drafter checkpoint as a pack of its own (`convert <drafter> --target <model>`: an assistant, a block
      drafter); Gemma 4 26B-A4B with its assistant at q4: 88.5 to 96.2 tok/s on the B60, the same drafts accepted
- [x] Adaptive k from measured acceptance and per-k step cost (MoE verify cost): `--spec-adaptive`
      (`spec::DraftLength`; docs/decisions/0034)
- [x] Spec equivalence tests: greedy spec on vs off on a stateful tiny model with a partly wrong drafter; the real
      models' greedy output; rejection sampling's distribution
- [x] Verify cost: the q4 GEMV on the matrix engines from 4 rows (`gemv_quant_xmx`) costs about one row's (Qwen3.8
      on the B60, T = 4 / 8: 55.1 / 59.0 ms against 44.8 at T = 1); Qwen3.8 with MTP 42.1 tok/s (B60), 15.9 (B390); MoE
      verify on the direct path up to 64 (token, expert) pairs
- [x] An MTP head's drafts over a shortlist of the vocabulary: a one-bit sketch of the lm_head scores every row,
      the 64 best get their exact logits (docs/decisions/0011): a draft step 9.8 to about 4.5 ms on the B390, the
      same acceptance
- [x] Greedy decoding reads each row's argmax, not its logits (`Session::run(..., only)`; Qwen3.8 with MTP on the
      B60 42.8 to 49.5 tok/s); a verify's inputs kept for rollback with one launch a slot
- [x] The default group of q4 stays 32 (docs/decisions/0040): with GPTQ, Qwen3-8B's KL from f16 0.032 at 32, 0.040
      at 64, 0.052 at 128, 890 against 859 of 1,000 MMLU answers kept, for 7 % more decode speed at 128
- [ ] A recurrent state that lags a step behind (no replay after a rejected draft); x prepared for the matrix-engine
      GEMV by the kernel that produces it; MoE verify reading each expert once; q8 on the matrix-engine GEMV; fewer
      host round trips per round (E2B is bound by them)
- [x] Block drafters: DFlash, DFlash 2 and DSpine checkpoints beside a Qwen3.5-family target (`--spec dflash|dspine
      --drafter <dir>`; `convert <drafter> --target <model>` for a q4 / q8 drafter pack), a block of drafts from one
      drafter pass over state the target's programs write; parity with the drafters' PyTorch code on tiny checkpoints
      (docs/decisions/0012). Qwen3.8-27B q4 with DFlash 2 at q4, 7 drafts: 60.7 tok/s on the B60 (MTP 49.9), 20.1 on
      the B390 (MTP 18.3; 22.8 and 19.8 with the q4 g128 target); DSpine 50.6 and 17.5. A drafter's layers each of
      their own kind (sliding causal ones under a full one, Ornith's); every block cut to the drafts a round asks for
- [ ] The matrix-engine GEMV past 8 rows (a verify of a whole 16-token block); a block drafter's head over a
      shortlist; sampled chains from a block drafter's candidates
- [ ] Spec stats in logs and `/metrics`
- [ ] Bench at 32k / 64k on B390 and B60 vs the GenAI baseline with the same drafter
- **Done when:** equivalence tests pass and decode tok/s at 32k/64k beats the GenAI baseline with the same drafter.

---

## Phase 4: SYCL backend (same model, own kernels)

- [x] Toolchain: oneAPI DPC++ build in CMake; device selection; USM allocation; in-order queues (2026-11-07, oneAPI 2026.2)
- [ ] Bandwidth probe in SYCL (matches 0.2)
- [x] int4 / int8 GEMV for decode; dequantize + GEMM for prefill; quantized gather (device suites, groups 32 / 128)
- [x] int4 / int8 GEMV at ≥ 85% of measured bandwidth (B60: a plain read streams 426 to 453 GB/s; the q4 GEMV
      410 to 447 GB/s on 17408 x 5120 and larger, 357 to 412 on 6144 to 12288 rows): codes read as 32-bit words, q4
      decoded from its bits (no int-to-float conversion), two rows per sub-group at M = 1; quantized matmuls that
      read the same x run as one launch (gate + up, q + k + v); float GEMVs under 512 rows split K
- [x] Quantized prefill (2026-11-09): the f16 copy of a weight written with coalesced stores (B60: 220 to about
      400 GB/s; a work item per 32 columns wrote 64 bytes apart); quant_gemm_tiled, a matrix-engine GEMM that
      dequantizes each weight tile once per 512-row work-group into local memory, runs on integrated GPUs up to 512
      rows (B390, 17408 x 5120 q4 at 512 rows: 3.1 ms against 4.0 for dequantize + oneMKL); on the B60 dequantize +
      oneMKL ties it at 512 rows and wins elsewhere, so discrete cards keep it (sycl_be::quant_path). Qwen3.8-27B q4
      on the B60: 630 to 838 tok/s at 512 tokens, 763 to 945 at 4,096. The bar: OpenVINO GenAI 1,255 tok/s at 512
      with its default int8 activations (1,086 with f16 activations, as ours)
- [ ] A matrix-engine GEMM over q4 weights at oneMKL's efficiency: oneMKL's f16 GEMM reaches 91 TFLOPS on the B60 at
      512 rows; quant_gemm_tiled 60, of which the structure alone (no dequantization) 74. ESIMD (explicit registers,
      no unpacking moves around packed f16 math) dequantized faster but needs the large register file per kernel,
      which ESIMD kernels ignore as a property (a global build flag only)
- [ ] Per-regime planning in the SYCL backend: the f16 value plan (plan_half_values) and the residual-GEMM fold
      (mm_add_) need static shapes, so a language model's prefill (a symbolic T) keeps every value in f32 and every
      residual add separate. Planned per T regime (the GEMV's rows, the GEMM's) they would reach LLM prefill: about
      30 ms of a 512-token Qwen3.8 prefill on the B60 (the f32 traffic of SwiGLU's Mul, the adds, conv and slices)
- [x] MoE expert matmuls over q8 / q4 banks: one GEMV per (token, expert) up to 64 pairs (decode, verify), pairs grouped by
      expert up to 256, grouped oneMKL GEMMs on dequantized banks beyond (prefill)
- [x] MoE prefill without the f16 copy of each expert bank: past 64 pairs a pack's q8 / q4 bank on the matrix
      engines, codes read in place (`sycl_expert_gemm.cpp`; Qwen4-35B-A3B q4 on the B60: 242 to 86 ms of a
      1,024-token step); a router's top-k a sub-group a row (15.4 to 3.8 us)
- [ ] MoE: the expert union at verify width k+1; the decode expert GEMVs to their floor (Qwen4-35B-A3B gate_up 31
      us a layer against about 23, down 20 against 11.5); the router's softmax, top-k and renormalization as one
      launch (about 0.2 ms of a decode step; a graph op or a backend pattern, ask first)
- [x] Decode attention on the matrix engines at head_dim 256 (2026-12-07, adapted from Xenithium, docs/decisions/0047):
      1 to 16 rows a sequence (a verify's chain), 4, 6 or 8 query heads a KV head, an f16 or int8 cache, steps of
      several sequences; Qwen4's sparse attention below its budget. B60, Qwen3.8-27B's shape at 16K: 1 row 385 to
      168 us, 3 rows 1119 to 181 us, 8 rows 3881 to 260 us
- [ ] Decode attention on the matrix engines beyond: head dim 512 and 128 (Gemma 4's global layers, Llama), sliding
      windows (Gemma 4's local layers), TurboQuant values, **tree** masks; Xenithium's int8 q.k on the int8 codes
      (their int8-fast), and the output gate in the merge (one launch less a layer)
- [x] Prefill: oneMKL GEMM (f16 x f16 -> f32); prefill attention through two batched GEMMs per query chunk
- [x] Prefill attention on the matrix engines without the score matrix at head_dim 256 (2026-12-07, adapted from
      Xenithium's flash body, docs/decisions/0047): steps past 16 rows, 4, 6 or 8 query heads a KV head, an f16 or
      int8 cache read in place; Qwen4's sparse attention below its budget. B60, Qwen3.8-27B's shape, 2,048 rows at 16K:
      71.3 to 22.5 ms (the GEMM path to it)
- [ ] Prefill attention on the matrix engines at other head dims past the flash kernel's 128 (Gemma 4's 512), with
      windows (Gemma 4's local layers at 256), and the output gate folded into it (one launch less a layer)
- [x] Gated delta at any length: a sub-group per (v head, 16 state columns), a lane per column with all of its rows
      in registers, no barrier between tokens (Qwen3.8-27B on the B60: 99 to 33 ms of a 512-token prefill; decode as
      fast as the per-(head, columns) work-group kernel, which stays for 256-row heads)
- [ ] Gated delta prefill in chunks (WY form, matrix engines): the per-token chain is now 33 ms of a 512-token
      Qwen3.8 prefill on the B60
- [x] Gated delta decode (up to 8 tokens): a work-group per (v head, 16 state columns), state rows coalesced
      (Qwen3.8-27B: 41 to 19 us per layer on the B60)
- [ ] Decode beyond the GEMVs (Qwen3.8-27B on the B60, measured by skipping op kinds: of a 44.8 ms token the norms
      take 2.1 ms, gated delta 1.4, the Mul, Softplus and Sigmoid kernels 1.4; the q4 GEMVs stream at 96 % of the
      bandwidth). A one-row RmsNorm costs 12 us in the engine where an isolated kernel with a sub-group reduction and
      one barrier takes 4: unexplained so far
- [x] Norms, RoPE, activations, embedding gather; f16 GEMV for decode; split-K decode attention (sampling stays on host)
- [x] SYCL command-graph replay measured (decode, the ops between stateful ones replayed): host submission of a
      Qwen3.8-27B step 4.0 to 1.3 ms, device time unchanged (45 ms, device-bound; a dependent small kernel costs the
      GPU under 1 us). Not adopted; revisit for small models or if the host becomes the bound
- [x] Tiny + real parity on SYCL: op suites at f32 and f16; Gemma 4 E2B and Qwen3.5-4B match HF (f32 cosine 1.0, greedy exact)
- [x] Multi-GPU, layer split: a language model's layers across devices in one process (`--devices`, a pipeline: a
      session per device behind one Session; logits bit-identical to one device on two B60s; docs/decisions/0045)
- [ ] [Later, parked 2026-12-10] Multi-GPU, tensor split (TP2, both cards on every layer; major rework); direct peer
      copy (one context of
      both cards; through the host it goes by each session's pinned staging, docs/decisions/0047), and its stages
      overlapped across requests
- [x] End-to-end comparison with OpenVINO 2026.4.1 (docs/decisions/0007); per-op profile with `XS_SYCL_PROFILE=1`
- [ ] Tree drafts end to end (capability only SYCL has at first)
- **Done when:** every contract and parity test passes on SYCL, and the per-op comparison is published.

---

## Phase 5: Performance on both backends, then the backend decision

- [x] int8 KV vs f16 KV (speed and accuracy): decode +2 to 9 % at 16k to 32k, prefill -1 to 8 %, logits about
      q8-close, MMLU-Pro unchanged on Qwen3.5 and within noise on Gemma 4 (docs/decisions/0010)
- [ ] int8 KV: a larger eval on Gemma 4 (more questions, long-context tasks); per-channel key scales if it loses
- [ ] K=V stored once on Gemma 4 global layers (where the backend allows)
- [ ] Fusions found by profiling (residual + norm, router + top-k, PLE tail for E-series later)
- [ ] Tree drafts vs chain drafts (adaptive k: Phase 3, `--spec-adaptive`)
- [ ] Per-step overhead budget (host side) measured and minimized
- [ ] Run the decision experiments (DESIGN.md 8.2 criteria) on B390 and B60 → `docs/decisions/NNNN-main-backend.md`
- **Done when:** the main backend is chosen with numbers, and every optimization shows its gain against the roofline.

---

## Phase 6: More models and formats

- [x] Image input for Gemma 4 E-series: `image_url` data URLs, Hugging Face-exact preprocessing (torchvision-exact
      resize), the vision tower as a stateless graph (Clamp, Transpose, axial Rope, non-causal Attention), image rows
      spliced into prefill chunks, prefix cache keyed by image content
- [x] Vision towers with `standardize` (Gemma 4 26B / 31B: the pooled soft tokens standardized by std_bias and
      std_scale), and an image's tokens attending to each other both ways in the sliding layers
      (use_bidirectional_attention "vision": Graph::attention_reaching, an image kept in one prefill step)
- [ ] Qwen-VL style towers
- [ ] Audio input (Gemma 4 E-series audio tower, mel features) and video input
- [ ] Remote image URLs behind an explicit opt-in (size and host limits)
- [ ] Gemma 4 dense (12B, 31B) and E-series (E2B, E4B: PLE, KV-shared tail)
- [x] Qwen3.5 dense (text): Gated DeltaNet via CausalConv + GatedDelta graph ops, OpenVINO PagedGatedDeltaNet,
      byte-level BPE + NFC tokenizer, chat template parity, `qwen3_5` output parser; HF parity on CPU and B60
- [x] Qwen3.5 MoE (`qwen3_5_moe`): HF parity on a tiny random checkpoint (cpu-ref exact, SYCL f16 / f32); q8 / q4
      expert banks in packs (routers stay unquantized); SYCL expert kernels: one GEMV per (token, expert) for few
      pairs, pairs grouped by expert on the device for prefill
- [x] FP8 checkpoints (`Qwen/Qwen3.8-27B-FP8`, `Qwen/Qwen3.6-35B-A3B-FP8`): E4M3 codes with a scale per 128 x 128
      block read as one more stored format of a float weight (`DType::F8`, `quant::read_rows`), expert banks stored
      expert by expert joined without a copy; `run`, `serve`, `bench` and `convert` take the directory
      (`docs/decisions/0014`); also compressed-tensors' float-quantized format with a scale per channel
      (`ornith-ai/Ornith-1.5-35B-A3B-FP8`)
- [x] Qwen3.5: state snapshots at prompt ends for multi-turn prefix reuse (docs/decisions/0029)
- [x] Qwen3.5: vision tower (Qwen3.5, 3.6, 3.8: Qwen3-VL's without deepstack rows; from the checkpoint or a GGUF
      file's mmproj; parity with transformers fp32 on tiny dense and MoE checkpoints and Qwen3.5-4B;
      docs/decisions/0032)
- [x] Qwen3.5 with images and speculative decoding: the MTP head reads the target's inputs (each pair at its row's
      position on three axes, an image's token as its row), images beside a block drafter (its context at the cache's
      positions, vLLM's way); DSpine's `DSpineDraftModel` releases (docs/decisions/0038)
- [x] Gemma 4 assistants over image prompts, and those of 31B and 12B (`gemma4_unified_assistant`), from their
      checkpoints and GGUF files: an assistant drafts from the last pair alone (a generated token, never an image's),
      reading the target's KV, so an image reaches it through that KV and the target's hidden state, as in vLLM; its
      sliding layers read the last sliding_window + 1 of the target's keys, as transformers masks them
- [x] SenseNova Loop (`sensenova_loop`): the Qwen3.5 decoder with layers run in a loop (each run with state slots of its
      own) and manifold-constrained hyper-connections (graph ops MhcRoute and StreamMix; routers kept unquantized by
      `convert`); parity with the checkpoint's own code on a tiny checkpoint (cpu-ref and SYCL exact) and on
      SenseNova-Loop-9B-Preview (f16), its MTP head, packs (`docs/decisions/0022`)
- [ ] SenseNova Loop: measure the gated release `sensenova/SenseNova-Loop-9B` (the Preview's architecture; measured on
      the Preview); the router's RMS norm and matmul folded into one launch (two of five per branch); why an AWQ pack
      decodes 11 % slower than a round-to-nearest one and verifies 44 % slower (input scales per weight, sibling
      launches?); the vision tower
- [x] LFM3 (`lfm3`, text): gated short convolutions and gated attention from the shared blocks (a per-head gate added
      to `blocks::attention`; no new op), its tokenizer and chat template byte-exact, the `qwen3_5` output parser;
      HF parity on cpu-ref and the B60, q8 / q4 packs (`docs/decisions/0013`)
- [x] LFM3's layers as shared builders (`lfm3::Decoder`: a probed weight prefix, `lfm3_vl`'s `text_config`,
      full-attention layers causal or over the step's tokens in groups), for d1
- [x] Inkling 2 Mini (`inkling2_loop`, text): the graph ops it needs (attention with a relative bias and a sink,
      L2Clip, DynamicConv) on cpu-ref and SYCL, block residuals and loop passes from the existing ops, the released
      experts read from NVFP4 and MXFP8, the o200k Split regex; parity with transformers on a tiny checkpoint (cpu-ref
      and the GPU, f32 and f16) — docs/decisions/0026
- [x] Inkling 2 Mini: its GGUF files (Unsloth's layout; NVFP4, MXFP4 and Q2_0 as block formats; the lossless file
      matches Hugging Face fp32), its block drafter (DSpark, `--spec dspark`; from `mtp.safetensors` or the GGUF
      repository's `dspark-*.gguf`), KV memory for its windowed layers (a windowed slot keeps its window alone)
- [x] Inkling 2 Mini: images from the checkpoint and its packs (the vision tower, a class token beside the patches
      through a key bias a row; parity with transformers on a tiny checkpoint, cpu-ref and the GPU), and from a GGUF
      import with the repository's projector file (`--mmproj`)
- [x] Inkling 2 Mini: its output dialect (thinking as reasoning, tool calls from their JSON messages) and
      `reasoning_effort` as a template variable
- [x] Inkling 2 Mini: GGUF files in mainline llama.cpp's layout (`inkling2_loop`: AtomicChat's uncensored files,
      Unsloth's `Mainline_Support` copies), each looped layer's message queries read from the file; the same pack as
      Unsloth's layout from the same model
- [x] Inkling 2 Mini: mainline llama.cpp's DSpark drafter file (llama.cpp #32218; the drafter of Unsloth's and
      AtomicChat's repositories since 2026-11-23): its mixes a row per reader, its mask a copy per draft, its head
      folded through the output layer and kept so (`markov_head.fold`)
- [x] Inkling 2 Mini: a GGUF LoRA adapter (AtomicChat's rank-1 edit, for any GGUF of the model): `--lora`, any model
      and any weight format, each change read beside the weight it changes (`graph/low_rank.h`)
- [x] Inkling 2 Mini: its small kernels fused: elementwise trees as one kernel, the residual's scale in its queries,
      a gate's pair normed once and its forget and gain rows one weight (22.99 to 20.86 ms a decode step on the B60)
- [ ] Inkling 2 Mini: the router's and the block residual's small kernels (some 13 launches a layer)
- [x] Inkling 2 Mini: `--readout`: the prompt ends with the model's own `<|message_model|><|content_text|>` and no
      thinking effort (`chat::direct_answer`), so the letter is the next token
- [x] Inkling 2 Mini: a self-contained tiny GGUF for the importer's tests: one tiny model in either converter's
      layout, imported as the same model (`tests/unit/convert/tiny_inkling2_gguf.h`)
- [ ] LFM3: the vision and audio variants (`lfm3_vl`, `lfm3_audio`, `lfm3_omni`; `lfm3_vl`'s text decoder is read
      for d1 only); conv-window snapshots for prefix
      reuse after a turn with reasoning; the small ops of a q4 decode step (119 norms and 48 residual adds rank
      right after the matmuls under `XS_SYCL_PROFILE`)
- [x] Qwen 3 dense and MoE (`qwen3`, `qwen3_moe`) served alone, from the decoder Qwen3-ASR and Qwen3-Omni read:
      the "add a model in one PR" test, written up in `docs/adding-a-model.md`; a thought Qwen 3 opens itself before a
      forced tool call or a format (`OutputParser::own_thought`, `AnswerGate`)
- [ ] Qwen 3: its GGUF files (`qwen3`, `qwen3moe` architectures of the importer)
- [x] Llama 3 (`llama`: 3.1, 3.2, 3.3): Llama 3's RoPE scaling, its tokenizer's post-processor Sequence, the
      `llama3` dialect (JSON calls read only when the request offers tools, as vLLM's `llama3_json`), forced calls in
      its syntax; parity with transformers (tiny, 1B, 8B), its tokenizer and chat template
- [ ] Llama 3: its GGUF files (`llama` architecture of the importer); Llama 3.1's built-in tools (`<|python_tag|>`
      code and `brave_search` / `wolfram_alpha` calls) come back as content
- [ ] Raw completions: the tokenizer's special tokens around the prompt (vLLM's `add_special_tokens`, on by default:
      Llama 3's and Gemma's begin-of-text token); `/v1/completions` sends the prompt's tokens alone today
- [ ] Import MLX-affine packs
- [x] Import GGUF files (`convert <file.gguf> <out-dir>`): architecture `qwen35`, tensors kept in their block formats
- [x] GGUF: architecture `gemma4` (Gemma 4 E2B / E4B, text): per-layer embeddings and KV-shared layers, the `gemma4`
      tokenizer (BPE with byte fallback) and its end-of-turn stop tokens; equal to the original token by token and in
      every tensor of unsloth's BF16 file
- [x] GGUF block formats on the GPU: all 19, kept in the file's bits (decision 0016); every file of
      unsloth/Qwen3.5-4B-GGUF runs at its size
- [x] GGUF: the Gemma 4 assistant (`gemma4-assistant`) as a drafter, with the whole-vocabulary head llama.cpp
      computes (the file has no centroid head)
- [x] GGUF: a `qwen35` file without its MTP head, with the head's own file (`convert --mtp`, llama.cpp's draft
      model): the pack a file with the head gives, byte for byte
- [x] GGUF: architecture `clef` (ggml-org/Clef-Flash-GGUF, ggml-org/Clef-GGUF): the decoder read as a `qwen35`
      file's under `clef.*`, the joint schema head as a pack of the checkpoint holds it, its scales as the file stores
      them; a tiny file answers as the checkpoint its blocks decode to
- [ ] GGUF: Clef's files measured end to end (decision parity and the 25 test decisions against the checkpoint, on
      the GPU; results in docs/gguf_models.md)
- [x] GGUF: `modern-bert` decision files (ggml-org's Laya and Julia-1) into the original checkpoint's layout; the
      tokenizers `modern-bert` and `mmbert`, equal to the originals over their whole vocabularies (docs/decisions/0018)
- [x] GGUF: architecture `qwen35moe` (the Qwen3.5 family's mixture of experts): read as a `qwen35` file whose layers
      hold a router, expert banks and a shared expert; the gate and up banks kept apart as the file stores them, which
      the model reads in the fused bank's place; the MTP block with experts of its own, also from its own file
      (`convert --mtp`); a tiny file gives the logits and drafts of the checkpoint its blocks decode to (cpu-ref)
- [x] GGUF: a real `qwen35moe` file checked (`gguf_real_file.cpp` with `XS_QWEN35MOE_DIR`) and measured on the GPU
      (Ornith-1.5-35B-A3B Q4_K_M; model_recipes.md); the SYCL backend reads expert banks in every block format; `-hf`
      fetches the MTP head published apart from a `qwen35moe` file
- [ ] GGUF: a `qwen35moe` file whose gate and up banks the converter fused (`--fuse-gate-up-exps`)
- [x] GGUF: Gemma 4 26B-A4B (`gemma4` with experts: the router and its scales, gate and up banks fused or apart,
      full-attention layers taking their keys as values)
- [ ] GGUF: LFM3
- [x] Gemma 4 31B (images, its GGUF files: Q4_K_M fits a 24 GB card at 8k tokens with an i8 cache) and Gemma 4 12B
      (`gemma4_unified`: images and audio through embedders without a tower, an image's tokens both ways in every
      layer, `suppress_tokens`; its GGUF files with the `gemma4uv` / `gemma4ua` projector)
- [x] KV memory for the sliding layers of attention-only models (Gemma 4): `--sliding-kv window` (the default) keeps
      their window alone, a prefix coming back from the chat's snapshot (decision 0037); 31B Q4_K_M with images
      went from 8k to 64k tokens with an i8 cache
- [ ] At f32 (an f32 KV cache) a session that keeps a window alone grows by 2 to 3 MB past its reservation as its
      context grows (device suite "a sliding window kept alone stays in the memory reserved for it", GPU f32 only;
      already so at e57c4bc): the attention path's scratch is not in the reservation's bill
- [ ] Prefix reuse past one snapshot a sequence for models that keep a window alone (a system prompt shared between
      conversations, raw completions): a second snapshot, or a paged cache (decision 0037, option C)
- [ ] Gemma 4 12B: video (frames of merged patches, timestamps), E2B's and E4B's audio (a conformer tower; MedGemma 2
      E4B's medical audio too, whose feature extractor pads a clip on the left: `padding_side` "left")
- [x] MedGemma 2 E4B and 26B-A4B (Gemma 4 checkpoints, gated): no engine change; an image is 1,120 soft tokens (about
      10,000 patches), so the image parity test's tower session takes the engine's encoder bound. Checked against
      transformers 5.19 fp32 (E4B text and images at f32 and f16 on the B60, 26B-A4B's original at f32 on cpu-ref, its
      q4 pack on the B60); the Gemma 4 E4B and 26B-A4B assistants draft for them (2.05 and 2.31 tokens a round)
- [x] Qwen4-35B-A3B text (`qwen4_moe`, docs/decisions/0045): the gated residual, the n-gram embedding from a host
      table (the engine passes each step's token history, `Model::prepare_step_inputs`), sparse attention on cpu-ref
      (SparseAttention, exact), plain causal attention within its budget; the reference's chat encoding and reply
      parser ported (`chat/qwen4_*`, `ChatTemplate::tokens`, `Tokenizer::encode_ordinary`). Checked against
      transformers fp32 (tiny dense and sparse, real on cpu-ref); q4 GPTQ pack KL 0.097 from fp32, 64 tok/s on the B60
- [x] Qwen4: sparse attention on the GPU (`sycl_qsa`: an exact selection of each query's groups and attention over
      them, f16 and i8 caches); one B60 holds 49,152 tokens with an f16 cache and 90,112 with i8 beside the q4 pack,
      needles found at 49k and 88.7k, KL from fp32 at 4k windows 0.082 either way
- [x] `serve -hf <release>` for a language model whose weights do not fit the device(s): converted once into the
      cache as `convert` would (q4, GPTQ), then served from there (`hub/fit_devices`; Qwen4-35B-A3B: 24 minutes the
      first time on a B60, 10 s after); the rule in CLAUDE.md section 9
- [ ] The same for the other kinds of model too large for a card (an image pipeline's DiT, a policy): today only a
      language model's checkpoint is converted by itself
- [x] Qwen4's gated residual fused: GatedStreamRead, GatedStreamWrite, RmsNorm with a weight a stream (a 1,024-token
      prompt step 758 to 622 ms on the B60, decode at 16k 46 to 52 tok/s, KL from fp32 unchanged)
- [x] Qwen4's gated residual as Xenithium's mixer (2026-12-08, adapted, docs/decisions/0047): the write with the
      streams' norm, the read with silu and the up matmul over a pack's q4 / q8 (the gates never in memory), the down
      and inject matmuls past 8 rows split over K, the normed streams in f16 past 8 rows; found by the SYCL session's
      plan (`plan_gated_residual`), the graph unchanged. B60, a branch: 1 row 33.2 to 16.7 us, 3 rows 42.4 to 24.6,
      2,048 rows 2.81 to 1.31 ms; Qwen4 q4 prefill 1.15 times, decode 1.03 to 1.12
- [ ] Qwen4's gated residual beyond: the down and the f16 inject at 1 to 8 rows as one launch without `xmx_prep`
      (12 to 22 us against Xenithium's 7 to 9), the many-row kernels' dequantizing (512 rows 2.1 times theirs), the
      f32 streams' passes
- [x] Qwen4's mixture of experts as Xenithium's MoE block (2026-12-08, adapted, docs/decisions/0047): one route
      launch, the step's experts listed once with the shared expert as one more slot, gate_up with the GLU in its
      epilogue and down with the weights in its epilogue over the listed experts, a combine in pick order; past 8 rows
      the shared expert's rows in the grouped GEMMs, h and y kept in the grouped order; found by the SYCL session's plan
      (`plan_moe`), the graph unchanged. B60, a block: 1 / 3 / 8 rows 89.6 / 174 / 340 to 70.8 / 141 / 313 us, 2,048
      rows 7.39 to 5.76 ms; Qwen4 q4 prefill 1.08 to 1.13 times, decode 1.00 to 1.07
- [ ] The MoE block beyond: a slot's 3 to 8 rows in one DPAS (their gate_up and down 1.4 to 1.6 times faster at 3 to 8
      rows), down's short K, the banks repacked into tiles at upload, W4A8 at prefill (a numerics change), x read in
      place at prefill (its gather 0.55 ms of a 2,048-row block), `moe=block` measured on the Arc B390
- [x] Qwen4 decode past 2,051 tokens: a SYCL plan per step length, not per cache length, with SparseAttention (a
      new plan was built at every decode step): 56 to 66 tok/s at 16k, 58 at 64k
- [x] Qwen4 decode at long contexts: each group's indexer key kept in the indexer's slot from step to step, made
      again past a cut or a copied prefix (`SharedKv::keyed`): 51 to 62 tok/s at 110k with an i8 cache, 58 to 65 at
      63k; 640 bytes a token more (one B60: 63,488 tokens with f16, 111,616 with i8)
- [ ] Qwen4's sparse attention over the TurboQuant caches (refused by name now) and at other shapes than
      Qwen4-35B-A3B's (a tiny checkpoint at those shapes for the GPU parity test)
- [x] The load-time reservation bills a step's expert-matmul and sparse-attention scratch and the arena's slack
      (Qwen4-35B-A3B q4 on one B60: 65,536 tokens with an f16 cache, 116,736 with i8; it was 49,152 and 90,112)
- [x] Qwen4: its GGUF files (`qwen4exp`, `unsloth/Qwen4-35B-A3B-GGUF`, `convert/gguf/qwen4.cpp`): the release's
      layout, the n-gram table one shard in its format from the quant's second part or a table file (`--ple`), the
      hash constants as the release's buffers, merged rows cut back, the indexer's projection apart (the model reads
      either). Every tensor of the Q8_0 file within Q8_0's rounding of the release's; UD-IQ4_XS on one B60 KL 0.064
      from fp32, 50 tok/s
- [ ] Qwen4: the quants past 24 GB (Q8_0's 38 GB trunk) on two cards; `--ple` with the quant's own table part
      absent (a split model opened without its last part, `-hf` fetching the first part alone)
- [x] Qwen4: images (Qwen3-VL's tower from the release, a pack, or the GGUF repository's mmproj file; an image's rows
      as the image token in the n-gram history; sparse attention's group keys rotated at their first rows' positions
      on three axes, kept in a slot beside the indexer's keys: SparseAttention's `at` and `pair_axes`). Against
      transformers fp32: a tiny one past the sparse budget within 4e-7 (cpu-ref) and on the B60; the release on
      cpu-ref at cosine 1 to 431 tokens, 0.988 at 2,783 (transformers' own drift there: 0.987; 0.9996 against its
      token-by-token gated delta rule). Served on one B60
      from the q4 pack (`--image-max-pixels 409600 --kv-dtype i8`, 24k context) and from UD-IQ4_XS (91k)
- [x] Qwen4: its MTP head drafts (`--spec mtp`; `Decoder::mtp_streams`, llama.cpp's `graph_mtp` with #33778's
      hidden norm over the whole row): the target's last-layer streams as its input, its own sparse attention and
      final mix, chained drafts from its own streams; from the release, a pack (`convert` quantizes it) or a GGUF
      import (`mtp.fc` whole). Checked against a reference on transformers' Qwen4 classes (tiny on cpu-ref and the
      B60; the release on cpu-ref: cosine 1, the drafts equal) and llama.cpp's acceptance (within a point at k = 1 to
      4). q4 pack on one B60: 68 → 92 tok/s at k = 2 (97 with `--spec-adaptive`), 66 → 90 at 16k
- [ ] Qwen4 drafting: a prompt step costs about 15 % more (the head over every pair of the chunk, and the streams,
      8,192 values a row, through the host); greedy text at f16 departs from plain decoding at this model's near ties
      because a verify's rows take other matmul paths than a decode step's (`gemv=vector`: 5 of 6 replies equal
      instead of 1)
- [x] A vision tower's memory on a full card: Qwen4's q4 pack takes images by default on one B60 (`serve -hf`,
      `--ctx 8192`, f16 cache: images of up to 5,627 tokens; 2,126 beside the MTP head). The step workspace of a
      device's sessions shared (encoder and decoder hold the larger step, not the sum); the tower's values in f16 and
      its attention on the fused kernel (1.1 GiB at 768 x 768 to 87 MiB; 143 KB an image token); its position taps a
      tap at a time (186 to 143 KB a token); its weights at q8 in a pack (852 to 574 MiB, convert revision 3); the
      encoder's largest run reserved at load beside the context and a larger image refused by name; a step's bill
      counts its matmul, attention and quantized-cache scratch (docs/decisions/0045)
- [ ] The SYCL backend's tally of device memory counts this process's allocations only: another process on the card,
      or memory a runtime keeps after a context ends (a calibration's per-pass contexts did: fixed by one backend for
      all passes), is not in it, and a load that fills the card to the tally's limit (images beside the q4 pack) then
      loses the device. Bound the limit by what the device reports free, where the driver tells it
- [ ] Vision towers at q8 in a pack (what convert gives them with either scope): measure Gemma 4's and Inkling 2's,
      and Qwen3-Omni's audio encoder with `--scope all` (Qwen3-Omni's tower at q8 was 0.991 to 0.997 from fp32); a
      pack of an earlier revision could take its tower at q8 in place rather than be converted again
- [ ] Qwen3-VL's tower, the rest of its step memory: the MLP's first matmul and the qkv projection write f32 (an
      elementwise program reads them, and plan_half_values keeps a value an elementwise program reads in f32); in f16
      an image token would take about a third less
- [ ] `--image-max-pixels` for the Qwen3.5 family: its loader reads the bound, the registry refuses it but for
      qwen3_omni_moe and qwen4_moe
- [ ] The vision tower past a few thousand patches: a 2048 x 1365 photo (11,008 patches) takes 2.8 s on the B60 (4.0
      s on the GEMM path before its attention took the fused kernel at head_dim 72)
- [x] `convert --table q4`: the tables a model reads on the host (Qwen4's n-gram table) at q4, rounded to nearest at
      `--group`'s columns (q8 stays the default): a Qwen4 pack's table 21.8 GB to about 11 GB, as unsloth's
      UD-IQ4_XS keeps it (IQ4_NL: KL from fp32 0.064 against 0.061 with its Q8_0 table)
- [x] Kernels adopted from Xenithium (docs/decisions/0047, 2026-12-09): decode and prefill attention at head_dim 256,
      Qwen4's gated residual, the MoE block, the decode GEMV for 1 to 32 rows with a fused gate | up, the Gated
      DeltaNet prefill and its replay at the next step. One B60: Qwen4 prefill +43 to +56 %, decode +12 to +21 %;
      Qwen3.5-4B prefill +19 to +38 %, decode +9 to +21 %; Qwen3.8-27B Q8_0 (two cards) prefill +10 to +21 %
- [x] The host side of a step (docs/decisions/0047, round 2): Qwen4's n-gram rows of a decode step or verify read on
      the calling thread (the table's pages mapped at load), a run's inputs and outputs through pinned host memory the
      session owns. One B60: Qwen4 decode +16 to +22 %, with MTP +22 to +27 %; Qwen3.5-4B decode +5 to +6 %
- [x] An MTP prefill's hidden rows stay on the device for the drafter (docs/decisions/0047, round 2, 2026-12-10):
      row-indexed exact session buffers (`BufferScatter` / `BufferGather`, kept across `release_scratch`, billed in
      `reserve` and `split::plan`, allowed in segments), `ChainDrafting` / `ChainDrafter` addressing a per-sequence
      ring (`LoadOptions::{sequences, prefill_chunk}`). One B60: Qwen4 q4 MTP prefill +18 to +21 % (2K 3,028 to 3,658,
      16K 2,771 to 3,301 tok/s), Qwen3.5-4B MTP prefill +5.5 to +8.1 %, decode +0.4 to +1.3 %; bit-identical output
- [x] The host side's leftovers (docs/decisions/0047, round 2): a parallel call wakes only the pool's workers it uses
      (2 threads of 192: 200 to 270 us to 16.5), Qwen4's n-gram table mapped at load only where the host's memory can
      keep it, `XS_SYCL_TIMELINE` over the legacy Level Zero adapter (the V2 adapter lost the device), a failed
      generation's error kept when its sequence cannot reset, segment tables from pinned memory
- [x] Qwen4 q4 on one B60 at `--ctx 67584 --kv-dtype i8 --spec mtp --spec-k 2`: a generation reaching 65,538 tokens
      failed with "out of device memory: 33 MiB more" (3 of 300 hard-100 answers). The session reserved the draft
      program with a step of 0, so the MTP head's own KV slot was never reserved at load and grew by doubling; its
      last growth (65,536 to the context) needs the old and new buffers at once. The draft program's step is now
      `spec::draft_step_tokens` (a prefill chunk for a drafter that keeps its own KV: it catches up on a chunk's pairs
      in one run). At `--ctx 71680` the build before failed at 65,538 tokens and this one runs; at 75,776 the one
      before failed halfway into the prompt and this one refuses the context at load ("at most 72704 tokens fit")
- [x] Block drafters (DFlash / DFlash 2 / DSpine, docs/decisions/0047, round 2, 2026-12-10): multi-row head_dim <=
      128 attention on `flash_attention` (8 rows 472 to 67 us on B60, 459 to 107 on B390), fused `dflash_selector` and
      `pair_dot` (18 us, faster than Xenithium), one-bit head shortlist with XMX `sign_matmul` and fused `gather_dot`
      (`--draft-shortlist 256`, zero acceptance loss). Real DFlash 2 block pass 9.49 to 4.83 ms; Qwen3.8-27B Q8_0 +
      DFlash 2 q4 decode +18 to +25 % vs baseline (41.2 to 48.6 chat, 77.7 to 97.2 at 2K)
- [x] Round 1 + Round 2 final validation (docs/decisions/0047, 2026-12-10, 6b8b504 -> 1e237d7): CPU 842 / 842, B60
      device suites 157 / 157 (f16 and f32), Qwen4 KL 0.10094 (0.09893 base). Qwen4 q4 +46 to +64 % prefill, +42 to
      +60 % decode (104.5 plain, 141.2 MTP k = 2, 103.9 sampled T = 1); Qwen4 q8 (2xB60) +58 to +67 % decode (106.8
      MTP); Qwen4 UD-IQ4_XS +25 to +33 % decode; Qwen4 Q8_0 (2xB60) +40 to +79 % decode; Qwen3.5-4B q4 +22 to +39 %
      decode; Qwen3.8-27B Q8_0 (2xB60) +11 to +23 % prefill, +18 to +25 % with DFlash 2
- [ ] Qwen4: q8 is 40 times as far from fp32 as Qwen3-8B's (KL 0.024 against 0.0006), transformers too: which
      weights a q4 pack should keep at q8 when a card has room (the n-gram key and value projections moved the last
      logits most per byte when rounded alone)
- [ ] An image's token budget per request and per server, as vLLM's `mm_processor_kwargs` `max_soft_tokens` (70, 140,
      280, 560 or 1,120) for Gemma 4 and MedGemma 2: the model card asks 70 or 140 a slice for CT and MRI series. The
      tower's pooling input is sized by the budget now, one program per budget or a budget-sized input
- [ ] The vision tower's attention at about 10,000 patches (a 1,120-token image): 1.7 s on MedGemma 2 E4B and 3.5 to
      4 s on 26B-A4B on the B60, against 0.27 s for a 280-token image; a flash-style attention for the tower
- [x] GGUF: a Gemma 4 vision tower from llama.cpp's mmproj file (`gemma4v`: E2B's clipped linears, 26B-A4B's
      standardization; an audio tower in the same file left out)
- [x] GGUF: expert banks in block formats (a GEMV per expert or per pair up to 64 pairs; past them on the matrix
      engines, passes of up to 64 of an expert's pairs read from its codes: `expert_gemm_block_xmx`)
- [x] GGUF: a matrix-engine GEMV over block formats (`gemv_block_xmx`, from 2 rows: a speculative verify)
- [x] GGUF: Qwen3.8-27B's files that fit a 24 GB card (20 of unsloth's), with MTP; results in docs/gguf_models.md
- [ ] GGUF: one six-prompt bench of Qwen3.8-27B UD-Q6_K_M (1.5 GiB left beside its weights) lost the device once and
      not in eight runs after; check what a step allocates when the card is that full
- [ ] Integrated GPUs: drop a pack's file pages from the page cache as its weights upload (on a 30 GB Arc B390 machine
      a 16 GiB pack lost the device in 2 of 8 loads while the driver still held the previous run's pages)
- [x] GGUF: the 9 to 64 row kernel over block formats (`gemm_block_xmx`: tiles of 8 rows, the weight read once per 32)
- [x] GGUF: Q4_0 at its file's size (a q4 weight without biases, read around 8 by the pack kernels)
- [x] GGUF: `serve <file.gguf>` (an import into a cache, again when the file changes; companions found beside it),
      split files (by the first part; `-hf` downloads every part); docs/decisions/0030, 0031
- [ ] GGUF: the tiled value-head order inside GatedDelta (four small transposes per linear layer now: 1 % of a
      decode step of Qwen3.5-4B at f16)
- [x] Data-aware quantization: AWQ-style scale and clip search in `convert`, calibrated on our own engine
- [x] GPTQ, `convert`'s q4 default (docs/decisions/0040): the LDL form (the paper's codes), act-order, a range search
      a group, damping 0.1; calibration a layer at a time from where the last pass stopped (`StagedCalibration`), expert
      banks an expert at a time; `--method awq-gptq` (AWQ's scales, then GPTQ under the scaled Hessian, the full
      covariance); built-in calibration data (conversations through the model's chat template, prose; 65,536 tokens);
      `xpu-serve perplexity` (KL from a base run). Qwen3-8B KL 0.085 to 0.032, Qwen3-30B-A3B 0.054 to 0.029
- [ ] Calibration speed: the Hessians' products on the device instead of the host (a Gram op, f16 in, f32 out), and
      the Cholesky factor's: Qwen3-8B converts in 7.3 minutes, most of it x^T x on the host; a 27B dense model
      would take over half an hour
- [ ] AWQ's input scales folded into what produces the input (a norm's weight, the rows of up_proj or v_proj), so
      that `awq-gptq` (MMLU 919 of 1,000 against GPTQ's 890 on Qwen3-8B) costs no decode speed and can be the default
- [ ] GPTQ for a drafter's weights (an MTP head's: read by the draft program, rounded to nearest now) and for
      vision towers at q4
- [x] Anthropic `/v1/messages` and `/v1/messages/count_tokens` (blocks, tools, thinking, streaming events)
- [ ] Ollama `/api/chat` and `/api/generate`
- [x] Constrained decoding: `response_format` `json_object` and `json_schema` (a byte grammar, masks from a trie of
      the vocabulary; after the reasoning a prompt leaves open; batched and speculative); docs/decisions/0033
- [x] logprobs: `logprobs` / `top_logprobs` on chat, `logprobs` on text completions, streamed; vLLM's raw_logprobs
      (after a grammar's mask, before penalties); same with drafts verified
- [ ] The prompt's log-probabilities (`echo`, `prompt_logprobs`)
- [x] vLLM's `structured_outputs` (json, regex, choice, EBNF grammar, json_object; the `guided_*` fields refused),
      Anthropic's `output_config.format`, and the automata of grammars shared between requests (docs/decisions/0036)
- [x] `n` choices (chat and text completions; seeds seed + i; the first prefilled, the others copying its prompt;
      streamed by index); greedy `n` above 1, `best_of` and beam search refused as vLLM does
- **Done when:** each item lands as one PR with its parity and E2E tests.

### Model enablement checklist

Every model below is enabled the same way (CLAUDE.md 8.1); a model is done when every box is ticked:

1. Config parsed, unsupported variants refused by name (`models/<arch>/<arch>_config.cpp`, config test)
2. Graph built from shared blocks (`models/common/`), new ops added to the IR, cpu-ref and SYCL first
3. Weights load from the Hugging Face checkpoint (single and sharded)
4. Parity vs Hugging Face fp32: logits cosine and greedy output on cpu-ref (f32) and SYCL (f16)
5. Tokenizer and chat template byte-exact vs Hugging Face; output parser (thinking, tool calls) if the format needs one
6. Packs: `convert` q8 and q4 (AWQ), quality on the parity prompts and MMLU-Pro (25 questions) through the server
7. Fits and runs on the target device (Arc Pro B60, Panther Lake iGPU); bench decode / TTFT at 1k / 4k / 16k
8. Docs: TODO, CLAUDE.md map, README supported list

| # | Model | Hugging Face ID | Notes |
|---|---|---|---|
| 1 | Qwen3.8-27B | `Qwen/Qwen3.8-27B` | Dense `qwen3_5`. **Runs** (text): tiny-checkpoint HF parity with its ratios (cosine 1, greedy exact on cpu-ref and SYCL); q4 g32 pack 19.2 GB (16.2 GiB on device) on one Arc Pro B60: decode 22 tok/s, prefill 831 tok/s at 512 tokens and 945 at 4,096 (1,058 with --prefill-chunk 4096; 630 / 763 before the 2026-11-09 prefill work), MMLU-Pro 76 % (25 q; 3 answers hit the 4,096-token cap); q4 g64: 23.8 tok/s; with its MTP head (`--spec mtp --spec-k 4`): 49.5 tok/s over six chat prompts (3.20 tokens per verify; 52.9 at q4 g128, k = 5). Arc B390: decode 6.9 tok/s, 18.0 with MTP (k = 5; 19.8 at q4 g128), prefill 460 tok/s at 512 tokens (307 before), 270 to 385 at 4,096 (noisy, run to run). q4 (RTN) vs HF fp32 last-token cosine 0.67 to 0.99, as Qwen3.5-4B's q4 (0.87 to 0.99). Against OpenVINO 2026.4.1 GenAI (optimum-intel int4: asymmetric, group 128, int8 head; `llm_bench`, no MTP, prefix cache off), our q4 at the same group size decodes 24.9 vs 23.4 tok/s on the B60 (24.1 vs 23.0 at 4k) and 7.6 vs 7.65 on the B390; OpenVINO prefills 1.5x faster on the B60 at 512 tokens (1,255 vs 831 tok/s; with its int8 activations: 1,086 with f16 activations, as ours) and 1.3x at 4,096 (1,251 vs 945), 1.6x on the B390 at 512. Also from `Qwen/Qwen3.8-27B-FP8` (`docs/decisions/0014`): the same pack layout, speed and MMLU-Pro score. Images (2026-11-27, decision 0032): unsloth's Q4_0 file with its mmproj-BF16 file through `-hf`. To do: prefill (below), AWQ |
| 2 | Qwen3.6-35B-A3B (preferred) | `Qwen/Qwen3.6-35B-A3B` | MoE (3B active). **Runs** (text): tiny-model HF parity; q4 g64 pack 18.9 GiB on one Arc Pro B60, decode ~58 tok/s, prefill ~1,250 tok/s, MMLU-Pro 84 % (25 q); with its MTP head: 85.6 tok/s at k = 2 (59.9 without); the q4 g32 pack against HF fp32 on the real checkpoint (2026-11-11): last-token cosine 0.92 to 0.98 on six prompts, MMLU-Pro 80 %. Also from `Qwen/Qwen3.6-35B-A3B-FP8` (per-expert FP8 tensors; `docs/decisions/0014`): the same pack layout and speed, MMLU-Pro 76 %. Images (2026-11-27, decision 0032): unsloth's UD-Q4_K_M file with its mmproj-BF16 file. To do: Panther Lake, AWQ |
| | Qwen3.5-35B-A3B (older) | `Qwen/Qwen3.5-35B-A3B` | MoE; the Qwen3.5 Gated DeltaNet hybrid |
| | Ornith-1.5-35B-A3B | `ornith-ai/Ornith-1.5-35B-A3B` | A tuned `qwen3_5_moe` (Qwen3.6-35B-A3B's shape). **Runs** (text) from its FP8 release (compressed-tensors, a scale per channel) as a q4 pack, and from its GGUF files (`qwen35moe`); its MTP head and its DFlash drafter. Numbers in model_recipes.md |
| | SenseNova-Loop-9B | `sensenova/SenseNova-Loop-9B` | Qwen3.5-9B with layers 4 to 27 run twice inside two-stream hyper-connections (`sensenova_loop`, the checkpoint's own modeling code). **Runs** (text), measured on the open Preview: HF fp32 parity (f16 cosine 0.999997, greedy and MTP drafts equal); Arc Pro B60 decode 12.2 / 21.1 / 32.6 tok/s at 1k (f16 / q8 / q4), 10.4 / 16.1 / 22.1 at 64k, all three fit 64k tokens on 24 GB; q4 with MTP 56 tok/s (k = 2). Numbers in model_recipes.md. To do: the gated release, vision, Panther Lake |
| | Qwen3.5-9B | `Qwen/Qwen3.5-9B` | Dense `qwen3_5` (32 layers of 4,096, an untied head). **Runs** (text) with no code change: HF fp32 parity of the real checkpoint on six prompts of up to 1,691 tokens (cpu-ref f32: cosine 1, max logit error 5e-5, 32 greedy tokens and the MTP head's drafts equal on all six; Arc Pro B60 f16: cosine 0.999998 or better, greedy equal); 16.7 GiB on the device at f16. Packs: q8 10.4 GB (cosine 0.997 to 0.99996, greedy equal on six of six), q4 g32 7.1 GB (0.90 to 0.99, greedy equal on three of six). Arc Pro B60: decode 21.4 / 38.2 / 61.5 tok/s (f16 / q8 / q4), prefill 3,250 tok/s at 1,024 tokens (f16); with its MTP head at q4 62 to 108 tok/s (k = 4). MMLU-Pro (25 q, thinking off): 72 / 76 / 76 % (f16 / q8 / q4). Images through the family's vision tower (decision 0032; checked on Qwen3.5-4B). To do: Panther Lake, AWQ |
| 3 | Gemma 4 31B | `google/gemma-4-31B-it` | vision tower uses `standardize` |
| 4 | Gemma 4 26B-A4B | `google/gemma-4-26B-A4B-it` | MoE (4B active). **Runs** (text): tiny-checkpoint HF parity of its layout (experts beside the MLP with per-expert scales, K = V global layers with 2 KV heads; cosine 1 on cpu-ref and SYCL f32); q4 g32 pack 17.3 GB on one Arc Pro B60: decode 65.6 tok/s, 84.2 with its assistant at k = 2. q4 vs HF fp32 last-token cosine 0.95 to 0.9997. To do: images (bidirectional attention over image tokens), AWQ |
| 5 | Nemotron 3.5 Lightning (30B-A3B) | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | MoE (3B active) |
| | Nemotron 3.5 Super (120B-A12B, larger) | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` | MoE + vision; int4 and two GPUs |
| 6 | Muse Glimmer 30B | `meta-models/Muse-Glimmer-30B` | |
| 7 | Gemma 4 12B | `google/gemma-4-12B-it` | |
| 8 | LFM3-1.7B | `LiquidAI/LFM3-1.7B` | Dense `lfm3` (13 gated short convolutions, 6 full and 5 sliding attention layers). **Runs** (text): HF fp32 parity of the real checkpoint on cpu-ref and the Arc Pro B60 (f32 cosine 1 and greedy exact on six prompts up to 1,770 tokens; f16 max logit error 0.013; int8 KV cosine 0.99998) and of a tiny checkpoint; tokenizer and chat template byte-exact; thinking, tool calls and streaming through the server. Arc Pro B60: decode 99 / 159 / 206 tok/s (f16 / q8 / q4 g32), prefill 13,500 tok/s at 1k tokens, 10,000 at 16k, 5,200 at 64k (decode 68 to 107 tok/s there); packs 3.46 GB to 1.78 (q8) and 1.20 (q4). q8 vs HF fp32 last-token cosine 0.9998, q4 0.98 to 0.995 (AWQ the same). MMLU-Pro (25 q, thinking on): 60 % f16, 64 % q8, 52 % q4, 60 % q4 AWQ, with 1 / 0 / 4 / 5 answers at the 4,096-token cap: q8 is the pack to serve. To do: Panther Lake |
| 8 | Liquid LFM3-1.7B (main text model) | `LiquidAI/LFM3-1.7B` | small |
| 9 | Flint | `RecursiveSI/flint` | |
| 10 | Granite Docling v2 2B | `ibm-granite/granite-docling-v2-2b` | Document OCR VLM (`GraniteDoclingForConditionalGeneration`, `granite_docling`, Apache-2.0, 2.2B model / 2.68B checkpoint). **Runs** directly via `-hf ibm-granite/granite-docling-v2-2b` (`run`, `serve` behind standard Mistral `POST /v1/ocr` JSON + multipart + SSE `stream: true` and OpenAI/vLLM `POST /v1/chat/completions`): 27×1152 SigLIP 512×512 tile encoder (`1..32` / spread `54` tiles + thumbnail, interleaved `<row_r_col_c>` / `<global-img>` markers), `pixel_shuffle(2)` coarse connector with fixed 2D sinusoidal `[columns \| rows]` pos_embed + 3 DeepStack mergers (`[8, 16, 24]`), 24×2048 Granite 4.0 decoder (embedding `12`, attention `1/128`, residual `0.22`, logits `/8`, exact `1/64` SwiGLU `down_proj` prescale for `f16` stability), and built-in DocLang→Markdown + OTSL table converter. **Arc Pro B60** (`f16`, `5.6 GiB` at `16k` ctx): `docling_technical_report_p1.png` (`1224×1584`, 13 tiles = `3,368` prompt tokens, `564` output tokens) in **`6.63 s`** (`489 ms` vision encode, `7,755 tok/s` prefill, `98.6 tok/s` decode); 100% token-exact parity across `cpu-ref` fp32, SYCL `f32`, and SYCL `f16`. |
| 11 | Cohere Transcribe 2.0 | `CohereLabs/cohere-transcribe-2.0` | Speech recognition + built-in 2-stage word/segment timestamps (`CohereAsrV2ForConditionalGeneration`, `cohere_asr_v2`, Apache-2.0, 2.15B). **Runs** directly via `-hf CohereLabs/cohere-transcribe-2.0` (`run`, `bench`, `serve` `/v1/audio/transcriptions` with `json`/`text`/`verbose_json`/`srt`/`vtt`, `timestamp_granularities[]=word|segment`, `transcript_mode=verbatim|clean`, SSE `stream=true`, and `/v1/realtime` WebSocket): 48×1280 FastConformer encoder (folded BN depthwise conv, QK-RMSNorm + RoPE, 8× Conv2d subsampler) + 8×1024 decoder (mixed `KvCache` self-KV + `KvRead` pre-cached cross-KV) + 2-stage CTC + dilated `Conv1d` + `GroupNorm(1)` alignment head. **Arc Pro B60** (`f16`, 4.10 GiB): 8.43 s clip in **`91.8 ms`** (`RTF 0.0109`, `91.8×` real time, decode `800 tok/s`), **`109.2 ms`** with 10 ms word timestamps (`align 9.6 ms`); 49.40 s multi-chunk clip + timestamps in **`496.8 ms`** (`RTF 0.0101`, `99.4×` real time); `f32` vs `f16` exact text & `0.000 s` word-timestamp parity. |
| 12 | Cohere Transcribe 2.0 nano | `CohereLabs/cohere-transcribe-2.0-nano` | The same `cohere_asr_v2` architecture at 456M (24×768 encoder, 4×1024 decoder, 0.87 GiB VRAM). **Runs** directly via `-hf CohereLabs/cohere-transcribe-2.0-nano`. **Arc Pro B60** (`f16`): 8.43 s clip in **`50.0 ms`** (`RTF 0.0059`, `168.3×` real time, decode `1,460 tok/s`), **`72.8 ms`** with 10 ms word timestamps (`align 10.0 ms`); 49.40 s multi-chunk clip + timestamps in **`307.7 ms`** (`RTF 0.0062`, `160.6×` real time); `cpu-ref` fp32 vs SYCL `f32` vs SYCL `f16` exact text & `0.000 s` word-timestamp parity. |
| 13 | Kokoro 82M | `hexgrad/Kokoro-82M` | Text to speech (Apache-2.0, 82M, StyleTTS 2 + iSTFTNet, 24 kHz, 54 voices). **Runs** directly via `-hf hexgrad/Kokoro-82M` (`run`, `bench`, `serve` `/v1/audio/speech` + `/v1/audio/voices`, streaming SSE/raw audio, voice blending, native `speed`, zero-dep C++ Misaki US/GB G2P + `/phoneme/` passthrough): direct implicit-GEMM 1D XMX DPAS conv (`sycl_conv1d_xmx.cpp`), fused `AdaIN1d+Snake/LeakyRelu`, vectorized 1-barrier `BiLstm`, parallel STFT/iSTFT. **Arc B390 iGPU (`ptl-86`)**: `4.45 s` audio in **`39 ms`** (`RTF 0.009`, `114×` real-time, f16; `101 ms` f32), `11.12 s` in **`105 ms`** (`RTF 0.009`). **Arc Pro B60**: `4.45 s` in **`44 ms`** (`RTF 0.010`, `101×` real-time, f16; `96 ms` f32), `11.12 s` in **`110 ms`** (`RTF 0.010`). Exact `62/62` frame parity vs PyTorch fp32 (`cpu-ref` vs `sycl f32` cos `0.9996`, GPU ops max err `2.75e-4`), ASR-verified English speech. |
| 14 | Ideogram 4.6 dev (NF4) | `ideogram-ai/Ideogram-4.6-dev-nf4` | Later (asked 2026-12-09; released 2026-12-02). Text to image and image editing (diffusers `Ideogram46Pipeline`, a flow-matching DiT); license `ideogram-4-6-non-commercial` (non-commercial use only); gated on the Hub (terms accepted on request; the configs need a token and are not read yet). 13.3 GiB of safetensors: the DiT (`transformer/`, 5.3 GiB: 4.48 GB of bitsandbytes NF4 codes, about 9B weights, with 0.32B bf16 and 0.14B f32 values; the layers kept in bf16 listed in `nf4_keep_bf16.json`), the text encoder (`text_encoder/`, 5.1 GiB), a VAE (0.16 GiB), a flow scheduler, and `magic_prompt_lora/` (a 1.56 GiB LoRA with its own lm_head, chat template, processor config and system prompts: Ideogram's prompt rewriting, presumably on the text encoder as a language model). Needs an NF4 reader (convert to our q4, or decode), image inputs for edits (`/v1/images/edits`) and the LoRA path; served as `/v1/images/generations` like Qwen-Image 2.1 |
| 15 | ZAYA1.5-8B-Diffusion | `Zyphra/ZAYA1.5-8B-Diffusion` | Self-speculative diffusion LLM (`ZayaForCausalLM`, `zaya`, Apache-2.0, 8.8B total / 1.3B active + 0.67B draft heads = 19.02 GB BF16, packs to 6.42 GB Q4). **Runs** (AR + lossless single-forward diffusion `--spec single_forward` / `--spec diffusion`, `zaya` hybrid thinking + `<zyphra_tool_call>` parser, OpenAI `/v1/chat/completions` streaming & tool calling): tiny-checkpoint HF fp32 parity on cpu-ref and SYCL Arc Pro B60 (cosine `1.000000`, max `|diff| 7.45e-7`, 32/32 greedy exact; single-forward canvas hidden states & Markov drafts exact to `1e-4` and 100% token-for-token AR==SF greedy match on cpu-ref & SYCL f32/f16). Real `Zyphra/ZAYA1.5-8B-Diffusion` on Arc Pro B60: BF16 AR `88.5 tok/s` (`16.8 GiB`), Q4 AR `106–118 tok/s` (`5.6 GiB`, prefill `722–1,001 tok/s`), Q4 joint-24-row single-forward diffusion `95.7 tok/s` mixed (`3.03 tok/verify`), `128.3 tok/s` code (`4.26 tok/verify`, `0.48 ms/draft`), `137.3 tok/s` tool-calling+thinking (`4.24 tok/verify`). |
| 16 | Nanbeige4.3-3B | `Nanbeige/Nanbeige4.3-3B` | Looped Llama (`NanbeigeForCausalLM`, `nanbeige`, 22 physical layers × 2 loops = 44 KV slots, inter-loop `model.norm`, `head_dim=128`, GQA 48/8, RoPE `theta=120M`, `vocab=166144`, `Metaspace` `prepend_scheme="first"`, `qwen3_5` thinking + XML tool-call dialect). **Runs** directly via `--hf Nanbeige/Nanbeige4.3-3B` on Arc Pro B60: BF16 (`7,953 MiB`) prefill `576.5 tok/s` / decode `23.3 tok/s` (`317 GB/s` across 2 loops); Q4 RTN pack (`8.34 → 2.83 GB`, `2,698 MiB`) prefill `730.6 tok/s` / decode `73.6 tok/s`; `/v1/chat/completions` separates `reasoning_content` and `content`. |

---

## Robot policies (VLA) — docs/design-vla.md

- [x] Policy kind: `models/policy.h`, `model_kind`, `load_policy`; `src/policy/` runtime (programs per camera subset
      and flow steps, warm-up, timings); `xpu-serve bench <policy-dir>`
- [x] π0.5 (`lerobot/pi05_base`): parity with LeRobot f32 (cpu-ref 5e-6, Arc B390 f16 1e-3), 1 / 2 / 3 cameras
- [x] π0.5 latency, first pass: f16 operands, fusions, fused flash attention (XMX) up to head_dim 128 with SigLIP
      per camera, Concat as one kernel, a cheaper GELU, prompt padded to 32-token buckets (Arc B390, 3 cameras:
      428.5 -> 243.9 ms; design-vla.md §6)
- [x] π0.5 fusions (Arc B390, 3 cameras): residual adds folded into the prefix's GEMMs, written in the residual's
      memory (beta 1; 35 passes over [928, 2048] gone, -4 ms), quant_gemm inputs kept in f16 by their producers (~900
      conversion kernels gone, -2 ms), the expert's K / V concats read in place by the attention GEMMs (about even:
      the copies were cached, the GEMMs doubled). q8 action expert 231 -> 225 ms, f16 244 -> 239 ms
- [x] π0.5 latency, second pass (design-vla.md §6.1; a second Arc B390 laptop, 3 cameras: f16 227.4 -> 215.2 ms,
      q8 expert 216.9 -> 198.0; Arc Pro B60: 124.0 -> 114.7 and 131.2 -> 113.1): the last prefix layer stops at its
      keys and values, a plain GEMM for one KV head, attention in cache-sized chunks of queries on integrated GPUs,
      SigLIP's biases where they cost no pass (key bias dropped, value bias into the output projection's, residual
      biases added by the layer norms), RoPE's angle once per token and pair, the cameras' attention in one launch
      (`AttentionAttrs::block`), and for the q8 expert the few-row kernel's loads and sibling launches. Tried and
      dropped: gate and up in one quant_gemm with the activation, and the gated residual in its epilogue (720
      kernels fewer per call, within noise: the Arc B390 pipelines small kernels, under 1 us each unprofiled;
      XS_SYCL_PROFILE's barriers make them look 10x dearer); the gated MLP in column blocks (5.5 ms slower on the
      Arc B390); the expert's keys and values made in place beside the prefix's (within noise)
- [x] π0.5 on the Arc B390 slower since the compute runtime 26.44 (IGC 2.43.9; 271.3 ms against 219.8 on 26.35, the
      same binary): IGC left the flash attention kernel's arrays of tiles in private memory where its loops over
      them stayed rolled (MT = 2: head_dim 64 and 80, SigLIP's). The loops carry `#pragma unroll` now: 219.6 ms on
      both runtimes
- [x] The third π0.5 latency pass (docs/design-vla.md 6.3): mqa_attention, geglu_gemm, block_attention_d72,
      packed_gemm, few_gemm_*, attention writing f16; 271.3 -> 174.7 ms at 3 cameras on the Arc B390, 116.7 -> 101.3
      on the Arc Pro B60 (device suites and parity on both)
- [x] SmolVLA (`lerobot/smolvla_base`, decision 0043): parity with LeRobot 0.7.0 f32 (cpu-ref 1.4e-6, B60 and
      B390 f32 2.3e-6, f16 8e-4); a call at f16, 1 / 2 / 3 cameras: B60 45.8 / 59.3 / 72.5 ms, B390 54.3 / 71.9 /
      91.7 ms
- [ ] SmolVLA latency: the flow steps are launch-bound (about 4,100 ops a call; 28 of the B60's 62 device ms), and
      the vision tower's head_dim 64 attention runs at about 21 TFLOPS on the fused flash kernel (mark's long-attention
      kernel covers head_dim 64); the expert's attention after a cache copies the prefix's keys each step
- [ ] π0.5 latency, next: a deterministic K split for the shapes still on oneMKL (the prefix down projection, SigLIP
      fc2, the prefix output projection at 3 cameras: about 1.2 ms, ranges added in K order behind per-tile
      counters); RoPE reading f16 (the q and k projections then write f16); the expert's attention (about 25 us a
      call, 180 calls); tuning packed_gemm / few_gemm's shapes for the Arc Pro B60 (chosen on the Arc B390)
- [x] Generic weight quantization by a graph rule (`convert --scope bandwidth|all`): weights of matmuls with a
      step-dependent row count or at most 64 rows per call; policies convert too. π0.5 q8 (the rule picks the action
      expert): 245 -> 231 ms at 3 cameras on Arc B390, actions cosine 0.99999; q4 misses the 0.999 gate
- [x] SYCL quant_gemm: quantized matmuls of 9 to 64 rows read the q8 / q4 weight once and dequantize in registers
      (DPAS and 2D block load builtins), 2.5 to 4x the dequantize + GEMM path
- [x] quant_gemm, second pass (Arc B390, M = 9 to 64): K split between the sub-groups of a work-group (partial sums
      added in local memory instead of written out), scales loaded once per group, q8 codes to f16 two at a time,
      one 16-feature column at 8 row tiles (no spills): q4 1.1-2.7x, q8 at 64 rows 1.4x, q8 at 9 rows 1.1x. Staging
      x in local memory and prefetching codes a step ahead measured no faster (x tiles were not the limit)
- [x] quant_gemm, third pass: 64 bytes of codes a lane and 32 rows of x a load, B built a slice at a time, one
      feature tile past 32 rows (q4 no longer spills at 7 row tiles: 60 -> 8.5 ms for 0.9 GB at 50 rows on the Arc
      Pro B60; 9 to 32 rows 15 to 18 % faster, q8 8 to 13 %), up to four weights of one x in a launch, and used up to
      64 rows on discrete cards too (`--backend-opt few_rows=N`)
- [ ] quant_gemm's arithmetic: at q8 the dequantization (not the loads) bounds a sub-group, about 1 us per 16
      columns of 32 features on the Arc Pro B60; the GEMV's trick (codes as 1024 + c, scales applied to group sums)
      would remove most of it. A launch's fixed cost (8 to 12 us) is the other half at a policy's sizes
- [ ] q4 for policies: AWQ-style calibration on policy activations (or q4 with q8 for the most sensitive matmuls)
- [ ] Flash attention at head_dim 256 (Gemma): 8 rows per sub-group fill the registers, so every K/V tile feeds one
      DPAS and oneMKL's GEMMs match it; needs K/V or P shared across sub-groups through local memory. Tried on Arc
      B390 (pi05, 2026-11-09): the joint_matrix kernel with one 8-row tile per sub-group and the 8 query heads of a
      KV head in one work-group spilled 2 KB (Q in registers), 450-580 bytes with Q read from local memory (32 or 16
      keys per block), and ran 10-15 ms slower per call than the GEMM path; it needs hand-placed DPAS (as quant_gemm)
- [ ] Low precision on Panther Lake: the B390 compiles fp8 (E4M3 / E5M2) DPAS but returns wrong results; int8 DPAS is
      exact at ~122 TOPS (2x f16). A w8a8 path is the low-precision option there (lossy, opt-in)
- [x] Normalization statistics (LeRobot's four modes) and resize-with-pad for other image sizes (decision 0041):
      `lerobot/pi05_libero_finetuned_v044` loads and matches LeRobot's whole pipeline (B60 f32 3.6e-6, f16 1e-3);
      its LIBERO success rate through LeRobot's own eval loop (`tests/parity/policy/libero_eval.py`)
- [x] Policy service and API (JSON): `xpu-serve serve <policy-dir>` mounts `/v1/policy/info`, `/v1/policy/act` (base64
      PNG / JPEG or raw RGB, fixed noise optional, requests fail by name), a latest-wins one-slot queue (a waiting call
      is answered 409 when a newer one arrives) and `/ready` after warm-up (`--cameras N`). pi05 on Arc B390: actions
      identical to policy-eval, 199-218 ms per call at 2 cameras (~20-30 ms of it HTTP and JSON)
- [ ] Policy API next: msgpack bodies (no base64), the openpi-compatible WebSocket, RTC (previous chunk + delay)
- [ ] More policies: π0, SmolVLA, GR00T N1.6 / N1.7, π0-FAST (through the language engine), OpenVLA-OFT

## Decision models (the System One API) — docs/decisions/0015

- [x] `DecisionModel` as a third model kind; the runtime runs the steps a model names (`src/decision/`)
- [x] `POST /v1/systemone` (TypeSafe's System One, OpenAPI 0.2.0): noul, choice, score; the API's 422 / 400 bodies;
      `GET /v1/models` in its shape and OpenAI's; `Server-Timing`
- [x] Clef-Flash (`Cloudflare/clef-flash`, Qwen3.5-9B + a joint schema head): its prompt token for token, the head as
      four programs of the decoder's session; parity with its Python code (tiny and released checkpoints), 25 test
      decisions end to end on the Arc Pro B60
- [x] `run --request`, `bench` (latency, `--state-tokens`), `tests/e2e/systemone_eval.py`
- [x] pplx-decider-flash-v1.2 (`perplexity-ai/pplx-decider-flash-v1.2`, Qwen3.5-4B): whole-prompt attention in the
      full-attention layers, a read-out at a marker per question, the checkpoint's temperature; long requests split
      by question; parity with its package (tiny and released checkpoints), 25 test decisions end to end
- [ ] pplx-decider past a few thousand tokens: its single step is slower per token than a chunked prefill
- [x] OpenJev (`openjev/openjev`, Qwen3.8-27B) and any chat model, `--readout openjev|letters`: a prompt per question,
      the logits of the option letters, its helper's calibration and many-option composition; the state read once
      (the last step undone whole: `Session::truncate`); parity with the helper on a tiny checkpoint, the q4 pack
      against the checkpoint in fp32 on 25 test decisions
- [x] d1 (`LiquidAI/d1-2B`, LFM3-VL's text decoder, docs/decisions/0019): `prompt.py`'s prompt token for token,
      each option's best logit from the output layer's rows on the host, the calibrated temperature by bucket; a
      question at a time after the state, measured on the Arc Pro B60 (parity, latency, packs)
- [x] d1 packing: up to `d1_set_size` (16) questions after one state, as its code reads a request by default
      (attention in groups on the full-attention layers: a graph op attribute, cpu-ref and the three SYCL paths;
      `--set-size`); parity with its own code at set sizes 16 and 1 on cpu-ref (tiny and released checkpoints)
- [ ] d1 packing on the Arc Pro B60: attention in groups on every lowering (device tests), parity at f16 and f32
      at set size 16, the latency of a request of several questions
- [ ] Decisions and chat from one server for a language model read with `--readout`
- [ ] OpenJev's question parts of 65 to about 200 tokens take about 345 ms on the Arc Pro B60 where parts of up to
      64 take about 140 ms: above `few_rows` (64 at most) a q4 step dequantizes every weight for its GEMMs
- [ ] Images (`assets`, box questions): needs the Qwen3.5 vision tower
- [x] Packs of decision checkpoints (`convert`): q8 keeps the answers, q4 changes one in eight on 300 MMLU-Pro
      questions (answers the model is unsure of); slower than f16 on the Arc Pro B60
- [ ] GPTQ and AWQ for decision checkpoints (calibrating on decision requests through their own programs, which run
      several steps a request: needs its own calibration runner and a corpus of requests); round to nearest now. AWQ
      tried through the language-model path: a quarter to a third less probability shift at q4
- [ ] A prefill from quantized weights that does not dequantize every weight each step: it costs a Clef-Flash pack
      50 to 65 ms a step on the Arc Pro B60, which makes packs of decision models slower than f16
- [ ] Batching several requests into one step
- [x] Laya (`convaiinnovations/laya`: the root model, `typed-decisions/`, `multilingual/`) and Julia-1
      (`SupersonicLabs/Julia-1`): ModernBERT encoders read at a mask token per option, a sequence per question; the
      graph's non-causal window made symmetric (ModernBERT's local attention); one model with each one's policy
      (Laya cuts as its reference, Julia-1's strict encoding refuses); parity with their code on cpu-ref (tiny and
      released checkpoints, refusals included), 25 test decisions through the server on cpu-ref (docs/decisions/0018)
- [ ] Laya and Julia-1 on the Arc Pro B60: parity (`XS_PARITY_BACKEND=sycl`), the 25 decisions, latency
- [ ] Laya and Julia-1: the questions of a request in one step (Attention's `block`, or a key bias over padding)
- [ ] q8 / q4 packs of Laya and Julia-1 (`convert` refuses them: a pack does not carry their folders)
- **Done when:** each model answers as its reference code does and a System One client cannot tell the servers apart.

---

## Embedding models (`POST /v1/embeddings`) — docs/decisions/0017

- [x] `EmbeddingModel` as a fourth model kind (a sentence-transformers checkpoint: `modules.json` with a Pooling
      module); the pipeline read as sentence-transformers reads it (mean or CLS pooling, Normalize when listed, the
      longest input), everything else refused by name; the runtime and its service (`src/embedding/`)
- [x] BERT (all-MiniLM-L6-v2, bge-small-en-v1.5) and NomicBERT (nomic-embed-text-v1.5, read to 8192 tokens after
      training on 2048): parity with sentence-transformers on cpu-ref (tiny and released checkpoints, up to 8192 tokens)
- [x] `POST /v1/embeddings` as OpenAI's (text, token ids, float or base64, OpenAI's 400s naming the field; `dimensions`
      only the model's own; over-long inputs refused); `run --prompt`, `bench` (latency by length, throughput)
- [x] Text through the checkpoints' WordPiece tokenizers: each text's ids are sentence-transformers'
      (`embedding_parity.cpp` with `XS_EMBEDDING_TEXTS=1`; bge's `do_lower_case` as sentence-transformers 6 applies it)
- [ ] Parity and timing on the Arc Pro B60 (f16 and f32)
- [ ] Several inputs of a request in one step (padded with a key bias, or Attention's `block` for inputs of one length)
- [ ] Shorter embeddings (`dimensions`) for checkpoints that declare them (Matryoshka)
- [ ] The rerank and score APIs (cross-encoders)
- [ ] Packs of embedding models (`convert` refuses them by name)
- **Done when:** a client of OpenAI's embeddings API gets sentence-transformers' vectors from the GPU at a speed
  measured against vLLM's.

---

## Text to image (`POST /v1/images/generations`) — docs/decisions/0042

- [x] `ImageModel` as a fifth model kind (a diffusers pipeline: model_index.json and a folder a component); the
      runtime and its service (`src/imagegen/`); `run --prompt --out`, `bench`, `serve`; `--text-encoder-device`
- [x] Qwen-Image 2.1: Qwen3-VL's text decoder, the DiT as a prefix program and a step program over one session's KV
      slots (guidance on a second sequence), the VAE's decoder, the flow schedule; parity with diffusers in fp32 on a
      tiny pipeline (cpu-ref and the B60, f32 and f16) and the release (the B60, f16)
- [x] IR: RoPE over adjacent pairs; attention after a cache (the prefix's keys and the step's); the SYCL backend's
      Conv2d in bands of output rows, a head past 512 channels on the GEMM path
- [x] OpenAI's images API with vLLM-Omni's fields (seed, num_inference_steps, negative_prompt, true_cfg_scale), PNG
      and JPEG, every other field refused by name
- [x] GGUF files of the DiT (unsloth/Qwen-Image-2.1-GGUF: no metadata, ComfyUI's names, gate and up fused, txt_in in
      BF16) and of Qwen3-VL's text decoder (`qwen3vl`), with the release's VAE and processor (`convert --base
      --text-encoder`); Q8_0 of both on one B60, PSNR 43 dB against the release at f16
- [x] Every size on one B60 at Q8_0 (up to 2528 x 1696): the decoder in stages, its up blocks over windows of rows
      sized to the memory left (the whole decoder's image), the denoiser's values freed for it; the SYCL backend
      refuses an allocation past what the device holds instead of losing the device
- [x] The decoder's stage boundaries stay on the device (graph.h's buffers) and its channel norms run in place: a
      decode 3.3 -> 2.1 s at 1024 x 1024, 9.7 -> 3.4 s at 1536 x 1024, 29 -> 10.6 s at 2048 x 2048
- [ ] f16 activations in the decoder's convolutions (half its memory, bigger windows); a stage's input buffer freed
      once the stage is done
- [x] Serve a DiT's GGUF file by its path (`--base`) or `-hf unsloth/Qwen-Image-2.1-GGUF:Q8_0` (the base from its
      model card, the text decoder's file at the DiT's quantization from unsloth/Qwen3-VL-8B-Instruct-GGUF, imported
      into the cache once; hub/pipeline_source.h)
- [ ] q8 / q4 packs of the release (`convert`: the denoiser's and the text encoder's matmuls; refused by name now)
- [x] Attention over the image's tokens on the matrix engines at 65 to 70 TFLOPS (`sycl_long_attention.cpp`, five
      times FlashKernel's): a step 1.78 -> 1.17 s at 1024 x 1024 and 17.8 -> 6.3 s at 2048 x 2048 on one B60; a
      1024 x 1024 image in 50.9 s (vLLM-Omni on two B60s: 54.5 s)
- [x] The VAE's convolutions on the matrix engines (`sycl_conv_xmx.cpp`, 57 to 91 TFLOPS), the upsampler's over the
      half-resolution map: a decode 2.1 -> 0.56 s at 1024 x 1024 and 10.6 -> 2.7 s at 2048 x 2048
- [x] The step's values in f16 between matrix-engine kernels: its runs take at least 16 tokens (`Graph::min_tokens`,
      images at least 64 pixels a side), so the backend plans its `kT` values as a static shape's: a step 1.18 -> 1.02 s
      at 1024 x 1024 and 6.28 -> 5.41 s at 2048 x 2048; images of 42.2 s and about 219 s on one B60 (vLLM-Omni on two:
      54.5 and 240)
- [ ] More speed: the MLP's down projection at 2048 x 2048 (oneMKL 56 TFLOPS there; the packed GEMM, 79 alone, was
      slower in the engine with its weight packed each call), q / k norms and RoPE in one pass, fused modulated norms
      and gated residuals, attention after the cache reading its two key buffers
- [ ] Image editing (`/v1/images/edits`): condition images through Qwen3-VL's vision tower and the VAE's encoder (up
      to 10), RGBA layers; the Turbo variants (fixed sigmas) and LoRA adapters
- **Done when:** a client of OpenAI's images API gets Qwen-Image 2.1's images from one B60 at least as fast as
  vLLM-Omni on two. Met (ad8ae82): 42.2 s against 54.5 at 1024 x 1024, 219.6 s against 240 at 2048 x 2048.

## World models

- [ ] `WorldModel` kind and `world/` runtime; first model: V-JEPA 2-AC (planning, batch axis) or Matrix-Game
      (interactive streaming)
- [ ] Ops: Conv2d / Conv3d, GroupNorm, Upsample, 3-D RoPE, block-causal masks, a batch dim

## Audio models

- [x] `audio/`: decoding (WAV, MP3, FLAC; other containers refused by name), torchaudio's resampling, Qwen3-ASR's log-mel features (Whisper's math), checked against libsndfile, torchaudio and transformers
- [x] Graph op Conv2d (strided, padded per side, dilated, grouped), cpu-ref and SYCL (im2col + GEMM)
- [x] Media by modality: `MediaInput` with encoder runs, `AudioEncoder` beside `VisionEncoder`, an encoder session per
      modality; chat `input_audio` parts; `run --audio`
- [x] Qwen3-ASR (released and transformers' layouts; tokenizer from vocab.json + merges.txt): parity with
      transformers fp32 on cpu-ref and the B60 (f32 and f16); `POST /v1/audio/transcriptions` (json, text, streamed
      events; timestamps and translations refused by name); long audio cut at quiet points; the reference's limit of
      4,096 reply tokens and its clean-up of repeated text — docs/decisions/0023
- [x] Measured on the B60 (1.7B at f16, q8, q4; 0.6B at f16 from `-hf`): word error rate, latency by clip length,
      first streamed text, memory
- [x] Long audio: encoder programs (eight windows a run while that many remain), Conv2d's unfold with 32-bit indices,
      log-mel on threads, pieces sized to the server's context (a long clip was cut off at the default 8,192 tokens):
      first text of 10 minutes 2.9 s -> 1.0 s, the whole 19.7 s -> 15.8 s (q8)
- [x] Realtime transcription: `GET /v1/realtime`, OpenAI's GA transcription session (server VAD by frame energy, or
      client commits), turns transcribed whole in order — docs/decisions/0024
- [ ] Realtime: G.711 formats; a model VAD (Silero) or `semantic_vad`; text while a turn is still going
- [ ] Timestamps: Qwen3-ForcedAligner (`verbose_json`, `srt`, `vtt`, `timestamp_granularities[]`)
- [x] Qwen3-Omni's thinker, text and audio in: the audio encoder shared with Qwen3-ASR (`models/qwen3_audio`), the
      Qwen3 decoder with mixture-of-experts layers, the `qwen3` dialect (JSON tool calls); parity with transformers on
      tiny checkpoints, a q4 pack on one Arc Pro B60 — docs/decisions/0025
- [x] Qwen3-Omni images: Qwen3-VL's vision tower (`models/qwen3_vision`) and its deepstack rows, rotary positions
      apart from cache positions (each token's position on three axes, the Rope op's axis per frequency),
      `--image-max-pixels`; parity with transformers on tiny checkpoints, the q4 pack on one Arc Pro B60 — 0025
- [ ] Qwen3-Omni video: frames from a container (MP4 / H.264 needs a decoder this repository does not have yet: to
      be decided), time-scaled t positions, audio interleaved with frames by time
- [ ] Qwen3-Omni speech out: talker, code predictor, Code2Wav (`/v1/audio/speech`, chat `modalities`)
- [x] Image generation & editing: Qwen-Image-2.1 (`/v1/images/generations`) and Ideogram 4.6 dev NF4 (`/v1/images/generations`, `/v1/images/edits`, native `BlockFormat::NF4`, multi-reference VAE encoding, `diff_snapback`)
- [ ] Whisper-style encoder-decoders (cross-attention)

## Text to speech (`POST /v1/audio/speech`) — docs/decisions/0044

- [x] Fish Audio S2 Pro (`fishaudio/s2-pro` read in place, `codec.pth` through a native PyTorch checkpoint reader;
      ggml-org's GGUF files, Q8_0 and BF16, with their mmproj, `-hf ggml-org/s2-pro-GGUF[:QUANT]`): parity with
      fish-speech fp32 (logits 3e-5 at f32, codec SNR 115 dB, a clip's codes all equal, greedy frames all equal);
      vLLM-Omni's speech API (wav, pcm, flac, mp3, opus; SSE and raw streams; speed by a phase vocoder; sample_rate;
      cloning by ref_audio or an uploaded voice; seed 42 by default) and voices endpoints; every API reply transcribed
      back by Qwen3-ASR; xs-chat's Speech tab
- [x] Streaming without gaps: pieces of 16 frames, each made before the one before it has played (Q8_0; BF16 and the
      release are slower than real time)
- [x] A voice per speaker: `voice`, `ref_audio` and `ref_text` as arrays (entry i speaker i's), fish-speech's
      multi-reference prompt; speaker tags alone give a second voice for 1 to 2 seeds in 13 (model_recipes.md);
      xs-chat's Speech tab picks a voice for each speaker in the text
- [x] The code predictor's nine steps as one program, its codes drawn on the device (graph op Sample, from the host
      sampler's stream): 22.6 to 20.6 ms a frame, now bandwidth-bound (its matmuls at 370 to 410 GB/s)
- [ ] Speed: a q8 code predictor (opt-in: the publishers keep it BF16; half the predictor's bytes); the codec's 1-D
      convolutions on a kernel of their own (the im2col path today: about 0.1 s a second of audio); reference-encoder
      buckets (it runs over 30 s whatever the clip: 1.1 s); a Graph op for the transposed convolution's phase shuffle;
      Sample's sort a top-k selection when top_k is small (0.46 ms a frame)
- [ ] Several requests at once (vLLM-Omni batches four a step)
- [ ] `/v1/audio/speech/stream` (text in pieces over a WebSocket), `/v1/audio/speech/batch`
- [x] Kokoro-82M (`hexgrad/Kokoro-82M` read in place via `kokoro-v1_0.pth` + `voices/*.pt`, `-hf hexgrad/Kokoro-82M`,
      embedded Apache-2.0 Misaki US/GB G2P, 54 voices + blending, native `speed`, `/v1/audio/{speech,voices}`): `39 ms`
      (`RTF 0.009`, `114×` real-time) on Arc B390 iGPU and `44 ms` (`RTF 0.010`, `101×` real-time) on Arc Pro B60 for
      `4.45 s` audio in f16.
- [ ] Fish Audio Drama 3 (`fishaudio/drama-3`: a Qwen3.5 MoE backbone, a codebook tower, the same codec)
- [ ] Qwen3-TTS (CustomVoice, VoiceDesign, Base), and Qwen3-Omni's talker

---

## Phase 7: Packaging and release

- [ ] Linux release build (bundled runtimes), Windows release build
- [ ] Docker image
- [ ] Install and quick-start docs
- [ ] Versioning, CHANGELOG, release checklist
- **Done when:** a clean machine goes from download to a served model with two commands.
