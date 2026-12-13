#pragma once

// The drafter side of speculative decoding (DESIGN.md 10): what proposes the tokens a verify step checks. The engine
// owns the loop (verify, acceptance, rollback) and drives the model's drafter through this interface, whatever its
// way of drafting (models/model.h: ChainDrafting, BlockDrafting).

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "models/model.h"

namespace xs::spec {

// The programs of a session speculating with the model's drafter (Speculation), in the order the engine compiles them.
// A drafter without a program of its own (prompt lookup, ngram_drafter.h) prefills with the step graph and verifies
// with the batch graph (EngineOptions::ngram). kBatchDraft: a chain drafter's program over several sequences
// (Speculation::batch_draft_graph), when the session holds it (EngineOptions::batch_draft).
enum Program : size_t { kStep = 0, kPrefill = 1, kVerify = 2, kDraft = 3, kBatchDraft = 4 };

class ChainDrafter;

// What one run of the target was fed: `tokens` at cache positions start, start + 1, ..., each at its rotary position
// (empty: its cache position on every axis), and `embeddings` empty or one entry per token, the row of `width`
// values that replaced its embedding (an image's soft token) or nullptr. The rows are read during the call only.
struct Fed {
    int64_t start = 0;
    std::span<const int32_t> tokens;
    std::span<const RotaryPosition> positions;
    std::span<const float* const> embeddings;
    int64_t width = 0;
};

class Drafter {
public:
    virtual ~Drafter() = default;
    // The outputs of the target's prefill and verify programs the drafter reads, beside the engine's own.
    virtual std::span<const std::string> target_outputs() const = 0;
    // Extra inputs the drafter adds to a target run feeding `n` tokens from cache position `start` (`prefill`:
    // true for a prefill chunk, false for a verify step). Default: none.
    virtual void target_inputs(int64_t /*start*/, int64_t /*n*/, bool /*prefill*/, TensorMap& /*inputs*/) {}
    // The most drafts a round can ask for.
    virtual int max_drafts() const = 0;
    // True when the verify program is sized for a fixed full round of max_drafts() + 1 tokens (single-forward).
    virtual bool fixed_k() const { return false; }
    // The target ran `fed` and its first `keep` rows count (a verify keeps the accepted ones); `outputs` holds
    // target_outputs() of that run.
    virtual void add(const TensorMap& outputs, int64_t keep, const Fed& fed) = 0;
    // The same for `tokens` of text at positions start, start + 1, ... (every axis).
    void add(const TensorMap& outputs, int64_t keep, int64_t start, std::span<const int32_t> tokens) {
        add(outputs, keep, Fed{start, tokens, {}, {}});
    }
    // The end of a prefill chunk: bounds what waits in the drafter.
    virtual void flush() = 0;
    // Drafts `k` tokens after `pending`, the token after the last row added.
    virtual std::vector<int32_t> propose(int32_t pending, int k) = 0;
    // The target kept its first `n` positions.
    virtual void truncate(int64_t n) = 0;
    virtual void reset() = 0;
    // After reset(): the sequence holds `tokens` (-1 for a media item's), copied from another without a run of the
    // target. A drafter that reads only the tokens takes them; one that reads the target's outputs starts after them.
    virtual void adopt(std::span<const int32_t> /*tokens*/) {}
    // A chain drafter, whose rounds can run in steps beside other sequences'; null for any other.
    virtual ChainDrafter* as_chain() { return nullptr; }
};

// The runner of the model's way of drafting: over `session`, whose programs are in Program order, for `sequence`.
std::unique_ptr<Drafter> make_drafter(const Speculation& spec, Session& session, int64_t sequence = 0);

// The most tokens one run of the draft program (kDraft) feeds, what a session reserves for it
// (SessionOptions::max_step_tokens): a chain drafter that keeps its own KV runs a prefill chunk's pairs at once at the
// chunk's end (Drafter::flush), so it needs its slots at the whole context and a chunk's step; one that does not
// starts each run from the last pair alone; a block drafter runs its block after the pending token.
int64_t draft_step_tokens(const Speculation& spec, int64_t prefill_chunk);

}  // namespace xs::spec
