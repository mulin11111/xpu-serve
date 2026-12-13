#pragma once

// A block drafter's runner (BlockDrafting: DFlash, DSpine, DSpark): one run of the draft program proposes the whole
// block. The drafter reads the target through state the target's own programs write; what it reads of the last token
// alone (BlockDrafting::target_rows) waits here between the target's run and the draft's.

#include <cstdint>
#include <span>
#include <vector>

#include "engine/spec/drafter.h"

namespace xs::spec {

class BlockDrafter final : public Drafter {
public:
    BlockDrafter(const Speculation& spec, Session& session);

    std::span<const std::string> target_outputs() const override { return block_.target_rows(); }
    void target_inputs(int64_t start, int64_t n, bool prefill, TensorMap& inputs) override;
    int max_drafts() const override;
    bool fixed_k() const override { return block_.single_forward(); }
    using Drafter::add;
    void add(const TensorMap& outputs, int64_t keep, const Fed& fed) override;
    void flush() override {}
    std::vector<int32_t> propose(int32_t pending, int k) override;
    void truncate(int64_t n) override;
    void reset() override;

private:
    const BlockDrafting& block_;
    Session& session_;
    TensorMap inputs_;
    TensorMap rows_;    // target_rows() of the token at position at_ - 1 (or sliced canvas rows for single_forward)
    int64_t at_ = -1;   // -1: none held
    bool last_prefill_ = false;
};

// The drafts of a block program's outputs (BlockDrafting): "drafts" as they are, or the path through "candidates"
// that takes the best score of each row in turn, starting from row 0.
std::vector<int32_t> block_drafts(const TensorMap& outputs);

}  // namespace xs::spec
