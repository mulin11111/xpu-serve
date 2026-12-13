#include "engine/spec/drafter.h"

#include "engine/spec/block_drafter.h"
#include "engine/spec/chain_drafter.h"
#include "util/error.h"

namespace xs::spec {

std::unique_ptr<Drafter> make_drafter(const Speculation& spec, Session& session, int64_t sequence) {
    XS_CHECK((spec.chain() != nullptr) != (spec.block() != nullptr), "spec: drafter ", spec.drafter_name(),
             " must draft by chain or by block");
    if (spec.block() != nullptr) return std::make_unique<BlockDrafter>(spec, session);
    return std::make_unique<ChainDrafter>(spec, session, sequence);
}

int64_t draft_step_tokens(const Speculation& spec, int64_t prefill_chunk) {
    if (const BlockDrafting* block = spec.block()) return block->single_forward() ? 0 : block->block_drafts() + 1;
    const ChainDrafting* chain = spec.chain();
    XS_CHECK(chain != nullptr, "spec: drafter ", spec.drafter_name(), " must draft by chain or by block");
    return chain->drafter_keeps_state() ? prefill_chunk : 1;
}

}  // namespace xs::spec
