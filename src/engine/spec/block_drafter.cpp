#include "engine/spec/block_drafter.h"

#include <algorithm>

#include "util/error.h"

namespace xs::spec {

namespace {

const BlockDrafting& block_of(const Speculation& spec) {
    XS_CHECK(spec.block() != nullptr, "spec: ", spec.drafter_name(), " is not a block drafter");
    return *spec.block();
}

}  // namespace

BlockDrafter::BlockDrafter(const Speculation& spec, Session& session) : block_(block_of(spec)), session_(session) {}

int BlockDrafter::max_drafts() const {
    return static_cast<int>(block_.block_drafts());
}

void BlockDrafter::target_inputs(int64_t start, int64_t n, bool prefill, TensorMap& inputs) {
    last_prefill_ = prefill;
    block_.prepare_target(start, n, prefill, inputs);
}

void BlockDrafter::add(const TensorMap& outputs, int64_t keep, const Fed& step) {
    if (block_.target_rows().empty()) return;
    const int64_t start = step.start;
    const auto fed = static_cast<int64_t>(step.tokens.size());
    XS_CHECK(keep >= 1 && keep <= fed, "spec: ", keep, " rows kept of a step of ", fed);
    rows_.clear();
    if (block_.single_forward()) {
        const int64_t accepted = last_prefill_ ? 0 : (keep - 1);
        const int64_t drafts = block_.block_drafts();
        for (const std::string& name : block_.target_rows()) {
            const auto it = outputs.find(name);
            XS_CHECK(it != outputs.end(), "spec: the target's run gave no '", name, "' for single-forward drafting");
            const HostTensor& t = it->second;
            XS_CHECK(t.dtype() == DType::F32 && t.rank() == 2 && t.dim(0) >= drafts + 1,
                     "spec: single-forward '", name, "' is ", dtype_name(t.dtype()), " ", dims_to_string(t.shape()));
            const int64_t width = t.dim(1);
            const int64_t max_row = t.dim(0) - 1;
            HostTensor picked(DType::F32, {drafts, width});
            for (int64_t i = 0; i < drafts; ++i) {
                const int64_t src_row = std::min(accepted + 1 + i, max_row);
                std::copy_n(t.data<float>() + src_row * width, width, picked.data<float>() + i * width);
            }
            rows_[name] = std::move(picked);
        }
        at_ = start + keep;
        return;
    }
    for (const std::string& name : block_.target_rows()) {
        const auto it = outputs.find(name);
        XS_CHECK(it != outputs.end(), "spec: the target's run gave no '", name, "' for its block drafter");
        const HostTensor& t = it->second;
        XS_CHECK(t.dtype() == DType::F32 && t.rank() == 2 && (t.dim(0) == fed || (t.dim(0) == 1 && keep == fed)),
                 "spec: '", name, "' is ", dtype_name(t.dtype()), " ", dims_to_string(t.shape()), " after a step of ",
                 fed, " tokens of which ", keep, " are kept");
        const int64_t row = t.dim(0) == fed ? keep - 1 : 0;
        HostTensor last(DType::F32, {1, t.dim(1)});
        std::copy_n(t.data<float>() + row * t.dim(1), t.dim(1), last.data<float>());
        rows_[name] = std::move(last);
    }
    at_ = start + keep;
}

void BlockDrafter::truncate(int64_t n) {
    if (n != at_) reset();  // the rows held are another token's: the target runs again before the next draft
}

void BlockDrafter::reset() {
    rows_.clear();
    at_ = -1;
    last_prefill_ = false;
}

std::vector<int32_t> BlockDrafter::propose(int32_t pending, int k) {
    XS_CHECK(k >= 1 && k <= max_drafts(), "spec: ", k, " drafts of a block of ", max_drafts());
    if (block_.single_forward()) {
        XS_CHECK(at_ >= 0 && !rows_.empty(), "spec: single-forward drafter has no canvas rows held");
        inputs_.clear();
        block_.prepare_block(pending, at_, inputs_);
        for (const auto& [name, row] : rows_) inputs_[name] = row.clone();
        TensorMap out;
        session_.run(kDraft, inputs_, out);
        std::vector<int32_t> drafts = block_drafts(out);
        XS_CHECK(static_cast<int>(drafts.size()) >= k, "spec: single-forward draft head gave ", drafts.size(),
                 " drafts, ", k, " asked");
        drafts.resize(static_cast<size_t>(k));
        return drafts;
    }
    // The draft program's slots hold what the target's programs appended: the positions before the pending token.
    const int64_t position = session_.num_cached(kDraft);
    inputs_.clear();
    block_.prepare_block(pending, position, inputs_);
    if (!block_.target_rows().empty()) {
        XS_CHECK(at_ == position, "spec: the block drafter holds the target's rows of position ", at_ - 1,
                 ", the draft follows position ", position - 1);
        for (const auto& [name, row] : rows_) inputs_[name] = row.clone();
    }
    TensorMap out;
    session_.run(kDraft, inputs_, out);
    session_.truncate(kDraft, position);  // the block's rows were drafts, not the sequence
    std::vector<int32_t> drafts = block_drafts(out);
    XS_CHECK(static_cast<int>(drafts.size()) >= k, "spec: the block program gave ", drafts.size(), " drafts, ", k,
             " asked");
    drafts.resize(static_cast<size_t>(k));
    return drafts;
}

std::vector<int32_t> block_drafts(const TensorMap& outputs) {
    if (const auto it = outputs.find("drafts"); it != outputs.end()) {
        const HostTensor& d = it->second;
        XS_CHECK(d.dtype() == DType::I32, "spec: drafts output is ", dtype_name(d.dtype()));
        return {d.data<int32_t>(), d.data<int32_t>() + d.numel()};
    }
    const HostTensor& cand = outputs.at("candidates");
    const HostTensor& scores = outputs.at("scores");
    XS_CHECK(cand.dtype() == DType::I32 && cand.rank() == 2 && scores.dtype() == DType::F32 &&
                 scores.shape() == (Dims{cand.dim(0), cand.dim(1), cand.dim(1)}),
             "spec: block outputs are candidates ", dtype_name(cand.dtype()), dims_to_string(cand.shape()),
             " and scores ", dtype_name(scores.dtype()), dims_to_string(scores.shape()));
    const int64_t n = cand.dim(0);
    const int64_t width = cand.dim(1);
    std::vector<int32_t> drafts;
    int64_t from = 0;  // the candidate the draft before took
    for (int64_t i = 0; i < n; ++i) {
        const float* row = scores.data<float>() + (i * width + from) * width;
        from = std::max_element(row, row + width) - row;
        drafts.push_back(cand.data<int32_t>()[i * width + from]);
    }
    return drafts;
}

}  // namespace xs::spec
