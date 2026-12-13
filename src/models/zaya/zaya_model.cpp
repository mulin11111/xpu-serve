#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "models/common/blocks.h"
#include "models/config_util.h"
#include "models/zaya/zaya.h"
#include "util/error.h"
#include "util/half.h"
#include "util/log.h"

namespace xs::zaya {
namespace {

using graph::Graph;
using graph::kT;
using graph::Value;

constexpr const char* kCanvasHidden = "canvas_hidden";

// Builds the [C, 2] depthwise causal conv weight [1, 0] that delays a [T, C] sequence by 1 token (zero at t = 0).
HostTensor delay1_weight(int64_t channels) {
    HostTensor w(DType::F32, {channels, 2});
    float* p = w.data<float>();
    for (int64_t c = 0; c < channels; ++c) {
        p[2 * c + 0] = 1.0f;
        p[2 * c + 1] = 0.0f;
    }
    return w;
}

// Re-packs conv_qk_grouped.weight [H*D, D, 2] into [H, D, 2*D] for ExpertMatMul over [d_prev, d_cur]:
// columns [0, D) hold tap 0 (t - 1), columns [D, 2*D) hold tap 1 (t).
HostTensor pack_grouped_conv_weight(const WeightStore& weights, const std::string& name, int64_t heads, int64_t d) {
    const HostTensor raw = blocks::float_values(weights, name);
    const Dims expected{heads * d, d, 2};
    XS_CHECK(raw.shape() == expected, "zaya: ", name, " has shape ", dims_to_string(raw.shape()), ", expected ",
             dims_to_string(expected));
    const float* src = raw.data<float>();
    HostTensor packed(DType::F32, {heads, d, 2 * d});
    float* dst = packed.data<float>();
    for (int64_t h = 0; h < heads; ++h) {
        for (int64_t o = 0; o < d; ++o) {
            const float* s = src + ((h * d + o) * d) * 2;
            float* out = dst + (h * d + o) * (2 * d);
            for (int64_t i = 0; i < d; ++i) {
                out[i] = s[2 * i + 0];      // tap 0 (previous token)
                out[d + i] = s[2 * i + 1];  // tap 1 (current token)
            }
        }
    }
    return packed;
}

// Transposes diffusion_markov_head.w2 [rank, vocab] -> [vocab, rank] for Graph::matmul (x @ w^T).
// Keeps F32 when the source tensor is F32 (exact parity), and packs to F16 when BF16/F16 (saves 2x memory & BW).
HostTensor transpose_markov_w2(const WeightStore& weights, const std::string& name, int64_t rank, int64_t vocab) {
    const TensorView& tv = weights.get(name);
    XS_CHECK(tv.shape == (Dims{rank, vocab}), "zaya: ", name, " has shape ", dims_to_string(tv.shape), ", expected [",
             rank, ", ", vocab, "]");
    const HostTensor raw = blocks::float_values(weights, name);
    const float* src = raw.data<float>();
    if (tv.dtype == DType::F32) {
        HostTensor out(DType::F32, {vocab, rank});
        float* dst = out.data<float>();
        for (int64_t r = 0; r < rank; ++r) {
            for (int64_t v = 0; v < vocab; ++v) {
                dst[v * rank + r] = src[r * vocab + v];
            }
        }
        return out;
    }
    HostTensor out(DType::F16, {vocab, rank});
    uint16_t* dst = out.data<uint16_t>();
    std::vector<float> col(static_cast<size_t>(rank));
    for (int64_t v = 0; v < vocab; ++v) {
        for (int64_t r = 0; r < rank; ++r) col[static_cast<size_t>(r)] = src[r * vocab + v];
        convert_f32_to_f16(col.data(), dst + v * rank, static_cast<size_t>(rank));
    }
    return out;
}

HostTensor expert_index_table(int64_t num_experts) {
    HostTensor t(DType::I32, {num_experts + 1, 1});
    int32_t* p = t.data<int32_t>();
    for (int64_t e = 0; e < num_experts; ++e) p[e] = static_cast<int32_t>(e);
    p[num_experts] = 0;  // skip expert maps safely to index 0 (masked to weight 0)
    return t;
}

HostTensor expert_mask_table(int64_t num_experts) {
    HostTensor t(DType::F32, {num_experts + 1, 1});
    float* p = t.data<float>();
    for (int64_t e = 0; e < num_experts; ++e) p[e] = 1.0f;
    p[num_experts] = 0.0f;  // skip expert contributes 0
    return t;
}

HostTensor static_head_idx(int64_t rows, int64_t qk_heads) {
    HostTensor t(DType::I32, {rows, qk_heads});
    int32_t* p = t.data<int32_t>();
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t h = 0; h < qk_heads; ++h) p[r * qk_heads + h] = static_cast<int32_t>(h);
    }
    return t;
}

HostTensor mask_id_vector(int64_t rows, int32_t mask_id) {
    HostTensor t(DType::I32, {rows});
    int32_t* p = t.data<int32_t>();
    for (int64_t r = 0; r < rows; ++r) p[r] = mask_id;
    return t;
}

class ZayaModel final : public Model, public Speculation, public BlockDrafting {
public:
    ZayaModel(Config cfg, ModelInfo info, std::unique_ptr<WeightStore> weights, const LoadOptions& options)
        : cfg_(std::move(cfg)),
          info_(std::move(info)),
          weights_(std::move(weights)),
          candidates_(options.candidates) {
        build_ar(step_, /*all_rows=*/false);
        if (options.batch) build_ar(batch_, /*all_rows=*/true);
        batched_ = options.batch;

        if (options.speculation && cfg_.single_forward.has_value()) {
            const SingleForwardConfig& sf = *cfg_.single_forward;
            const bool has_heads = weights_->contains("diffusion_output_layer.weight") &&
                                   weights_->contains("diffusion_markov_head.w1") &&
                                   weights_->contains("diffusion_markov_head.w2");
            XS_CHECK(has_heads,
                     "zaya: single-forward diffusion requires diffusion_output_layer.weight, "
                     "diffusion_markov_head.w1, and diffusion_markov_head.w2 in the checkpoint");
            const int64_t max_drafts = (sf.block_size - 1) / 2;
            XS_CHECK(max_drafts >= 1, "zaya: single_forward block_size ", sf.block_size, " is too small");
            sf_drafts_ = options.drafts > 0 ? std::min(options.drafts, max_drafts) : max_drafts;
            build_sf_prefill(prefill_);
            build_sf_verify(verify_);
            build_draft();
            sf_enabled_ = true;
            log::debug("zaya: single-forward diffusion enabled (block_size=", sf.block_size, ", drafts=", sf_drafts_,
                       ", markov_rank=", sf.markov_rank, ")");
        }
    }

    const ModelInfo& info() const override { return info_; }
    const graph::Graph& graph() const override { return step_; }
    const WeightStore& weights() const override { return *weights_; }
    const graph::Graph* batch_graph() const override { return batched_ ? &batch_ : nullptr; }
    const Speculation* speculation() const override { return sf_enabled_ ? this : nullptr; }

    // Speculation interface
    const graph::Graph& prefill_graph() const override { return prefill_; }
    const graph::Graph& verify_graph() const override { return verify_; }
    const graph::Graph& draft_graph() const override { return draft_; }
    const BlockDrafting* block() const override { return sf_enabled_ ? this : nullptr; }
    std::string_view drafter_name() const override { return "single_forward"; }

    // BlockDrafting interface (single-forward diffusion)
    int64_t block_drafts() const override { return sf_drafts_; }
    bool single_forward() const override { return true; }
    std::span<const std::string> target_rows() const override { return target_rows_; }

    void prepare_target(int64_t start, int64_t n, bool prefill, TensorMap& inputs) const override {
        const int64_t B = cfg_.single_forward->block_size;
        const int64_t anchor_pos = prefill ? (start + n - 1) : start;
        HostTensor cpos(DType::I32, {B});
        int32_t* p = cpos.data<int32_t>();
        for (int64_t c = 0; c < B; ++c) p[c] = static_cast<int32_t>(anchor_pos + 1 + c);
        inputs["canvas_pos"] = std::move(cpos);
    }

    void prepare_block(int32_t token, int64_t /*position*/, TensorMap& inputs) const override {
        HostTensor prev(DType::I32, {1});
        prev.data<int32_t>()[0] = token;
        inputs["prev_token"] = std::move(prev);
    }

    void prepare_inputs(std::span<const int32_t> tokens, int64_t start_pos, std::span<const float* const> embeddings,
                        TensorMap& inputs) const override {
        XS_CHECK(embeddings.empty(), "zaya: multimodal embeddings are not supported");
        const auto n = static_cast<int64_t>(tokens.size());
        XS_CHECK(n > 0, "zaya: a step needs at least one token");
        const int64_t qk_heads = cfg_.num_heads + cfg_.num_kv_heads;
        HostTensor ids(DType::I32, {n});
        HostTensor pos(DType::I32, {n});
        HostTensor head_idx(DType::I32, {n, qk_heads});
        int32_t* idp = ids.data<int32_t>();
        int32_t* posp = pos.data<int32_t>();
        int32_t* hidx = head_idx.data<int32_t>();
        for (int64_t i = 0; i < n; ++i) {
            const int32_t t = tokens[static_cast<size_t>(i)];
            if (t < 0 || t >= cfg_.vocab_size) {
                fail("zaya: token id ", t, " outside vocabulary (", cfg_.vocab_size, ")");
            }
            idp[i] = t;
            posp[i] = static_cast<int32_t>(start_pos + i);
            for (int64_t h = 0; h < qk_heads; ++h) hidx[i * qk_heads + h] = static_cast<int32_t>(h);
        }
        inputs["token_ids"] = std::move(ids);
        inputs["positions"] = std::move(pos);
        inputs["head_idx"] = std::move(head_idx);
    }

private:
    Value weight(Graph& g, const std::string& name) const { return g.weight(*weights_, name); }

    Value residual_scale(Graph& g, Value sublayer, Value residual, const std::string& prefix) const {
        const Value h_bias = weight(g, prefix + "hidden_states_bias");
        const Value h_scale = weight(g, prefix + "hidden_states_scale");
        const Value r_bias = weight(g, prefix + "residual_bias");
        const Value r_scale = weight(g, prefix + "residual_scale");
        const Value a = g.mul(g.add(sublayer, h_bias), h_scale);
        const Value b = g.mul(g.add(residual, r_bias), r_scale);
        return g.add(a, b);
    }

    Value build_moe(Graph& g, int64_t layer_idx, int64_t rows_dim, Value mlp_in, Value& prev_router_states,
                    Value exp_idx_tbl, Value exp_mask_tbl) const {
        const std::string L = "model.layers." + std::to_string(layer_idx) + ".";
        const std::string G_pref = L + "mlp.gate.";
        const std::string R_pref = G_pref + "router_mlp.";
        const std::string E_pref = L + "mlp.experts.";
        const int64_t E = cfg_.num_experts;
        const int64_t K = cfg_.num_experts_per_tok;
        const int64_t I = cfg_.moe_intermediate_size;
        const float eps = static_cast<float>(cfg_.rms_norm_eps);

        Value r_h = g.add(g.matmul(mlp_in, weight(g, G_pref + "down_proj.weight")),
                          weight(g, G_pref + "down_proj.bias"));
        if (layer_idx > 0 && prev_router_states.valid()) {
            r_h = g.add(r_h, g.mul(prev_router_states, weight(g, G_pref + "router_states_scale")));
        }
        prev_router_states = r_h;

        const Value r_norm = g.rms_norm(r_h, weight(g, R_pref + "norm.weight"), eps);
        const Value r1 = g.gelu(g.add(g.matmul(r_norm, weight(g, R_pref + "fc1.weight")),
                                      weight(g, R_pref + "fc1.bias")));
        const Value r2 = g.gelu(g.add(g.matmul(r1, weight(g, R_pref + "fc2.weight")),
                                      weight(g, R_pref + "fc2.bias")));
        const Value r_logits = g.matmul(r2, weight(g, R_pref + "out_proj.weight"));
        const Value probs = g.softmax(r_logits);

        const Value bias = weight(g, G_pref + "balancing_biases");
        const auto [top_biased, raw_idx] = g.topk(g.add(probs, bias), K);
        const Value chosen_bias = g.reshape(g.gather(g.reshape(bias, {E + 1, 1}), raw_idx), {rows_dim, K});
        Value weights = g.add(top_biased, g.scale(chosen_bias, -1.0f));  // probs[raw_idx]

        // Skip expert (class E): map index safely to 0 and zero its weight.
        const Value safe_idx = g.reshape(g.gather(exp_idx_tbl, raw_idx), {rows_dim, K});
        const Value active = g.reshape(g.gather(exp_mask_tbl, raw_idx), {rows_dim, K});
        weights = g.mul(weights, active);

        const Value both = g.expert_matmul(mlp_in, weight(g, E_pref + "gate_up_proj"), safe_idx);
        const Value gate = g.slice(both, 2, 0, I);
        const Value up = g.slice(both, 2, I, 2 * I);
        const Value expert_h = g.mul(g.silu(gate), up);
        const Value expert_y = g.expert_matmul(expert_h, weight(g, E_pref + "down_proj"), safe_idx);
        return g.reduce_sum(g.mul(expert_y, g.reshape(weights, {rows_dim, K, 1})), 1);
    }

    // Builds one decoder layer. When `h_canv` is valid, also advances the static B-row single-forward mask canvas
    // anchored at verify row 0 (`is_verify=true`) or prefill last row (`is_verify=false`) without mutating slots.
    void build_layer(Graph& g, int64_t layer_idx, Value& h, Value& prev_router_states, Value pos, Value head_idx,
                     Value inv_freq, int64_t rotary_dim, Value delay_qk, Value delay_v, Value exp_idx_tbl,
                     Value exp_mask_tbl, Value* h_canv, Value* prev_router_canv, Value canvas_pos,
                     Value canv_head_idx, int64_t block_size, bool is_verify) const {
        const std::string label = "layers." + std::to_string(layer_idx);
        const std::string L = "model." + label + ".";
        Graph::Scope scope(g, label);

        const int64_t Hq = cfg_.num_heads;
        const int64_t Hkv = cfg_.num_kv_heads;
        const int64_t D = cfg_.head_dim;
        const int64_t G = Hq / Hkv;
        const int64_t q_dim = Hq * D;
        const int64_t kv_dim = Hkv * D;
        const int64_t qk_dim = q_dim + kv_dim;
        const int64_t qk_heads = Hq + Hkv;
        const int64_t half_v_dim = kv_dim / 2;
        const float eps = static_cast<float>(cfg_.rms_norm_eps);

        const Value in_ln_w = weight(g, L + "input_layernorm.weight");
        const Value attn_in = g.rms_norm(h, in_ln_w, eps);

        Value attn_out, attn_out_c;
        {
            Graph::Scope as(g, "self_attn");
            const std::string A = L + "self_attn.";
            const std::string P = A + "qkv_proj.";

            const Value q_w = weight(g, P + "q_proj.weight");
            const Value k_w = weight(g, P + "k_proj.weight");
            const Value vc_w = weight(g, P + "v_proj_current.weight");
            const Value vd_w = weight(g, P + "v_proj_delayed.weight");
            const Value o_w = weight(g, A + "o_proj.weight");
            const Value w_dw = g.reshape(weight(g, P + "conv_qk_depthwise.weight"), {qk_dim, 2});
            const Value b_dw = weight(g, P + "conv_qk_depthwise.bias");
            const Value w_grp =
                g.constant(pack_grouped_conv_weight(*weights_, P + "conv_qk_grouped.weight", qk_heads, D));
            const Value b_grp = weight(g, P + "conv_qk_grouped.bias");
            const Value k_temp = g.reshape(weight(g, A + "qk_norm.temp"), {1, Hkv, 1});

            // ---- Main causal stream [kT, ...]
            const Value q_raw = g.matmul(attn_in, q_w);
            const Value k_raw = g.matmul(attn_in, k_w);
            const Value qk_raw = g.concat({q_raw, k_raw}, 1);

            const Value q_res_grp = g.scale(g.add(g.reshape(q_raw, {kT, Hkv, G, D}), g.reshape(k_raw, {kT, Hkv, 1, D})), 0.5f);
            const Value q_res = g.reshape(q_res_grp, {kT, Hq, D});
            const Value k_res = g.scale(g.reduce_sum(q_res_grp, 2), 1.0f / static_cast<float>(G));

            const int dw_slot = g.add_conv_slot(qk_dim, 2, label + ".cca_dw");
            const int prev_slot = g.add_conv_slot(qk_dim, 2, label + ".cca_prev");
            const Value d_cur_nb = g.causal_conv(dw_slot, qk_raw, w_dw);
            const Value d_prev_nb = g.causal_conv(prev_slot, d_cur_nb, delay_qk);
            const Value d_cur_flat = g.add(d_cur_nb, b_dw);
            const Value d_cur = g.reshape(d_cur_flat, {kT, qk_heads, D});
            const Value d_prev = g.reshape(g.add(d_prev_nb, b_dw), {kT, qk_heads, D});
            const Value d_both = g.concat({d_prev, d_cur}, 2);
            const Value conv_out = g.add(g.reshape(g.expert_matmul(d_both, w_grp, head_idx), {kT, qk_dim}), b_grp);

            Value q = g.add(g.reshape(g.slice(conv_out, 1, 0, q_dim), {kT, Hq, D}), q_res);
            Value k = g.add(g.reshape(g.slice(conv_out, 1, q_dim, qk_dim), {kT, Hkv, D}), k_res);

            const Value v_cur = g.matmul(attn_in, vc_w);
            const Value v_del_now = g.matmul(attn_in, vd_w);
            const int v_slot = g.add_conv_slot(half_v_dim, 2, label + ".cca_v");
            const Value v_del = g.causal_conv(v_slot, v_del_now, delay_v);
            const Value v = g.reshape(g.concat({v_cur, v_del}, 1), {kT, Hkv, D});

            q = g.rope(g.rms_norm(q, 1e-12f), pos, inv_freq, rotary_dim);
            k = g.rope(g.mul(g.rms_norm(k, 1e-12f), k_temp), pos, inv_freq, rotary_dim);

            const bool sliding = cfg_.layer_types[static_cast<size_t>(layer_idx)] == LayerType::HybridSliding;
            const int64_t window = sliding ? cfg_.sliding_window : 0;
            const int kv_slot = g.add_kv_slot(Hkv, D, window, label);
            const auto [k_all, v_all] = g.kv_cache(kv_slot, k, v);

            graph::AttentionAttrs attrs;
            attrs.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
            attrs.sliding_window = window;
            attrs.causal = true;
            const Value ctx = g.attention(q, k_all, v_all, attrs);
            attn_out = g.matmul(g.reshape(ctx, {kT, q_dim}), o_w);

            // ---- Optional single-forward bidirectional mask canvas [B, ...] (zero slot mutations)
            if (h_canv != nullptr) {
                Graph::Scope cs(g, "canvas");
                const int64_t B = block_size;
                const Value attn_in_c = g.rms_norm(*h_canv, in_ln_w, eps);
                const Value q_raw_c = g.matmul(attn_in_c, q_w);
                const Value k_raw_c = g.matmul(attn_in_c, k_w);
                const Value qk_raw_c = g.concat({q_raw_c, k_raw_c}, 1);

                const Value q_res_grp_c =
                    g.scale(g.add(g.reshape(q_raw_c, {B, Hkv, G, D}), g.reshape(k_raw_c, {B, Hkv, 1, D})), 0.5f);
                const Value q_res_c = g.reshape(q_res_grp_c, {B, Hq, D});
                const Value k_res_c = g.scale(g.reduce_sum(q_res_grp_c, 2), 1.0f / static_cast<float>(G));

                // Anchor CCA history from row 0 (verify) or last row (prefill) of the main stream.
                const auto anchor_row = [&](Value x) { return is_verify ? g.slice(x, 0, 0, 1) : g.slice(x, 0, -1); };
                const Value qk_anchor = anchor_row(qk_raw);
                const Value d_anchor = anchor_row(d_cur_flat);
                const Value v_del_anchor = anchor_row(v_del_now);

                const Value w_dw_0 = g.reshape(g.slice(w_dw, 1, 0, 1), {1, qk_dim});
                const Value w_dw_1 = g.reshape(g.slice(w_dw, 1, 1, 2), {1, qk_dim});
                const Value qk_prev_c = g.concat({qk_anchor, g.slice(qk_raw_c, 0, 0, B - 1)}, 0);
                const Value d_cur_c_flat =
                    g.add(g.add(g.mul(qk_prev_c, w_dw_0), g.mul(qk_raw_c, w_dw_1)), b_dw);
                const Value d_prev_c_flat = g.concat({d_anchor, g.slice(d_cur_c_flat, 0, 0, B - 1)}, 0);
                const Value d_both_c = g.concat(
                    {g.reshape(d_prev_c_flat, {B, qk_heads, D}), g.reshape(d_cur_c_flat, {B, qk_heads, D})}, 2);
                const Value conv_out_c =
                    g.add(g.reshape(g.expert_matmul(d_both_c, w_grp, canv_head_idx), {B, qk_dim}), b_grp);

                Value q_c = g.add(g.reshape(g.slice(conv_out_c, 1, 0, q_dim), {B, Hq, D}), q_res_c);
                Value k_c = g.add(g.reshape(g.slice(conv_out_c, 1, q_dim, qk_dim), {B, Hkv, D}), k_res_c);

                const Value v_cur_c = g.matmul(attn_in_c, vc_w);
                const Value v_del_now_c = g.matmul(attn_in_c, vd_w);
                const Value v_del_c = g.concat({v_del_anchor, g.slice(v_del_now_c, 0, 0, B - 1)}, 0);
                const Value v_c = g.reshape(g.concat({v_cur_c, v_del_c}, 1), {B, Hkv, D});

                q_c = g.rope(g.rms_norm(q_c, 1e-12f), canvas_pos, inv_freq, rotary_dim);
                k_c = g.rope(g.mul(g.rms_norm(k_c, 1e-12f), k_temp), canvas_pos, inv_freq, rotary_dim);

                graph::AttentionAttrs cattrs;
                cattrs.scale = attrs.scale;
                cattrs.causal = false;
                cattrs.after_cache = true;
                cattrs.anchor_only = is_verify;
                const Value ctx_c = g.attention_after_cache(q_c, k_all, v_all, k_c, v_c, {}, cattrs);
                attn_out_c = g.matmul(g.reshape(ctx_c, {B, q_dim}), o_w);
            }
        }

        h = residual_scale(g, attn_out, h, L + "post_attention_residual_scale.");
        const Value post_ln_w = weight(g, L + "post_attention_layernorm.weight");
        {
            Graph::Scope ms(g, "mlp");
            const Value mlp_in = g.rms_norm(h, post_ln_w, eps);
            const Value moe_out = build_moe(g, layer_idx, kT, mlp_in, prev_router_states, exp_idx_tbl, exp_mask_tbl);
            h = residual_scale(g, moe_out, h, L + "post_mlp_residual_scale.");
        }
        if (h_canv != nullptr) {
            Graph::Scope cs(g, "canvas_mlp");
            *h_canv = residual_scale(g, attn_out_c, *h_canv, L + "post_attention_residual_scale.");
            const Value mlp_in_c = g.rms_norm(*h_canv, post_ln_w, eps);
            const Value moe_out_c =
                build_moe(g, layer_idx, block_size, mlp_in_c, *prev_router_canv, exp_idx_tbl, exp_mask_tbl);
            *h_canv = residual_scale(g, moe_out_c, *h_canv, L + "post_mlp_residual_scale.");
        }
    }

    void build_ar(Graph& g, bool all_rows) const {
        if (all_rows) g.allow_segments();
        const int64_t qk_heads = cfg_.num_heads + cfg_.num_kv_heads;
        const int64_t qk_dim = qk_heads * cfg_.head_dim;
        const int64_t half_v_dim = (cfg_.num_kv_heads * cfg_.head_dim) / 2;

        const Value ids = g.input("token_ids", DType::I32, {kT});
        const Value pos = g.input("positions", DType::I32, {kT});
        const Value head_idx = g.input("head_idx", DType::I32, {kT, qk_heads});

        const Value embed = weight(g, "model.embed_tokens.weight");
        Value h = g.mul(g.add(g.gather(embed, ids), weight(g, "model.input_hidden_states_bias")),
                        weight(g, "model.input_hidden_states_scale"));

        const int64_t hybrid_rdim =
            static_cast<int64_t>(std::floor(static_cast<double>(cfg_.head_dim) * cfg_.hybrid_rope.partial_rotary_factor));
        const int64_t sliding_rdim =
            static_cast<int64_t>(std::floor(static_cast<double>(cfg_.head_dim) * cfg_.sliding_rope.partial_rotary_factor));
        const bool any_hybrid = std::any_of(cfg_.layer_types.begin(), cfg_.layer_types.end(),
                                            [](LayerType t) { return t == LayerType::Hybrid; });
        const bool any_sliding = std::any_of(cfg_.layer_types.begin(), cfg_.layer_types.end(),
                                             [](LayerType t) { return t == LayerType::HybridSliding; });
        const Value hybrid_freq =
            any_hybrid ? g.constant(blocks::rope_inv_freq(cfg_.hybrid_rope.theta, hybrid_rdim, hybrid_rdim / 2, hybrid_rdim / 2))
                       : Value{};
        const Value sliding_freq =
            any_sliding
                ? g.constant(blocks::rope_inv_freq(cfg_.sliding_rope.theta, sliding_rdim, sliding_rdim / 2, sliding_rdim / 2))
                : Value{};

        const Value delay_qk = g.constant(delay1_weight(qk_dim));
        const Value delay_v = g.constant(delay1_weight(half_v_dim));
        const Value exp_idx_tbl = g.constant(expert_index_table(cfg_.num_experts));
        const Value exp_mask_tbl = g.constant(expert_mask_table(cfg_.num_experts));

        Value prev_router_states;
        for (int64_t l = 0; l < cfg_.num_layers; ++l) {
            const bool sliding = cfg_.layer_types[static_cast<size_t>(l)] == LayerType::HybridSliding;
            build_layer(g, l, h, prev_router_states, pos, head_idx, sliding ? sliding_freq : hybrid_freq,
                        sliding ? sliding_rdim : hybrid_rdim, delay_qk, delay_v, exp_idx_tbl, exp_mask_tbl, nullptr,
                        nullptr, {}, {}, 0, false);
        }

        Graph::Scope scope(g, "head");
        const Value rows = g.rms_norm(all_rows ? h : g.slice(h, 0, -1), weight(g, "model.norm.weight"),
                                      static_cast<float>(cfg_.rms_norm_eps));
        const Value head_w = cfg_.tie_word_embeddings ? embed : weight(g, "lm_head.weight");
        blocks::head_outputs(g, g.matmul(rows, head_w), candidates_);
        g.validate();
        log::debug("zaya: graph has ", g.nodes().size(), " nodes, ", g.kv_slots().size(), " kv and ",
                   g.conv_slots().size(), " conv slots");
    }

    void build_sf_prefill(Graph& g) const {
        const SingleForwardConfig& sf = *cfg_.single_forward;
        const int64_t B = sf.block_size;
        const int64_t qk_heads = cfg_.num_heads + cfg_.num_kv_heads;
        const int64_t qk_dim = qk_heads * cfg_.head_dim;
        const int64_t half_v_dim = (cfg_.num_kv_heads * cfg_.head_dim) / 2;

        const Value ids = g.input("token_ids", DType::I32, {kT});
        const Value pos = g.input("positions", DType::I32, {kT});
        const Value head_idx = g.input("head_idx", DType::I32, {kT, qk_heads});
        const Value canvas_pos = g.input("canvas_pos", DType::I32, {B});

        const Value embed = weight(g, "model.embed_tokens.weight");
        const Value in_bias = weight(g, "model.input_hidden_states_bias");
        const Value in_scale = weight(g, "model.input_hidden_states_scale");
        Value h = g.mul(g.add(g.gather(embed, ids), in_bias), in_scale);
        const Value mask_ids = g.constant(mask_id_vector(B, sf.mask_token_id));
        Value h_canv = g.mul(g.add(g.gather(embed, mask_ids), in_bias), in_scale);

        const int64_t hybrid_rdim =
            static_cast<int64_t>(std::floor(static_cast<double>(cfg_.head_dim) * cfg_.hybrid_rope.partial_rotary_factor));
        const int64_t sliding_rdim =
            static_cast<int64_t>(std::floor(static_cast<double>(cfg_.head_dim) * cfg_.sliding_rope.partial_rotary_factor));
        const bool any_hybrid = std::any_of(cfg_.layer_types.begin(), cfg_.layer_types.end(),
                                            [](LayerType t) { return t == LayerType::Hybrid; });
        const bool any_sliding = std::any_of(cfg_.layer_types.begin(), cfg_.layer_types.end(),
                                             [](LayerType t) { return t == LayerType::HybridSliding; });
        const Value hybrid_freq =
            any_hybrid ? g.constant(blocks::rope_inv_freq(cfg_.hybrid_rope.theta, hybrid_rdim, hybrid_rdim / 2, hybrid_rdim / 2))
                       : Value{};
        const Value sliding_freq =
            any_sliding
                ? g.constant(blocks::rope_inv_freq(cfg_.sliding_rope.theta, sliding_rdim, sliding_rdim / 2, sliding_rdim / 2))
                : Value{};

        const Value delay_qk = g.constant(delay1_weight(qk_dim));
        const Value delay_v = g.constant(delay1_weight(half_v_dim));
        const Value exp_idx_tbl = g.constant(expert_index_table(cfg_.num_experts));
        const Value exp_mask_tbl = g.constant(expert_mask_table(cfg_.num_experts));
        const Value canv_head_idx = g.constant(static_head_idx(B, qk_heads));

        Value prev_router_states, prev_router_canv;
        for (int64_t l = 0; l < cfg_.num_layers; ++l) {
            const bool sliding = cfg_.layer_types[static_cast<size_t>(l)] == LayerType::HybridSliding;
            build_layer(g, l, h, prev_router_states, pos, head_idx, sliding ? sliding_freq : hybrid_freq,
                        sliding ? sliding_rdim : hybrid_rdim, delay_qk, delay_v, exp_idx_tbl, exp_mask_tbl, &h_canv,
                        &prev_router_canv, canvas_pos, canv_head_idx, B, /*is_verify=*/false);
        }

        Graph::Scope scope(g, "head");
        const Value norm_w = weight(g, "model.norm.weight");
        const float eps = static_cast<float>(cfg_.rms_norm_eps);
        const Value rows = g.rms_norm(g.slice(h, 0, -1), norm_w, eps);
        const Value head_w = cfg_.tie_word_embeddings ? embed : weight(g, "lm_head.weight");
        blocks::head_outputs(g, g.matmul(rows, head_w), candidates_);
        g.output(kCanvasHidden, g.rms_norm(h_canv, norm_w, eps));
        g.validate();
    }

    // Joint single-forward verify graph: packs the V = sf_drafts_ + 1 verify tokens and B = block_size mask canvas
    // tokens into one static [V + B, H] stream so all 40 layers' projections, norms, router, grouped CCA conv, and
    // MoE experts run ONCE per layer instead of twice.
    void build_sf_verify(Graph& g) const {
        const SingleForwardConfig& sf = *cfg_.single_forward;
        const int64_t V = sf_drafts_ + 1;
        const int64_t B = sf.block_size;
        const int64_t N = V + B;
        const int64_t Hq = cfg_.num_heads;
        const int64_t Hkv = cfg_.num_kv_heads;
        const int64_t D = cfg_.head_dim;
        const int64_t G = Hq / Hkv;
        const int64_t q_dim = Hq * D;
        const int64_t kv_dim = Hkv * D;
        const int64_t qk_dim = q_dim + kv_dim;
        const int64_t qk_heads = Hq + Hkv;
        const int64_t half_v_dim = kv_dim / 2;
        const float eps = static_cast<float>(cfg_.rms_norm_eps);

        const Value ids = g.input("token_ids", DType::I32, {kT});
        const Value pos = g.input("positions", DType::I32, {kT});
        // head_idx is still passed by prepare_inputs; keep it as a graph input even though static_head_idx is used.
        (void)g.input("head_idx", DType::I32, {kT, qk_heads});
        const Value canvas_pos = g.input("canvas_pos", DType::I32, {B});

        const Value mask_ids = g.constant(mask_id_vector(B, sf.mask_token_id));
        const Value ids_joint = g.concat({g.slice(ids, 0, 0, V), mask_ids}, 0);      // [N]
        const Value pos_joint = g.concat({g.slice(pos, 0, 0, V), canvas_pos}, 0);    // [N]
        const Value head_idx_joint = g.constant(static_head_idx(N, qk_heads));       // [N, qk_heads]

        const Value embed = weight(g, "model.embed_tokens.weight");
        Value h = g.mul(g.add(g.gather(embed, ids_joint), weight(g, "model.input_hidden_states_bias")),
                        weight(g, "model.input_hidden_states_scale"));  // [N, H]

        const int64_t hybrid_rdim =
            static_cast<int64_t>(std::floor(static_cast<double>(D) * cfg_.hybrid_rope.partial_rotary_factor));
        const int64_t sliding_rdim =
            static_cast<int64_t>(std::floor(static_cast<double>(D) * cfg_.sliding_rope.partial_rotary_factor));
        const bool any_hybrid = std::any_of(cfg_.layer_types.begin(), cfg_.layer_types.end(),
                                            [](LayerType t) { return t == LayerType::Hybrid; });
        const bool any_sliding = std::any_of(cfg_.layer_types.begin(), cfg_.layer_types.end(),
                                             [](LayerType t) { return t == LayerType::HybridSliding; });
        const Value hybrid_freq =
            any_hybrid ? g.constant(blocks::rope_inv_freq(cfg_.hybrid_rope.theta, hybrid_rdim, hybrid_rdim / 2, hybrid_rdim / 2))
                       : Value{};
        const Value sliding_freq =
            any_sliding
                ? g.constant(blocks::rope_inv_freq(cfg_.sliding_rope.theta, sliding_rdim, sliding_rdim / 2, sliding_rdim / 2))
                : Value{};

        const Value delay_qk = g.constant(delay1_weight(qk_dim));
        const Value delay_v = g.constant(delay1_weight(half_v_dim));
        const Value exp_idx_tbl = g.constant(expert_index_table(cfg_.num_experts));
        const Value exp_mask_tbl = g.constant(expert_mask_table(cfg_.num_experts));

        Value prev_router;
        for (int64_t l = 0; l < cfg_.num_layers; ++l) {
            const std::string label = "layers." + std::to_string(l);
            const std::string L = "model." + label + ".";
            Graph::Scope scope(g, label);
            const bool sliding = cfg_.layer_types[static_cast<size_t>(l)] == LayerType::HybridSliding;
            const Value inv_freq = sliding ? sliding_freq : hybrid_freq;
            const int64_t rotary_dim = sliding ? sliding_rdim : hybrid_rdim;

            const Value attn_in = g.rms_norm(h, weight(g, L + "input_layernorm.weight"), eps);
            Value attn_out;
            {
                Graph::Scope as(g, "self_attn");
                const std::string A = L + "self_attn.";
                const std::string P = A + "qkv_proj.";

                const Value q_raw = g.matmul(attn_in, weight(g, P + "q_proj.weight"));
                const Value k_raw = g.matmul(attn_in, weight(g, P + "k_proj.weight"));
                const Value qk_raw = g.concat({q_raw, k_raw}, 1);  // [N, qk_dim]

                const Value q_res_grp =
                    g.scale(g.add(g.reshape(q_raw, {N, Hkv, G, D}), g.reshape(k_raw, {N, Hkv, 1, D})), 0.5f);
                const Value q_res = g.reshape(q_res_grp, {N, Hq, D});
                const Value k_res = g.scale(g.reduce_sum(q_res_grp, 2), 1.0f / static_cast<float>(G));

                const Value w_dw = g.reshape(weight(g, P + "conv_qk_depthwise.weight"), {qk_dim, 2});
                const Value b_dw = weight(g, P + "conv_qk_depthwise.bias");

                // Main verify rows [0..V-1] advance the CCA conv slots; canvas rows [V..N-1] continue from row 0.
                const Value qk_m = g.slice(qk_raw, 0, 0, V);
                const int dw_slot = g.add_conv_slot(qk_dim, 2, label + ".cca_dw");
                const int prev_slot = g.add_conv_slot(qk_dim, 2, label + ".cca_prev");
                const Value d_cur_m_nb = g.causal_conv(dw_slot, qk_m, w_dw);
                const Value d_prev_m_nb = g.causal_conv(prev_slot, d_cur_m_nb, delay_qk);
                const Value d_cur_m = g.add(d_cur_m_nb, b_dw);
                const Value d_prev_m = g.add(d_prev_m_nb, b_dw);

                const Value qk_c = g.slice(qk_raw, 0, V, N);
                const Value qk_anchor = g.slice(qk_raw, 0, 0, 1);
                const Value d_anchor = g.slice(d_cur_m, 0, 0, 1);
                const Value w_dw_0 = g.reshape(g.slice(w_dw, 1, 0, 1), {1, qk_dim});
                const Value w_dw_1 = g.reshape(g.slice(w_dw, 1, 1, 2), {1, qk_dim});
                const Value qk_prev_c = g.concat({qk_anchor, g.slice(qk_c, 0, 0, B - 1)}, 0);
                const Value d_cur_c = g.add(g.add(g.mul(qk_prev_c, w_dw_0), g.mul(qk_c, w_dw_1)), b_dw);
                const Value d_prev_c = g.concat({d_anchor, g.slice(d_cur_c, 0, 0, B - 1)}, 0);

                // Rejoin for one grouped CCA ExpertMatMul, QK-norm, and RoPE across all N rows!
                const Value d_cur_all = g.reshape(g.concat({d_cur_m, d_cur_c}, 0), {N, qk_heads, D});
                const Value d_prev_all = g.reshape(g.concat({d_prev_m, d_prev_c}, 0), {N, qk_heads, D});
                const Value d_both = g.concat({d_prev_all, d_cur_all}, 2);
                const Value w_grp =
                    g.constant(pack_grouped_conv_weight(*weights_, P + "conv_qk_grouped.weight", qk_heads, D));
                const Value b_grp = weight(g, P + "conv_qk_grouped.bias");
                const Value conv_out =
                    g.add(g.reshape(g.expert_matmul(d_both, w_grp, head_idx_joint), {N, qk_dim}), b_grp);

                Value q = g.add(g.reshape(g.slice(conv_out, 1, 0, q_dim), {N, Hq, D}), q_res);
                Value k = g.add(g.reshape(g.slice(conv_out, 1, q_dim, qk_dim), {N, Hkv, D}), k_res);

                const Value v_cur = g.matmul(attn_in, weight(g, P + "v_proj_current.weight"));
                const Value v_del_now = g.matmul(attn_in, weight(g, P + "v_proj_delayed.weight"));
                const int v_slot = g.add_conv_slot(half_v_dim, 2, label + ".cca_v");
                const Value v_del_m = g.causal_conv(v_slot, g.slice(v_del_now, 0, 0, V), delay_v);
                const Value v_del_c = g.concat({g.slice(v_del_now, 0, 0, 1), g.slice(v_del_now, 0, V, N - 1)}, 0);
                const Value v = g.reshape(g.concat({v_cur, g.concat({v_del_m, v_del_c}, 0)}, 1), {N, Hkv, D});

                const Value k_temp = g.reshape(weight(g, A + "qk_norm.temp"), {1, Hkv, 1});
                q = g.rope(g.rms_norm(q, 1e-12f), pos_joint, inv_freq, rotary_dim);
                k = g.rope(g.mul(g.rms_norm(k, 1e-12f), k_temp), pos_joint, inv_freq, rotary_dim);

                // Split only for KV append + causal verify attention vs anchor-only bidirectional canvas attention.
                const int64_t window = sliding ? cfg_.sliding_window : 0;
                const int kv_slot = g.add_kv_slot(Hkv, D, window, label);
                const auto [k_all, v_all] = g.kv_cache(kv_slot, g.slice(k, 0, 0, V), g.slice(v, 0, 0, V));

                graph::AttentionAttrs mattrs;
                mattrs.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
                mattrs.sliding_window = window;
                mattrs.causal = true;
                const Value ctx_m = g.attention(g.slice(q, 0, 0, V), k_all, v_all, mattrs);

                graph::AttentionAttrs cattrs;
                cattrs.scale = mattrs.scale;
                cattrs.causal = false;
                cattrs.after_cache = true;
                cattrs.anchor_only = true;
                const Value ctx_c = g.attention_after_cache(g.slice(q, 0, V, N), k_all, v_all, g.slice(k, 0, V, N),
                                                            g.slice(v, 0, V, N), {}, cattrs);

                const Value ctx = g.concat({ctx_m, ctx_c}, 0);
                attn_out = g.matmul(g.reshape(ctx, {N, q_dim}), weight(g, A + "o_proj.weight"));
            }

            h = residual_scale(g, attn_out, h, L + "post_attention_residual_scale.");
            {
                Graph::Scope ms(g, "mlp");
                const Value mlp_in = g.rms_norm(h, weight(g, L + "post_attention_layernorm.weight"), eps);
                const Value moe_out = build_moe(g, l, N, mlp_in, prev_router, exp_idx_tbl, exp_mask_tbl);
                h = residual_scale(g, moe_out, h, L + "post_mlp_residual_scale.");
            }
        }

        Graph::Scope scope(g, "head");
        const Value h_norm = g.rms_norm(h, weight(g, "model.norm.weight"), eps);
        const Value head_w = cfg_.tie_word_embeddings ? embed : weight(g, "lm_head.weight");
        blocks::head_outputs(g, g.matmul(g.slice(h_norm, 0, 0, V), head_w), candidates_);
        g.output(kCanvasHidden, g.slice(h_norm, 0, V, N));
        g.validate();
    }

    void build_draft() {
        Graph& g = draft_;
        Graph::Scope scope(g, "draft_head");
        const SingleForwardConfig& sf = *cfg_.single_forward;
        const int64_t K = sf_drafts_;
        const int64_t H = cfg_.hidden_size;
        const int64_t V = cfg_.vocab_size;
        const int64_t R = sf.markov_rank;

        const Value canvas_rows = g.input(kCanvasHidden, DType::F32, {K, H});
        Value prev = g.input("prev_token", DType::I32, {1});

        const Value out_w = weight(g, "diffusion_output_layer.weight");
        const Value w1 = weight(g, "diffusion_markov_head.w1");
        const Value w2_t = g.constant(transpose_markov_w2(*weights_, "diffusion_markov_head.w2", R, V));

        const Value base_logits = g.matmul(canvas_rows, out_w);  // [K, V]
        std::vector<Value> drafts;
        drafts.reserve(static_cast<size_t>(K));
        for (int64_t i = 0; i < K; ++i) {
            const Value prev_emb = g.gather(w1, prev);  // [1, R]
            const Value bias = g.matmul(prev_emb, w2_t);  // [1, V]
            const Value logits = g.add(g.slice(base_logits, 0, i, i + 1), bias);  // [1, V]
            prev = blocks::argmax_rows(g, logits);  // [1] i32
            drafts.push_back(prev);
        }
        g.output("drafts", drafts.size() == 1 ? drafts[0] : g.concat(drafts, 0));
        g.validate();
    }

    Config cfg_;
    ModelInfo info_;
    std::unique_ptr<WeightStore> weights_;
    int64_t candidates_ = 0;
    graph::Graph step_, batch_;
    graph::Graph prefill_, verify_, draft_;
    bool batched_ = false;
    bool sf_enabled_ = false;
    int64_t sf_drafts_ = 0;
    std::vector<std::string> target_rows_{kCanvasHidden};
};

}  // namespace

std::unique_ptr<Model> load(const std::filesystem::path& dir, const nlohmann::json& config_json,
                            const LoadOptions& options) {
    Config cfg = parse_config(config_json);

    ModelInfo info;
    info.arch = "zaya";
    info.id = cfg::model_id(dir);
    info.vocab_size = cfg.vocab_size;
    info.hidden_size = cfg.hidden_size;
    info.max_position = cfg.max_position;
    info.dialect = "zaya";

    std::vector<int32_t> stops;
    info.default_sampling = cfg::read_generation_defaults(dir, &stops);
    const auto config_eos = cfg::get_int_list(config_json, "eos_token_id", "config.json");
    stops.insert(stops.end(), config_eos.begin(), config_eos.end());
    if (const auto eos = cfg::tokenizer_eos_id(dir)) stops.push_back(*eos);
    std::sort(stops.begin(), stops.end());
    stops.erase(std::unique(stops.begin(), stops.end()), stops.end());
    XS_CHECK(!stops.empty(), "zaya: no end-of-sequence token in config.json or generation_config.json");
    info.stop_token_ids = std::move(stops);

    return std::make_unique<ZayaModel>(std::move(cfg), std::move(info), SafetensorsWeights::open_dir(dir), options);
}

}  // namespace xs::zaya
