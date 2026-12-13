// Ideogram 4.6 dev denoiser (Ideogram46Transformer2DModel): single-stream bidirectional DiT over 4 programs sharing
// one session (no KV cache):
//   0 (kPrefixProgram):    text [kT, 53248] -> llm_cond_proj(rms_norm(text)) + indicators -> cond [kT, 4608]
//   1 (kStepProgram):      hidden [kT, 4608], positions [kT, 3], t_emb [1, 4608] -> 34 layers + final -> velocity [kT, 128]
//   2 (kRefPrefixProgram): ref_latents [kT, 512] -> ref_latent_proj(ref) + indicators -> cond [kT, 4608]
//   3 (kImgProjProgram):   latents [kT, 128] -> input_proj(latents) + indicators -> hidden [kT, 4608]

#include <cmath>
#include <vector>

#include "models/common/blocks.h"
#include "models/ideogram4_6/ideogram4_6.h"
#include "util/error.h"

namespace xs::ideogram4_6 {
namespace {

using graph::AttentionAttrs;
using graph::Graph;
using graph::kT;
using graph::Value;

class Builder {
public:
    Builder(Graph& g, const DitConfig& c, const WeightStore& w) : g_(g), c_(c), w_(w) {}

    Value weight(const std::string& name) const { return g_.weight(w_, name); }
    Value linear(Value x, const std::string& name) const { return g_.matmul(x, weight(name)); }
    Value linear_bias(Value x, const std::string& prefix) const {
        return g_.add(g_.matmul(x, weight(prefix + ".weight")), weight(prefix + ".bias"));
    }

    Value indicator(const std::string& name, int32_t idx) const {
        const Value id = g_.constant(HostTensor::from_vector(DType::I32, {1}, std::vector<int32_t>{idx}));
        return g_.gather(weight(name), id);  // [1, emb_dim] f32
    }

    void rope_tables() {
        const int64_t pairs = c_.head_dim / 2;
        std::vector<float> freq(static_cast<size_t>(pairs));
        for (int64_t j = 0; j < pairs; ++j) {
            const double e = static_cast<double>(2 * j) / static_cast<double>(c_.head_dim);
            freq[static_cast<size_t>(j)] = static_cast<float>(1.0 / std::pow(c_.rope_theta, e));
        }
        inv_freq_ = g_.constant(HostTensor::from_vector(DType::F32, {pairs}, std::move(freq)));
        pair_axes_ = g_.constant(HostTensor::from_vector(DType::I32, {pairs}, mrope_pair_axes(c_)));
    }

    Value adaln_from_time(Value t_emb) const {
        Graph::Scope s(g_, "time_embed");
        const Value h = g_.silu(linear_bias(t_emb, "t_embedding.mlp_in"));
        const Value t_cond = linear_bias(h, "t_embedding.mlp_out");
        return g_.silu(linear_bias(t_cond, "adaln_proj"));  // [1, adaln_dim]
    }

    Value block(int64_t layer, Value x, Value positions, Value adaln_input, Value one) const {
        Graph::Scope s(g_, "layers." + std::to_string(layer));
        const std::string L = "layers." + std::to_string(layer) + ".";
        const int64_t d = c_.emb_dim;
        const float eps = static_cast<float>(c_.norm_eps);

        const Value mod = g_.reshape(linear_bias(adaln_input, L + "adaln_modulation"), {4 * d});
        const Value scale_msa = g_.add(g_.slice(mod, 0, 0, d), one);
        const Value gate_msa = g_.tanh(g_.slice(mod, 0, d, 2 * d));
        const Value scale_mlp = g_.add(g_.slice(mod, 0, 2 * d, 3 * d), one);
        const Value gate_mlp = g_.tanh(g_.slice(mod, 0, 3 * d, 4 * d));

        // Bidirectional self-attention with fused qkv, per-head QK RMSNorm, and interleaved 3-axis MRoPE.
        const Value attn_in = g_.mul(g_.rms_norm(x, weight(L + "attention_norm1.weight"), eps), scale_msa);
        const Value qkv = linear(attn_in, L + "attention.qkv.weight");
        Value q = g_.reshape(g_.slice(qkv, 1, 0, d), {kT, c_.num_heads, c_.head_dim});
        Value k = g_.reshape(g_.slice(qkv, 1, d, 2 * d), {kT, c_.num_heads, c_.head_dim});
        const Value v = g_.reshape(g_.slice(qkv, 1, 2 * d, 3 * d), {kT, c_.num_heads, c_.head_dim});

        q = g_.rms_norm(q, weight(L + "attention.norm_q.weight"), 1e-5f);
        k = g_.rms_norm(k, weight(L + "attention.norm_k.weight"), 1e-5f);
        q = g_.rope(q, positions, inv_freq_, 0, pair_axes_, false);
        k = g_.rope(k, positions, inv_freq_, 0, pair_axes_, false);

        AttentionAttrs a;
        a.causal = false;
        a.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(c_.head_dim)));
        const Value attn = g_.reshape(g_.attention(q, k, v, a), {kT, d});
        const Value o = linear(attn, L + "attention.o.weight");
        x = g_.add(x, g_.mul(g_.rms_norm(o, weight(L + "attention_norm2.weight"), eps), gate_msa));

        // SwiGLU feed-forward network.
        const Value mlp_in = g_.mul(g_.rms_norm(x, weight(L + "ffn_norm1.weight"), eps), scale_mlp);
        const Value mlp = blocks::gated_mlp(g_, mlp_in, blocks::matmul_by(g_, weight(L + "feed_forward.w1.weight")),
                                            blocks::matmul_by(g_, weight(L + "feed_forward.w3.weight")),
                                            blocks::matmul_by(g_, weight(L + "feed_forward.w2.weight")),
                                            blocks::Act::Silu);
        return g_.add(x, g_.mul(g_.rms_norm(mlp, weight(L + "ffn_norm2.weight"), eps), gate_mlp));
    }

    Value final_layer(Value x, Value adaln_input, Value one) const {
        Graph::Scope s(g_, "final_layer");
        const Value scale = g_.add(g_.reshape(linear_bias(g_.silu(adaln_input), "final_layer.adaln_modulation"),
                                              {c_.emb_dim}),
                                   one);
        const Value zeros = g_.constant(HostTensor(DType::F32, {c_.emb_dim}));
        const Value normed = g_.layer_norm(x, scale, zeros, 1e-6f);
        return linear_bias(normed, "final_layer.linear");
    }

private:
    Graph& g_;
    const DitConfig& c_;
    const WeightStore& w_;
    Value inv_freq_, pair_axes_;
};

// Program 0: project Qwen3-VL 13-layer features [kT, 53248] -> [kT, 4608] + text role indicators.
Graph prefix_program(const DitConfig& c, const WeightStore& w) {
    Graph g;
    Builder b(g, c, w);
    const Value text = g.input("text", DType::F32, {kT, c.llm_features_dim});
    const Value normed = g.rms_norm(text, b.weight("llm_cond_norm.weight"), 1e-6f);
    Value h = b.linear_bias(normed, "llm_cond_proj");
    h = g.add(h, b.indicator("embed_image_indicator.weight", 0));
    h = g.add(h, b.indicator("reference_latent_indicator.weight", 0));
    g.output("cond", h);
    g.validate();
    return g;
}

// Program 1: 34-layer bidirectional single-stream DiT step + final velocity projection.
Graph step_program(const DitConfig& c, const WeightStore& w) {
    Graph g;
    Builder b(g, c, w);
    b.rope_tables();
    Value x = g.input("hidden", DType::F32, {kT, c.emb_dim});
    const Value positions = g.input("positions", DType::I32, {kT, 3});
    const Value t_emb = g.input("t_emb", DType::F32, {1, c.emb_dim});
    const Value adaln = b.adaln_from_time(t_emb);
    const Value one = g.constant(HostTensor::from_vector(DType::F32, {1}, std::vector<float>{1.0f}));
    for (int64_t l = 0; l < c.num_layers; ++l) {
        x = b.block(l, x, positions, adaln, one);
    }
    g.output("velocity", b.final_layer(x, adaln, one));
    g.validate();
    return g;
}

// Program 2: project reference image latents [kT, 512] -> [kT, 4608] + reference role indicators.
Graph ref_prefix_program(const DitConfig& c, const WeightStore& w) {
    Graph g;
    Builder b(g, c, w);
    const Value ref = g.input("ref_latents", DType::F32, {kT, c.ref_in_channels});
    Value h = b.linear_bias(ref, "ref_latent_proj");
    h = g.add(h, b.indicator("embed_image_indicator.weight", 0));
    h = g.add(h, b.indicator("reference_latent_indicator.weight", 1));
    g.output("cond", h);
    g.validate();
    return g;
}

// Program 3: project noisy output image latents [kT, 128] -> [kT, 4608] + output image role indicators.
Graph img_proj_program(const DitConfig& c, const WeightStore& w) {
    Graph g;
    Builder b(g, c, w);
    const Value latents = g.input("latents", DType::F32, {kT, c.in_channels});
    Value h = b.linear_bias(latents, "input_proj");
    h = g.add(h, b.indicator("embed_image_indicator.weight", 1));
    h = g.add(h, b.indicator("reference_latent_indicator.weight", 0));
    g.output("hidden", h);
    g.validate();
    return g;
}

}  // namespace

std::vector<Graph> denoiser_programs(const DitConfig& c, const WeightStore& w) {
    std::vector<Graph> programs;
    programs.push_back(prefix_program(c, w));
    programs.push_back(step_program(c, w));
    programs.push_back(ref_prefix_program(c, w));
    programs.push_back(img_proj_program(c, w));
    // Output image steps always have >= (256/16)^2 = 256 tokens, so plan step_program for long-step f16 GEMMs.
    programs[ImageModel::kStepProgram].set_min_tokens((kMinImageSide / (kAeScaleFactor * kPatchSize)) *
                                                      (kMinImageSide / (kAeScaleFactor * kPatchSize)));
    return programs;
}

}  // namespace xs::ideogram4_6
