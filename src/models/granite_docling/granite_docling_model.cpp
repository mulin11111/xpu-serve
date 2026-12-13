#include "models/granite_docling/granite_docling.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "models/common/blocks.h"
#include "models/config_util.h"
#include "util/error.h"
#include "util/log.h"

namespace xs::granite_docling {
namespace {

using graph::Graph;
using graph::kT;
using graph::Value;

int64_t media_width(const Config& cfg, bool with_vision) {
    if (!with_vision) return 0;
    return cfg.text.hidden_size * (1 + static_cast<int64_t>(cfg.vision.deepstack_visual_indexes.size()));
}

class GraniteDoclingModel final : public Model {
public:
    GraniteDoclingModel(Config cfg, ModelInfo info, std::unique_ptr<WeightStore> weights, bool with_vision, bool batch,
                        int64_t candidates)
        : cfg_(std::move(cfg)),
          info_(std::move(info)),
          weights_(std::move(weights)),
          with_vision_(with_vision),
          candidates_(candidates) {
        XS_CHECK(weights_->contains("model.text_model.embed_tokens.weight"),
                 "granite_docling: missing model.text_model.embed_tokens.weight");
        // Granite Docling V2 2B stores a distinct lm_head.weight even though config.json says tie_word_embeddings=true;
        // prefer lm_head.weight whenever present, falling back to embed_tokens.weight for tied checkpoints.
        head_ = weights_->contains("lm_head.weight") ? "lm_head.weight" : "model.text_model.embed_tokens.weight";
        if (with_vision_) vision_ = make_vision_encoder(cfg_, *weights_);
        build(step_, false);
        if (batch) build(batch_, true);
        batched_ = batch;
    }

    const ModelInfo& info() const override { return info_; }
    const Graph& graph() const override { return step_; }
    const Graph* batch_graph() const override { return batched_ ? &batch_ : nullptr; }
    const WeightStore& weights() const override { return *weights_; }
    const VisionEncoder* vision() const override { return vision_.get(); }

    void prepare_inputs(std::span<const int32_t> tokens, int64_t start_pos, std::span<const float* const> embeddings,
                        TensorMap& inputs) const override {
        const auto n = static_cast<int64_t>(tokens.size());
        XS_CHECK(n > 0, "granite_docling: a step needs at least one token");
        HostTensor ids(DType::I32, {n});
        HostTensor pos(DType::I32, {n});
        for (int64_t i = 0; i < n; ++i) {
            const int32_t t = tokens[static_cast<size_t>(i)];
            if (t < 0 || t >= cfg_.text.vocab_size) {
                fail("granite_docling: token id ", t, " outside the vocabulary (", cfg_.text.vocab_size, ")");
            }
            ids.data<int32_t>()[i] = t;
            pos.data<int32_t>()[i] = static_cast<int32_t>(start_pos + i);
        }
        inputs["token_ids"] = std::move(ids);
        inputs["positions"] = std::move(pos);
        if (with_vision_) {
            blocks::media_inputs(embeddings, n, media_width(cfg_, true), inputs);
        } else {
            XS_CHECK(embeddings.empty(), "granite_docling: vision encoder was disabled (--no-vision)");
        }
    }

private:
    Value weight(Graph& g, const std::string& name) const { return g.weight(*weights_, name); }
    Value norm(Graph& g, Value x, const std::string& name) const {
        return g.rms_norm(x, weight(g, name), static_cast<float>(cfg_.text.rms_norm_eps));
    }
    blocks::Linear proj(Graph& g, const std::string& name) const {
        return [this, &g, name](Value x) { return g.matmul(x, weight(g, name)); };
    }

    void build(Graph& g, bool all_rows) const {
        if (all_rows) g.allow_segments();
        const TextConfig& tc = cfg_.text;
        const int64_t d = tc.head_dim();
        const int64_t hidden = tc.hidden_size;
        const int64_t width = media_width(cfg_, with_vision_);
        const int64_t deepstack = with_vision_ ? static_cast<int64_t>(cfg_.vision.deepstack_visual_indexes.size()) : 0;

        const Value ids = g.input("token_ids", DType::I32, {kT});
        const Value pos = g.input("positions", DType::I32, {kT});
        const Value freq = g.constant(blocks::rope_inv_freq(tc.rope_theta, d, d / 2, d / 2));

        Value h = g.gather(weight(g, "model.text_model.embed_tokens.weight"), ids);
        Value media, keep;
        const auto media_slice = [&](int64_t k) -> Value {
            return width == hidden ? media : g.slice(media, 1, k * hidden, (k + 1) * hidden);
        };
        if (with_vision_) {
            media = g.input("media", DType::F32, {kT, width});
            keep = g.input("media_keep", DType::F32, {kT, 1});
            h = g.add(g.mul(h, keep), media_slice(0));
        }
        // GraniteDoclingTextModel.forward scales inputs_embeds by embedding_multiplier AFTER image scatter.
        if (tc.embedding_multiplier != 1.0) {
            h = g.scale(h, static_cast<float>(tc.embedding_multiplier));
        }

        const float res_mul = static_cast<float>(tc.residual_multiplier);
        for (int64_t i = 0; i < tc.num_hidden_layers; ++i) {
            const std::string slot = "layers." + std::to_string(i);
            const std::string L = "model.text_model." + slot + ".";
            Graph::Scope s(g, slot);

            blocks::AttentionSpec spec;
            spec.heads = tc.num_attention_heads;
            spec.kv_heads = tc.num_key_value_heads;
            spec.head_dim = d;
            spec.attrs.scale = static_cast<float>(tc.attention_multiplier);
            spec.kv_label = slot;

            const std::string A = L + "self_attn.";
            const blocks::AttentionParts parts{.q = proj(g, A + "q_proj.weight"),
                                               .k = proj(g, A + "k_proj.weight"),
                                               .v = proj(g, A + "v_proj.weight"),
                                               .o = proj(g, A + "o_proj.weight")};
            Value attn_out = blocks::attention(g, spec, parts, norm(g, h, L + "input_layernorm.weight"), pos, freq).out;
            if (tc.residual_multiplier != 1.0) attn_out = g.scale(attn_out, res_mul);
            h = g.add(h, attn_out);

            // BF16-trained Granite 4.0 SwiGLU activations (silu(gate) * up) can exceed f16 max (65504) during GEMM
            // prefill; scaling down before down_proj and absorbing the inverse into residual_multiplier is exact math
            // and keeps down_proj's input safely within f16 range.
            constexpr float kMlpDownScale = 1.0f / 64.0f;
            const auto down_scaled = [&](Value x) {
                return g.matmul(g.scale(x, kMlpDownScale), weight(g, L + "mlp.down_proj.weight"));
            };
            Value mlp_out = blocks::gated_mlp(g, norm(g, h, L + "post_attention_layernorm.weight"),
                                              proj(g, L + "mlp.gate_proj.weight"), proj(g, L + "mlp.up_proj.weight"),
                                              down_scaled, blocks::Act::Silu);
            mlp_out = g.scale(mlp_out, res_mul / kMlpDownScale);
            h = g.add(h, mlp_out);

            // DeepStack: add projected vision tap i to hidden_states at image-token positions after decoder layer i.
            if (with_vision_ && i < deepstack) {
                h = g.add(h, media_slice(i + 1));
            }
        }

        Graph::Scope scope(g, "head");
        const Value rows = norm(g, all_rows ? h : g.slice(h, 0, -1), "model.text_model.norm.weight");
        Value logits = g.matmul(rows, weight(g, head_));
        if (tc.logits_scaling != 1.0) {
            logits = g.scale(logits, static_cast<float>(1.0 / tc.logits_scaling));
        }
        blocks::head_outputs(g, logits, candidates_);
        g.validate();
        log::debug("granite_docling: graph has ", g.nodes().size(), " nodes, ", g.kv_slots().size(), " kv slots");
    }

    Config cfg_;
    ModelInfo info_;
    std::unique_ptr<WeightStore> weights_;
    bool with_vision_ = true;
    int64_t candidates_ = 0;
    std::string head_;
    std::unique_ptr<VisionEncoder> vision_;
    Graph step_, batch_;
    bool batched_ = false;
};

}  // namespace

std::unique_ptr<Model> load(const std::filesystem::path& dir, const nlohmann::json& config_json,
                            const LoadOptions& options) {
    if (!options.drafter.empty()) fail("granite_docling: --drafter is not supported");
    Config cfg = parse_config(config_json);
    cfg.processor = read_processor_config(dir, cfg.vision);
    if (options.vision) {
        cfg.markers = read_marker_tokens(dir, cfg.image_token_id);
    }

    ModelInfo info;
    info.arch = "granite_docling";
    info.id = cfg::model_id(dir);
    info.vocab_size = cfg.text.vocab_size;
    info.hidden_size = cfg.text.hidden_size;
    info.media_width = media_width(cfg, options.vision);
    info.max_position = cfg.text.max_position_embeddings;
    // "plain" preserves every DocLang XML and <location value="..."/> special token verbatim.
    info.dialect = "plain";

    std::vector<int32_t> stops;
    info.default_sampling = cfg::read_generation_defaults(dir, &stops);
    stops.push_back(cfg.text.eos_token_id);
    if (const auto eos = cfg::tokenizer_eos_id(dir)) stops.push_back(*eos);
    std::sort(stops.begin(), stops.end());
    stops.erase(std::unique(stops.begin(), stops.end()), stops.end());
    info.stop_token_ids = std::move(stops);

    auto weights = SafetensorsWeights::open_dir(dir);
    return std::make_unique<GraniteDoclingModel>(std::move(cfg), std::move(info), std::move(weights), options.vision,
                                                 options.batch, options.candidates);
}

}  // namespace xs::granite_docling
