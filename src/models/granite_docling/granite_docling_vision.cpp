#include "models/granite_docling/granite_docling.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "image/image.h"
#include "models/common/torch_nn.h"
#include "util/error.h"

namespace xs::granite_docling {
namespace {

using graph::Graph;
using graph::Value;

constexpr float kConnectorLayerNormEps = 1e-5f;  // PyTorch nn.LayerNorm default

class GraniteDoclingVision final : public VisionEncoder {
public:
    GraniteDoclingVision(Config cfg, const WeightStore& weights)
        : cfg_(std::move(cfg)), weights_(weights) {
        build_tile_graph();
    }

    std::vector<const Graph*> programs() const override { return {&tile_graph_}; }

    MediaInput warm_up_item() const override {
        // One 512x512 gray tile warms up the static tile encoder program without tiling overhead.
        image::Image gray;
        gray.width = cfg_.processor.tile_width;
        gray.height = cfg_.processor.tile_height;
        gray.rgb.assign(static_cast<size_t>(gray.width * gray.height * 3), 128);
        return prepare(gray);
    }

    int32_t placeholder_token() const override { return cfg_.markers.image_token_id; }
    int32_t soft_token() const override { return cfg_.markers.image_token_id; }

    std::vector<int32_t> token_run(int64_t num_tokens) const override {
        return std::vector<int32_t>(static_cast<size_t>(num_tokens), cfg_.markers.image_token_id);
    }

    // GraniteDoclingImageProcessor + GraniteDoclingProcessor:
    // 1. Choose (num_rows, num_cols) tile grid matching aspect ratio (+ spread rule).
    // 2. Bicubic resize to (num_cols * tile_w, num_rows * tile_h), slice into row-major tiles.
    // 3. If > 1 tile, append a bicubic-resized 512x512 global thumbnail tile.
    // 4. Normalize each tile with CLIP mean/std and pack into [1024, 768] patch matrix (one EncoderRun per tile).
    // 5. Build exact prompt_tokens matching replace_image_token:
    //    <fake_token_around_image><row_r_col_c><image>*256 ... \n ... (\n\n<fake_token_around_image><global-img><image>*256<fake_token_around_image>).
    MediaInput prepare(const image::Image& img) const override {
        const ProcessorConfig& pc = cfg_.processor;
        const VisionConfig& vc = cfg_.vision;
        const auto [num_rows, num_cols] = page_tile_grid(img.height, img.width, pc);
        const int64_t grid_tiles = num_rows * num_cols;
        const bool has_thumbnail = grid_tiles > 1;
        const int64_t total_tiles = grid_tiles + (has_thumbnail ? 1 : 0);

        const int64_t target_w = num_cols * pc.tile_width;
        const int64_t target_h = num_rows * pc.tile_height;
        const image::Image resized =
            (img.width == target_w && img.height == target_h) ? img : image::resize_bicubic(img, target_w, target_h);

        MediaInput media;
        media.modality = Modality::Image;
        media.num_tokens = total_tiles * vc.tokens_per_tile();
        media.runs.reserve(static_cast<size_t>(total_tiles));

        const auto pack_tile = [&](const image::Image& src, int64_t y0, int64_t x0) {
            const int64_t p = vc.patch_size;
            const int64_t gh = vc.patches_per_side();
            const int64_t gw = vc.patches_per_side();
            const int64_t patch_dim = vc.num_channels * p * p;
            HostTensor pixels(DType::F32, {gh * gw, patch_dim});
            float* dst = pixels.data<float>();
            for (int64_t gy = 0; gy < gh; ++gy) {
                for (int64_t gx = 0; gx < gw; ++gx) {
                    float* out = dst + (gy * gw + gx) * patch_dim;
                    for (int64_t c = 0; c < vc.num_channels; ++c) {
                        const float mean = pc.image_mean[c];
                        const float inv_std = 1.0f / pc.image_std[c];
                        for (int64_t dy = 0; dy < p; ++dy) {
                            const int64_t py = y0 + gy * p + dy;
                            for (int64_t dx = 0; dx < p; ++dx) {
                                const int64_t px = x0 + gx * p + dx;
                                const float v = static_cast<float>(src.at(py, px, static_cast<int>(c)));
                                *out++ = (v * pc.rescale_factor - mean) * inv_std;
                            }
                        }
                    }
                }
            }
            EncoderRun& run = media.runs.emplace_back();
            run.program = 0;
            run.rows = vc.tokens_per_tile();
            run.inputs.emplace("pixels", std::move(pixels));
        };

        for (int64_t r = 0; r < num_rows; ++r) {
            for (int64_t c = 0; c < num_cols; ++c) {
                pack_tile(resized, r * pc.tile_height, c * pc.tile_width);
            }
        }
        if (has_thumbnail) {
            const image::Image thumb = (img.width == pc.tile_width && img.height == pc.tile_height)
                                           ? img
                                           : image::resize_bicubic(img, pc.tile_width, pc.tile_height);
            pack_tile(thumb, 0, 0);
        }

        // Exact token expansion matching GraniteDoclingProcessor::replace_image_token.
        const MarkerTokens& m = cfg_.markers;
        const int64_t tpt = vc.tokens_per_tile();
        media.prompt_tokens.reserve(static_cast<size_t>(media.num_tokens + total_tiles * 3 + num_rows + 4));
        for (int64_t r = 0; r < num_rows; ++r) {
            for (int64_t c = 0; c < num_cols; ++c) {
                media.prompt_tokens.push_back(m.fake_image_token_id);
                media.prompt_tokens.push_back(m.row_col[static_cast<size_t>(r)][static_cast<size_t>(c)]);
                media.prompt_tokens.insert(media.prompt_tokens.end(), static_cast<size_t>(tpt), m.image_token_id);
            }
            if (r + 1 == num_rows && has_thumbnail) {
                // End-of-row "\n" immediately precedes thumbnail's leading "\n" -> merged "\n\n" token in ByteLevel BPE.
                if (m.double_newline_token_id >= 0) {
                    media.prompt_tokens.push_back(m.double_newline_token_id);
                } else {
                    media.prompt_tokens.push_back(m.newline_token_id);
                    media.prompt_tokens.push_back(m.newline_token_id);
                }
            } else {
                media.prompt_tokens.push_back(m.newline_token_id);
            }
        }
        if (has_thumbnail) {
            media.prompt_tokens.push_back(m.fake_image_token_id);
            media.prompt_tokens.push_back(m.global_img_token_id);
            media.prompt_tokens.insert(media.prompt_tokens.end(), static_cast<size_t>(tpt), m.image_token_id);
            media.prompt_tokens.push_back(m.fake_image_token_id);
        }

        return media;
    }

private:
    Value linear(Graph& g, Value x, const std::string& stem) const {
        return torch_nn::linear(g, weights_, x, stem);
    }

    Value layer_norm(Graph& g, Value x, const std::string& stem, float eps) const {
        return torch_nn::layer_norm(g, weights_, x, stem, eps);
    }

    // 2D pixel shuffle by scale_factor: [gh*gw, D] -> [(gh/s)*(gw/s), s*s*D] where each output cell (oh, ow)
    // concatenates the s x s input cells (oh*s + dh, ow*s + dw) in row-major (dh, dw) order.
    Value pixel_shuffle(Graph& g, Value x) const {
        const VisionConfig& vc = cfg_.vision;
        const int64_t s = vc.scale_factor;
        const int64_t oh = vc.tokens_per_side();
        const int64_t ow = vc.tokens_per_side();
        const int64_t d = vc.hidden_size;
        x = g.reshape(x, {oh, s, ow, s * d});
        x = g.transpose(x, {0, 2, 1, 3});
        return g.reshape(x, {oh * ow, s * s * d});
    }

    void build_tile_graph() {
        Graph& g = tile_graph_;
        const VisionConfig& vc = cfg_.vision;
        const int64_t patches = vc.patches_per_tile();
        const int64_t d = vc.hidden_size;
        const int64_t head_dim = vc.head_dim();
        const int64_t patch_dim = vc.num_channels * vc.patch_size * vc.patch_size;
        const float eps = static_cast<float>(vc.layer_norm_eps);
        const std::string V = "model.vision_model.";

        const Value pixels = g.input("pixels", DType::F32, {patches, patch_dim});

        // Patch embedding: Conv2d(3 -> D, k=patch, s=patch, pad=0) == Linear over flattened [3, patch, patch] + bias,
        // plus learned position_embedding [1024, D].
        Value x;
        {
            Graph::Scope s(g, "patch_embed");
            const Value w = g.reshape(g.weight(weights_, V + "embeddings.patch_embedding.weight"), {d, patch_dim});
            x = g.add(g.matmul(pixels, w), g.weight(weights_, V + "embeddings.patch_embedding.bias"));
            x = g.add(x, g.weight(weights_, V + "embeddings.position_embedding.weight"));
        }

        // 27 SigLIP bidirectional encoder layers (pre-LayerNorm, no RoPE, gelu_pytorch_tanh), capturing DeepStack taps.
        graph::AttentionAttrs attrs;
        attrs.causal = false;
        attrs.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));

        std::vector<Value> deepstack_taps(vc.deepstack_visual_indexes.size());
        std::vector<bool> deepstack_seen(vc.deepstack_visual_indexes.size(), false);

        for (int64_t i = 0; i < vc.num_hidden_layers; ++i) {
            const std::string L = V + "encoder.layers." + std::to_string(i) + ".";
            Graph::Scope s(g, "vision.layers." + std::to_string(i));
            Value h = layer_norm(g, x, L + "layer_norm1", eps);
            const auto proj_heads = [&](const char* name) {
                return g.reshape(linear(g, h, L + "self_attn." + name), {patches, vc.num_attention_heads, head_dim});
            };
            const Value attn = g.attention(proj_heads("q_proj"), proj_heads("k_proj"), proj_heads("v_proj"), attrs);
            x = g.add(x, linear(g, g.reshape(attn, {patches, d}), L + "self_attn.out_proj"));

            h = layer_norm(g, x, L + "layer_norm2", eps);
            x = g.add(x, linear(g, g.gelu_tanh(linear(g, h, L + "mlp.fc1")), L + "mlp.fc2"));

            for (size_t j = 0; j < vc.deepstack_visual_indexes.size(); ++j) {
                if (vc.deepstack_visual_indexes[j] == i) {
                    deepstack_taps[j] = x;
                    deepstack_seen[j] = true;
                }
            }
        }
        for (size_t j = 0; j < deepstack_seen.size(); ++j) {
            XS_CHECK(deepstack_seen[j], "granite_docling: deepstack layer ", vc.deepstack_visual_indexes[j],
                     " out of range (", vc.num_hidden_layers, ")");
        }

        // post_layernorm -> connector (coarse path)
        x = layer_norm(g, x, V + "post_layernorm", eps);

        const std::string C = V + "connector.";
        std::vector<Value> outputs;
        outputs.reserve(1 + deepstack_taps.size());
        {
            Graph::Scope s(g, "connector");
            Value h = layer_norm(g, x, C + "ln_in", kConnectorLayerNormEps);
            h = pixel_shuffle(g, h);
            h = g.matmul(h, g.weight(weights_, C + "coarse.projection.weight"));
            h = g.add(h, g.constant(sinusoidal_2d_pos_embed(vc.tokens_per_side(), vc.out_hidden_size)));
            h = g.gelu(layer_norm(g, h, C + "ln_mid", kConnectorLayerNormEps));
            h = g.matmul(h, g.weight(weights_, C + "mlp_fc2.weight"));
            h = layer_norm(g, h, C + "ln_out", kConnectorLayerNormEps);
            outputs.push_back(h);

            for (size_t j = 0; j < deepstack_taps.size(); ++j) {
                const std::string M = C + "coarse.deepstack_mergers." + std::to_string(j) + ".";
                Value ds = pixel_shuffle(g, deepstack_taps[j]);
                ds = layer_norm(g, ds, M + "layer_norm", kConnectorLayerNormEps);
                ds = linear(g, g.gelu(linear(g, ds, M + "linear_1")), M + "linear_2");
                outputs.push_back(ds);
            }
        }

        // Output: [256, (1 + deepstack) * out_hidden_size] (main image tokens first, then each deepstack feature).
        g.output("embeddings", outputs.size() == 1 ? outputs[0] : g.concat(outputs, 1));
        g.validate();
    }

    Config cfg_;
    const WeightStore& weights_;
    Graph tile_graph_;
};

}  // namespace

std::unique_ptr<VisionEncoder> make_vision_encoder(const Config& cfg, const WeightStore& weights) {
    return std::make_unique<GraniteDoclingVision>(cfg, weights);
}

}  // namespace xs::granite_docling
