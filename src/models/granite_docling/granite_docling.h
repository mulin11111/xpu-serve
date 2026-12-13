#pragma once

// Granite Docling V2 (ibm-granite/granite-docling-v2-2b, model_type "granite_docling",
// GraniteDoclingForConditionalGeneration):
// - Vision tower: SigLIP-style 27-layer 512x512 tile encoder (patch_size=16 -> 32x32=1024 patches, no RoPE,
//   gelu_pytorch_tanh), pixel_shuffle(scale_factor=2) -> 256 tokens/tile, coarse connector with fixed 2D sinusoidal
//   position embeddings [columns | rows], and DeepStack mergers tapped at deepstack_visual_indexes ([8, 16, 24]).
// - Image processor: aspect-ratio optimal tiling (1..max_patches, spread rule up to dense_max_patches, max 16 per
//   side) plus a 512x512 global thumbnail when split into >1 tile, with interleaved <fake_token_around_image>,
//   <row_r_col_c>, \n / \n\n, and <global-img> markers in the prompt.
// - Text decoder: Granite 4.0 transformer (GQA, RoPE, SwiGLU) with embedding_multiplier applied AFTER scattering image
//   embeddings into inputs_embeds, attention_multiplier as attention scale, residual_multiplier on attention and MLP
//   residuals, DeepStack additions after decoder layers 0..N-1, and logits divided by logits_scaling.

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "models/model.h"

namespace xs::granite_docling {

struct VisionConfig {
    int64_t hidden_size = 1152;
    int64_t intermediate_size = 4304;
    int64_t num_hidden_layers = 27;
    int64_t num_attention_heads = 16;
    int64_t num_channels = 3;
    int64_t image_size = 512;
    int64_t patch_size = 16;
    int64_t scale_factor = 2;
    int64_t out_hidden_size = 2048;
    double layer_norm_eps = 1e-6;
    std::vector<int64_t> deepstack_visual_indexes;  // 0-indexed encoder layers (e.g. {8, 16, 24})
    bool use_fine_route = false;

    int64_t head_dim() const { return hidden_size / num_attention_heads; }
    int64_t patches_per_side() const { return image_size / patch_size; }
    int64_t patches_per_tile() const { return patches_per_side() * patches_per_side(); }
    int64_t tokens_per_side() const { return patches_per_side() / scale_factor; }
    int64_t tokens_per_tile() const { return tokens_per_side() * tokens_per_side(); }
};

struct TextConfig {
    int64_t vocab_size = 133800;
    int64_t hidden_size = 2048;
    int64_t intermediate_size = 8192;
    int64_t num_hidden_layers = 24;
    int64_t num_attention_heads = 16;
    int64_t num_key_value_heads = 4;
    int64_t max_position_embeddings = 131072;
    double rms_norm_eps = 1e-5;
    double rope_theta = 10000000.0;
    double embedding_multiplier = 12.0;
    double attention_multiplier = 0.0078125;
    double residual_multiplier = 0.22;
    double logits_scaling = 8.0;
    bool attention_bias = false;
    bool mlp_bias = false;
    bool tie_word_embeddings = true;
    int32_t bos_token_id = 100257;
    int32_t eos_token_id = 100257;
    int32_t pad_token_id = 100256;

    int64_t head_dim() const { return hidden_size / num_attention_heads; }
};

struct ProcessorConfig {
    int64_t tile_height = 512;
    int64_t tile_width = 512;
    bool crop_to_patches = true;
    int64_t min_patches = 1;
    int64_t max_patches = 32;
    int64_t max_tiles_per_side = 16;
    int64_t dense_max_patches = 54;
    double dense_max_scale = 0.75;
    double dense_min_aspect = 0.0;
    double dense_max_aspect = 2.5;
    float rescale_factor = 1.0f / 255.0f;
    float image_mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    float image_std[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    int64_t image_seq_len = 256;
};

struct MarkerTokens {
    int32_t image_token_id = 100337;
    int32_t fake_image_token_id = -1;
    int32_t global_img_token_id = -1;
    int32_t newline_token_id = -1;
    int32_t double_newline_token_id = -1;  // merged "\n\n" token when present in tokenizer vocab
    // row_col[r][c] holds token ID of "<row_{r+1}_col_{c+1}>" for 0 <= r,c < 16.
    std::array<std::array<int32_t, 16>, 16> row_col{};
};

struct Config {
    VisionConfig vision;
    TextConfig text;
    ProcessorConfig processor;
    MarkerTokens markers;
    int32_t image_token_id = 100337;
    bool tie_word_embeddings = true;
};

Config parse_config(const nlohmann::json& config_json);
ProcessorConfig read_processor_config(const std::filesystem::path& dir, const VisionConfig& vision);
MarkerTokens read_marker_tokens(const std::filesystem::path& dir, int32_t image_token_id);

// Exact port of transformers' get_optimal_tiled_canvas: returns {num_columns, num_rows}.
std::pair<int64_t, int64_t> optimal_tiled_canvas(int64_t orig_h, int64_t orig_w, int64_t tile_h, int64_t tile_w,
                                                 int64_t min_tiles, int64_t max_tiles, int64_t max_side = 16);

// Exact port of transformers' get_page_tile_grid: returns {num_rows, num_columns}.
std::pair<int64_t, int64_t> page_tile_grid(int64_t orig_h, int64_t orig_w, const ProcessorConfig& p);

// Fixed 2D sinusoidal position embedding [grid_size * grid_size, embed_dim] laid out as [sin_w | cos_w | sin_h | cos_h]
// (GraniteDoclingPositionEmbedding.build: build_2d_sinusoidal_position_embedding(...).roll(embed_dim // 2, -1)).
HostTensor sinusoidal_2d_pos_embed(int64_t grid_size, int64_t embed_dim);

// Converts Granite Docling V2 DocLang XML markup (with <location value="..."/> and <otsl> tables) to clean Markdown.
std::string doclang_to_markdown(std::string_view doclang);

std::unique_ptr<VisionEncoder> make_vision_encoder(const Config& cfg, const WeightStore& weights);

std::unique_ptr<Model> load(const std::filesystem::path& dir, const nlohmann::json& config_json,
                            const LoadOptions& options = {});

}  // namespace xs::granite_docling
