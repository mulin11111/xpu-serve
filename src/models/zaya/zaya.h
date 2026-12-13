#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "models/model.h"

namespace xs::zaya {

enum class LayerType : uint8_t { Hybrid, HybridSliding };

struct RopeConfig {
    double theta = 5000000.0;
    double partial_rotary_factor = 0.5;
};

struct SingleForwardConfig {
    int64_t block_size = 16;
    int64_t markov_rank = 256;
    int32_t mask_token_id = 4;
    double draft_temperature_scale = 0.6;
};

struct Config {
    int64_t vocab_size = 0;
    int64_t hidden_size = 0;
    int64_t num_layers = 0;
    int64_t num_heads = 0;
    int64_t num_kv_heads = 0;
    int64_t head_dim = 0;
    int64_t moe_intermediate_size = 0;
    int64_t num_experts = 0;
    int64_t num_experts_per_tok = 0;
    int64_t router_hidden_size = 0;
    int64_t max_position = 0;
    int64_t sliding_window = 0;
    int64_t cca_time0 = 2;
    int64_t cca_time1 = 2;
    double rms_norm_eps = 1e-5;
    bool tie_word_embeddings = true;
    RopeConfig hybrid_rope;
    RopeConfig sliding_rope;
    std::vector<LayerType> layer_types;
    std::optional<SingleForwardConfig> single_forward;
};

// Parses config.json for model_type "zaya". Refuses unsupported variants by name.
Config parse_config(const nlohmann::json& j);

// Loads a ZAYA checkpoint (Zyphra/ZAYA1.5-8B-Diffusion, ZAYA1-8B) and builds its step graph (plus batch and
// single-forward diffusion speculation programs when requested).
std::unique_ptr<Model> load(const std::filesystem::path& dir, const nlohmann::json& config_json,
                            const LoadOptions& options = {});

}  // namespace xs::zaya
