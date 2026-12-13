#include "models/zaya/zaya.h"

#include <cmath>
#include <string>

#include "models/config_util.h"
#include "util/error.h"

namespace xs::zaya {
namespace {

std::string get_string_or(const nlohmann::json& obj, const char* key, const std::string& fallback,
                          const std::string& where) {
    if (!obj.contains(key) || obj.at(key).is_null()) return fallback;
    return cfg::get_string(obj, key, where);
}

double get_float_or(const nlohmann::json& obj, const char* key, double fallback, const std::string& where) {
    if (!obj.contains(key) || obj.at(key).is_null()) return fallback;
    return cfg::get_float(obj, key, where);
}

RopeConfig parse_rope_entry(const nlohmann::json& entry, double fallback_partial, const std::string& where) {
    XS_CHECK(entry.is_object(), where, " must be an object");
    const std::string rope_type = get_string_or(entry, "rope_type", "default", where);
    if (rope_type != "default") {
        fail(where, ": rope_type '", rope_type, "' is not supported (only 'default')");
    }
    RopeConfig r;
    r.theta = cfg::get_float(entry, "rope_theta", where);
    r.partial_rotary_factor = get_float_or(entry, "partial_rotary_factor", fallback_partial, where);
    XS_CHECK(r.theta > 0.0, where, ": rope_theta must be positive");
    XS_CHECK(r.partial_rotary_factor > 0.0 && r.partial_rotary_factor <= 1.0, where,
             ": partial_rotary_factor must be in (0, 1], got ", r.partial_rotary_factor);
    return r;
}

}  // namespace

Config parse_config(const nlohmann::json& j) {
    const std::string where = "config.json";
    const std::string type = cfg::get_string(j, "model_type", where);
    if (type != "zaya") fail(where, ": expected model_type 'zaya', got '", type, "'");

    if (cfg::get_bool_or(j, "attention_bias", false, where)) {
        fail("zaya: attention_bias=true is not supported");
    }
    if (cfg::get_bool_or(j, "lm_head_bias", false, where)) {
        fail("zaya: lm_head_bias=true is not supported");
    }
    const std::string act = get_string_or(j, "hidden_act", "silu", where);
    if (act != "silu") fail("zaya: hidden_act '", act, "' is not supported (only 'silu')");

    Config c;
    c.vocab_size = cfg::get_int(j, "vocab_size", where);
    c.hidden_size = cfg::get_int(j, "hidden_size", where);
    c.num_layers = cfg::get_int(j, "num_hidden_layers", where);
    c.num_heads = cfg::get_int(j, "num_attention_heads", where);
    c.num_kv_heads = cfg::get_int(j, "num_key_value_heads", where);
    c.head_dim = cfg::get_int_or(j, "head_dim", c.hidden_size / c.num_heads, where);
    c.moe_intermediate_size = cfg::get_int(j, "moe_intermediate_size", where);
    c.num_experts = cfg::get_int(j, "num_experts", where);
    c.num_experts_per_tok = cfg::get_int(j, "num_experts_per_tok", where);
    c.router_hidden_size = cfg::get_int(j, "router_hidden_size", where);
    c.max_position = cfg::get_int(j, "max_position_embeddings", where);
    c.rms_norm_eps = get_float_or(j, "rms_norm_eps", 1e-5, where);
    c.tie_word_embeddings = cfg::get_bool_or(j, "tie_word_embeddings", true, where);
    c.cca_time0 = cfg::get_int_or(j, "cca_time0", 2, where);
    c.cca_time1 = cfg::get_int_or(j, "cca_time1", 2, where);

    XS_CHECK(c.vocab_size > 0 && c.hidden_size > 0 && c.num_layers > 0 && c.num_heads > 0 && c.num_kv_heads > 0 &&
                 c.head_dim > 0 && c.moe_intermediate_size > 0 && c.num_experts > 0 && c.num_experts_per_tok > 0 &&
                 c.num_experts_per_tok <= c.num_experts && c.router_hidden_size > 0 && c.max_position > 0,
             "zaya: invalid non-positive dimensions in ", where);
    XS_CHECK(c.num_heads % c.num_kv_heads == 0, "zaya: num_attention_heads (", c.num_heads,
             ") must be a multiple of num_key_value_heads (", c.num_kv_heads, ")");
    XS_CHECK((c.num_kv_heads * c.head_dim) % 2 == 0, "zaya: kv projection width must be even for delayed V");
    XS_CHECK(c.cca_time0 == 2 && c.cca_time1 == 2, "zaya: cca_time0=", c.cca_time0, ", cca_time1=", c.cca_time1,
             " is not supported (only cca_time0=2, cca_time1=2)");

    bool has_hybrid = false, has_sliding = false;
    if (j.contains("layer_types") && !j.at("layer_types").is_null()) {
        const auto& lt = j.at("layer_types");
        XS_CHECK(lt.is_array() && static_cast<int64_t>(lt.size()) == c.num_layers,
                 "zaya: layer_types must have ", c.num_layers, " entries");
        c.layer_types.reserve(static_cast<size_t>(c.num_layers));
        for (size_t i = 0; i < lt.size(); ++i) {
            XS_CHECK(lt[i].is_string(), "zaya: layer_types[", i, "] must be a string");
            const std::string s = lt[i].get<std::string>();
            if (s == "hybrid") {
                c.layer_types.push_back(LayerType::Hybrid);
                has_hybrid = true;
            } else if (s == "hybrid_sliding") {
                c.layer_types.push_back(LayerType::HybridSliding);
                has_sliding = true;
            } else {
                fail("zaya: unsupported layer_types[", i, "] = '", s, "' (only 'hybrid' and 'hybrid_sliding')");
            }
        }
    } else {
        c.layer_types.assign(static_cast<size_t>(c.num_layers), LayerType::Hybrid);
        has_hybrid = true;
    }

    if (has_sliding) {
        c.sliding_window = cfg::get_int(j, "sliding_window", where);
        XS_CHECK(c.sliding_window > 0, "zaya: sliding_window must be positive when hybrid_sliding layers are present");
    } else if (j.contains("sliding_window") && !j.at("sliding_window").is_null()) {
        c.sliding_window = cfg::get_int(j, "sliding_window", where);
    }

    const double top_partial = get_float_or(j, "partial_rotary_factor", 0.5, where);
    if (j.contains("rope_parameters") && j.at("rope_parameters").is_object()) {
        const auto& rp = j.at("rope_parameters");
        if (rp.contains("hybrid") && rp.at("hybrid").is_object()) {
            c.hybrid_rope = parse_rope_entry(rp.at("hybrid"), top_partial, "config.json rope_parameters.hybrid");
        } else if (rp.contains("rope_theta")) {
            c.hybrid_rope = parse_rope_entry(rp, top_partial, "config.json rope_parameters");
        } else if (has_hybrid) {
            fail("zaya: rope_parameters is missing 'hybrid'");
        }
        if (has_sliding) {
            if (rp.contains("hybrid_sliding") && rp.at("hybrid_sliding").is_object()) {
                c.sliding_rope =
                    parse_rope_entry(rp.at("hybrid_sliding"), top_partial, "config.json rope_parameters.hybrid_sliding");
            } else {
                c.sliding_rope = c.hybrid_rope;
            }
        }
    } else {
        c.hybrid_rope.theta = get_float_or(j, "rope_theta", 5000000.0, where);
        c.hybrid_rope.partial_rotary_factor = top_partial;
        c.sliding_rope = c.hybrid_rope;
    }

    const auto check_rope_dim = [&](const RopeConfig& r, const char* name) {
        const int64_t rdim = static_cast<int64_t>(std::floor(static_cast<double>(c.head_dim) * r.partial_rotary_factor));
        XS_CHECK(rdim > 0 && rdim <= c.head_dim && rdim % 2 == 0, "zaya: ", name, " rotary_dim (", rdim,
                 ") must be positive, even, and <= head_dim (", c.head_dim, ")");
    };
    if (has_hybrid) check_rope_dim(c.hybrid_rope, "hybrid");
    if (has_sliding) check_rope_dim(c.sliding_rope, "hybrid_sliding");

    if (j.contains("single_forward") && !j.at("single_forward").is_null()) {
        const auto& sf = j.at("single_forward");
        XS_CHECK(sf.is_object(), "zaya: single_forward must be an object");
        const std::string sf_where = "config.json single_forward";
        const std::string head = cfg::get_string(sf, "draft_head_type", sf_where);
        if (head != "dspark_markov") {
            fail(sf_where, ": draft_head_type '", head, "' is not supported (only 'dspark_markov')");
        }
        SingleForwardConfig sfc;
        sfc.block_size = cfg::get_int(sf, "block_size", sf_where);
        sfc.markov_rank = cfg::get_int(sf, "markov_rank", sf_where);
        sfc.mask_token_id = static_cast<int32_t>(cfg::get_int(sf, "mask_token_id", sf_where));
        sfc.draft_temperature_scale = get_float_or(sf, "draft_temperature_scale", 0.6, sf_where);
        XS_CHECK(sfc.block_size >= 2, sf_where, ": block_size must be >= 2, got ", sfc.block_size);
        XS_CHECK(sfc.markov_rank > 0, sf_where, ": markov_rank must be positive, got ", sfc.markov_rank);
        XS_CHECK(sfc.mask_token_id >= 0 && sfc.mask_token_id < c.vocab_size, sf_where, ": mask_token_id ",
                 sfc.mask_token_id, " outside vocab_size ", c.vocab_size);
        XS_CHECK(sfc.draft_temperature_scale > 0.0, sf_where, ": draft_temperature_scale must be positive");
        c.single_forward = sfc;
    }

    return c;
}

}  // namespace xs::zaya
