#include "models/config_util.h"
#include "models/kokoro/kokoro.h"
#include "util/error.h"

namespace xs::kokoro {

bool is_checkpoint(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::exists(dir / "config.json", ec)) return false;
    if (!std::filesystem::exists(dir / "kokoro-v1_0.pth", ec) &&
        !std::filesystem::exists(dir / "kokoro-v1_1-zh.pth", ec)) {
        return false;
    }
    const auto j = cfg::read_json(dir / "config.json");
    return j.is_object() && j.contains("istftnet") && j.contains("plbert") && j.contains("vocab");
}

Config parse_config(const nlohmann::json& j) {
    const std::string where = "config.json";
    Config c;
    c.dim_in = cfg::get_int_or(j, "dim_in", 64, where);
    c.hidden_dim = cfg::get_int_or(j, "hidden_dim", 512, where);
    c.max_dur = cfg::get_int_or(j, "max_dur", 50, where);
    c.n_layer = cfg::get_int_or(j, "n_layer", 3, where);
    c.n_mels = cfg::get_int_or(j, "n_mels", 80, where);
    c.n_token = cfg::get_int_or(j, "n_token", 178, where);
    c.style_dim = cfg::get_int_or(j, "style_dim", 128, where);
    c.text_encoder_kernel_size = cfg::get_int_or(j, "text_encoder_kernel_size", 5, where);

    XS_CHECK(j.contains("plbert") && j.at("plbert").is_object(), "kokoro: config.json missing plbert");
    const auto& pb = j.at("plbert");
    c.plbert.hidden_size = cfg::get_int(pb, "hidden_size", "config.json plbert");
    c.plbert.num_attention_heads = cfg::get_int(pb, "num_attention_heads", "config.json plbert");
    c.plbert.intermediate_size = cfg::get_int(pb, "intermediate_size", "config.json plbert");
    c.plbert.max_position_embeddings = cfg::get_int(pb, "max_position_embeddings", "config.json plbert");
    c.plbert.num_hidden_layers = cfg::get_int(pb, "num_hidden_layers", "config.json plbert");
    c.plbert.embedding_size = cfg::get_int_or(pb, "embedding_size", 128, "config.json plbert");

    XS_CHECK(j.contains("istftnet") && j.at("istftnet").is_object(), "kokoro: config.json missing istftnet");
    const auto& is = j.at("istftnet");
    const auto i64_list = [&](const nlohmann::json& obj, const char* key, const char* w) {
        const auto v = cfg::get_int_list(obj, key, w);
        return std::vector<int64_t>(v.begin(), v.end());
    };
    c.istftnet.upsample_rates = i64_list(is, "upsample_rates", "config.json istftnet");
    c.istftnet.upsample_kernel_sizes = i64_list(is, "upsample_kernel_sizes", "config.json istftnet");
    c.istftnet.upsample_initial_channel = cfg::get_int(is, "upsample_initial_channel", "config.json istftnet");
    c.istftnet.resblock_kernel_sizes = i64_list(is, "resblock_kernel_sizes", "config.json istftnet");
    c.istftnet.gen_istft_n_fft = cfg::get_int(is, "gen_istft_n_fft", "config.json istftnet");
    c.istftnet.gen_istft_hop_size = cfg::get_int(is, "gen_istft_hop_size", "config.json istftnet");
    XS_CHECK(is.contains("resblock_dilation_sizes") && is.at("resblock_dilation_sizes").is_array(),
             "kokoro: config.json istftnet missing resblock_dilation_sizes");
    c.istftnet.resblock_dilation_sizes.clear();
    for (const auto& row : is.at("resblock_dilation_sizes")) {
        XS_CHECK(row.is_array(), "kokoro: resblock_dilation_sizes entry must be an array");
        std::vector<int64_t> dils;
        for (const auto& v : row) dils.push_back(v.get<int64_t>());
        c.istftnet.resblock_dilation_sizes.push_back(std::move(dils));
    }

    XS_CHECK(j.contains("vocab") && j.at("vocab").is_object(), "kokoro: config.json missing vocab");
    for (const auto& [sym, id] : j.at("vocab").items()) {
        XS_CHECK(id.is_number_integer(), "kokoro: vocab id for '", sym, "' must be an integer");
        c.vocab[sym] = id.get<int32_t>();
    }
    XS_CHECK(c.istftnet.upsample_rates.size() == 2 && c.istftnet.upsample_kernel_sizes.size() == 2,
             "kokoro: expected 2 upsample stages");
    XS_CHECK(c.istftnet.upsample_kernel_sizes[0] == 2 * c.istftnet.upsample_rates[0] &&
                 c.istftnet.upsample_kernel_sizes[1] == 2 * c.istftnet.upsample_rates[1],
             "kokoro: expected upsample_kernel_size == 2 * upsample_rate");
    return c;
}

}  // namespace xs::kokoro
