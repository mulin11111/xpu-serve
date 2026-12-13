#include "models/cohere_asr/cohere_asr.h"

#include <algorithm>
#include <cctype>
#include <string>
#include <unordered_map>

#include "models/config_util.h"
#include "util/error.h"

namespace xs::cohere_asr {
namespace {

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool is_cjk_or_kana(char32_t cp) {
    return (0x4E00 <= cp && cp <= 0x9FFF) || (0x3400 <= cp && cp <= 0x4DBF) || (0x20000 <= cp && cp <= 0x2A6DF) ||
           (0x2A700 <= cp && cp <= 0x2B73F) || (0x2B740 <= cp && cp <= 0x2B81F) || (0x2B820 <= cp && cp <= 0x2CEAF) ||
           (0xF900 <= cp && cp <= 0xFAFF) || (0x2F800 <= cp && cp <= 0x2FA1F) || (0x3040 <= cp && cp <= 0x30FF) ||
           (0x31F0 <= cp && cp <= 0x31FF) || (0xFF66 <= cp && cp <= 0xFF9F);
}

float rope_theta_of(const nlohmann::json& j, float fallback) {
    if (j.contains("rope_parameters") && j.at("rope_parameters").is_object()) {
        return j.at("rope_parameters").value("rope_theta", fallback);
    }
    return j.value("rope_theta", fallback);
}

}  // namespace

Config parse_config(const nlohmann::json& config_json, const nlohmann::json& processor_json,
                    const nlohmann::json& generation_json) {
    Config c;
    XS_CHECK(config_json.value("model_type", "") == "cohere_asr_v2",
             "cohere_asr: expected model_type 'cohere_asr_v2'");

    if (config_json.contains("encoder_config") && config_json.at("encoder_config").is_object()) {
        const auto& e = config_json.at("encoder_config");
        c.encoder.hidden_size = e.value("hidden_size", c.encoder.hidden_size);
        c.encoder.num_hidden_layers = e.value("num_hidden_layers", c.encoder.num_hidden_layers);
        c.encoder.num_attention_heads = e.value("num_attention_heads", c.encoder.num_attention_heads);
        c.encoder.num_key_value_heads = e.value("num_key_value_heads", c.encoder.num_attention_heads);
        c.encoder.head_dim = e.value("head_dim", c.encoder.hidden_size / c.encoder.num_attention_heads);
        c.encoder.intermediate_size = e.value("intermediate_size", c.encoder.intermediate_size);
        c.encoder.rms_norm_eps = e.value("rms_norm_eps", c.encoder.rms_norm_eps);
        c.encoder.rope_theta = rope_theta_of(e, c.encoder.rope_theta);
        c.encoder.conv_kernel_size = e.value("conv_kernel_size", c.encoder.conv_kernel_size);
        c.encoder.subsampling_factor = e.value("subsampling_factor", c.encoder.subsampling_factor);
        c.encoder.subsampling_conv_channels =
            e.value("subsampling_conv_channels", c.encoder.subsampling_conv_channels);
        c.encoder.subsampling_conv_kernel_size =
            e.value("subsampling_conv_kernel_size", c.encoder.subsampling_conv_kernel_size);
        c.encoder.subsampling_conv_stride = e.value("subsampling_conv_stride", c.encoder.subsampling_conv_stride);
        c.encoder.num_mel_bins = e.value("num_mel_bins", c.encoder.num_mel_bins);
        c.encoder.feed_forward_residual_scale =
            e.value("feed_forward_residual_scale", c.encoder.feed_forward_residual_scale);
    }

    if (config_json.contains("decoder_config") && config_json.at("decoder_config").is_object()) {
        const auto& d = config_json.at("decoder_config");
        c.decoder.vocab_size = d.value("vocab_size", config_json.value("vocab_size", c.decoder.vocab_size));
        c.decoder.hidden_size = d.value("hidden_size", c.decoder.hidden_size);
        c.decoder.num_hidden_layers = d.value("num_hidden_layers", c.decoder.num_hidden_layers);
        c.decoder.num_attention_heads = d.value("num_attention_heads", c.decoder.num_attention_heads);
        c.decoder.num_key_value_heads = d.value("num_key_value_heads", c.decoder.num_key_value_heads);
        c.decoder.head_dim = d.value("head_dim", c.decoder.hidden_size / c.decoder.num_attention_heads);
        c.decoder.intermediate_size = d.value("intermediate_size", c.decoder.intermediate_size);
        c.decoder.rms_norm_eps = d.value("rms_norm_eps", c.decoder.rms_norm_eps);
        c.decoder.rope_theta = rope_theta_of(d, c.decoder.rope_theta);
        c.decoder.max_position_embeddings = d.value("max_position_embeddings", c.decoder.max_position_embeddings);
        c.decoder.pad_token_id = d.value("pad_token_id", config_json.value("pad_token_id", c.decoder.pad_token_id));
        c.decoder.bos_token_id = d.value("bos_token_id", config_json.value("bos_token_id", c.decoder.bos_token_id));
        c.decoder.eos_token_id = d.value("eos_token_id", config_json.value("eos_token_id", c.decoder.eos_token_id));
        c.decoder.decoder_start_token_id =
            config_json.value("decoder_start_token_id", c.decoder.decoder_start_token_id);
    }

    if (config_json.contains("alignment_head_config") && config_json.at("alignment_head_config").is_object()) {
        const auto& a = config_json.at("alignment_head_config");
        c.alignment.present = true;
        c.alignment.word_timestamp_layer = a.value("word_timestamp_layer", c.alignment.word_timestamp_layer);
        c.alignment.vocab_size = a.value("vocab_size", c.alignment.vocab_size);
        c.alignment.word_boundary_layer = a.value("word_boundary_layer", c.alignment.word_boundary_layer);
        c.alignment.hidden_size = a.value("hidden_size", c.alignment.hidden_size);
        c.alignment.kernel_size = a.value("kernel_size", c.alignment.kernel_size);
        if (a.contains("word_boundary_dilations") && a.at("word_boundary_dilations").is_array()) {
            c.alignment.dilations.clear();
            for (const auto& v : a.at("word_boundary_dilations")) c.alignment.dilations.push_back(v.get<int64_t>());
        }
    }

    if (processor_json.is_object()) {
        if (processor_json.contains("feature_extractor") && processor_json.at("feature_extractor").is_object()) {
            const auto& f = processor_json.at("feature_extractor");
            c.features.sample_rate = f.value("sampling_rate", c.features.sample_rate);
            c.features.n_fft = f.value("n_fft", c.features.n_fft);
            c.features.win_length = f.value("win_length", c.features.win_length);
            c.features.hop_length = f.value("hop_length", c.features.hop_length);
            c.features.n_mels = f.value("feature_size", c.features.n_mels);
            c.features.preemphasis = f.value("preemphasis", c.features.preemphasis);
            c.features.dither = f.value("dither", c.features.dither);
            c.features.max_audio_clip_s = f.value("max_audio_clip_s", c.features.max_audio_clip_s);
            c.features.overlap_chunk_second = f.value("overlap_chunk_second", c.features.overlap_chunk_second);
            c.features.min_energy_window_samples =
                f.value("min_energy_window_samples", c.features.min_energy_window_samples);
        }
        c.alignment.boundary_window_frames =
            processor_json.value("word_boundary_window_frames", c.alignment.boundary_window_frames);
        c.alignment.boundary_penalty = processor_json.value("word_boundary_penalty", c.alignment.boundary_penalty);
        c.alignment.boundary_min_duration_frames =
            processor_json.value("word_boundary_min_duration_frames", c.alignment.boundary_min_duration_frames);
        if (processor_json.contains("prompt_slots") && processor_json.at("prompt_slots").is_object()) {
            const auto& slots = processor_json.at("prompt_slots");
            if (slots.contains("language") && slots.at("language").contains("values") &&
                slots.at("language").at("values").is_array()) {
                c.supported_languages.clear();
                for (const auto& v : slots.at("language").at("values")) {
                    c.supported_languages.push_back(v.get<std::string>());
                }
            }
        }
    }

    if (generation_json.is_object()) {
        c.max_length = generation_json.value("max_length", c.max_length);
        c.decoder.eos_token_id = generation_json.value("eos_token_id", c.decoder.eos_token_id);
        c.decoder.decoder_start_token_id =
            generation_json.value("decoder_start_token_id", c.decoder.decoder_start_token_id);
    }

    XS_CHECK(c.encoder.subsampling_factor == 8 && c.encoder.subsampling_conv_stride == 2 &&
                 c.encoder.subsampling_conv_kernel_size == 3,
             "cohere_asr: only 8x subsampling (3x stride-2 k=3 conv) is supported");
    XS_CHECK(c.encoder.num_mel_bins == c.features.n_mels && c.encoder.num_mel_bins == 128,
             "cohere_asr: expected 128 mel bins, got ", c.encoder.num_mel_bins);
    XS_CHECK(c.encoder.head_dim % 8 == 0 && c.decoder.head_dim % 8 == 0,
             "cohere_asr: head dims must be multiples of 8");
    return c;
}

std::string normalize_language(std::string_view language, const std::vector<std::string>& supported) {
    if (language.empty()) return {};
    static const std::unordered_map<std::string, std::string> kAliases = {
        {"arabic", "ar"},     {"german", "de"},    {"deutsch", "de"},  {"greek", "el"},    {"english", "en"},
        {"spanish", "es"},    {"espanol", "es"},   {"french", "fr"},   {"francais", "fr"}, {"italian", "it"},
        {"italiano", "it"},   {"japanese", "ja"},  {"korean", "ko"},   {"dutch", "nl"},    {"nederlands", "nl"},
        {"polish", "pl"},     {"polski", "pl"},    {"portuguese", "pt"}, {"vietnamese", "vi"},
        {"chinese", "zh"},    {"mandarin", "zh"},  {"zh-cn", "zh"},    {"zh-tw", "zh"},    {"auto", ""},
        {"unklang", ""},
    };
    std::string key = to_lower_ascii(language);
    if (const auto it = kAliases.find(key); it != kAliases.end()) key = it->second;
    if (key.empty()) return {};
    // Strip locale subtag (e.g. "en-US" -> "en")
    if (const size_t dash = key.find_first_of("-_"); dash != std::string::npos) key.resize(dash);
    if (std::find(supported.begin(), supported.end(), key) != supported.end()) return key;
    std::string list;
    for (const auto& l : supported) list += (list.empty() ? "" : ", ") + l;
    fail("unsupported language '", language, "' for Cohere Transcribe 2.0 (supported: ", list,
         ", or omit for auto-detect)");
}

std::string normalize_transcript_mode(std::string_view mode) {
    if (mode.empty()) return "verbatim";
    const std::string key = to_lower_ascii(mode);
    if (key == "verbatim" || key == "clean") return key;
    fail("transcript_mode must be 'verbatim' or 'clean', got '", mode, "'");
}

bool is_cjk_or_kana_script(std::string_view text) {
    size_t letters = 0;
    size_t cjk = 0;
    size_t pos = 0;
    while (pos < text.size()) {
        const uint8_t b0 = static_cast<uint8_t>(text[pos]);
        char32_t cp = 0;
        size_t len = 1;
        if (b0 < 0x80) {
            cp = b0;
        } else if ((b0 & 0xE0) == 0xC0 && pos + 1 < text.size()) {
            cp = ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(text[pos + 1]) & 0x3Fu);
            len = 2;
        } else if ((b0 & 0xF0) == 0xE0 && pos + 2 < text.size()) {
            cp = ((b0 & 0x0Fu) << 12) | ((static_cast<uint8_t>(text[pos + 1]) & 0x3Fu) << 6) |
                 (static_cast<uint8_t>(text[pos + 2]) & 0x3Fu);
            len = 3;
        } else if ((b0 & 0xF8) == 0xF0 && pos + 3 < text.size()) {
            cp = ((b0 & 0x07u) << 18) | ((static_cast<uint8_t>(text[pos + 1]) & 0x3Fu) << 12) |
                 ((static_cast<uint8_t>(text[pos + 2]) & 0x3Fu) << 6) |
                 (static_cast<uint8_t>(text[pos + 3]) & 0x3Fu);
            len = 4;
        }
        pos += len;
        if (is_cjk_or_kana(cp)) {
            ++letters;
            ++cjk;
        } else if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || (cp >= 0xC0 && cp <= 0x024F) ||
                   (cp >= 0x0370 && cp <= 0x03FF) || (cp >= 0x0600 && cp <= 0x06FF) || (cp >= 0xAC00 && cp <= 0xD7AF) ||
                   (cp >= 0x1E00 && cp <= 0x1EFF)) {
            ++letters;
        }
    }
    return 2 * cjk > letters;
}

}  // namespace xs::cohere_asr
