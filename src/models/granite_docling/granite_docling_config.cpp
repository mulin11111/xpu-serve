#include "models/granite_docling/granite_docling.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <sstream>
#include <unordered_map>

#include "models/config_util.h"
#include "util/error.h"

namespace xs::granite_docling {
namespace {

double get_float_or(const nlohmann::json& obj, const char* key, double fallback, const std::string& where) {
    if (!obj.contains(key) || obj.at(key).is_null()) return fallback;
    return cfg::get_float(obj, key, where);
}

void read_rgb_triple(const nlohmann::json& obj, const char* key, float out[3], const std::string& where) {
    if (!obj.contains(key) || obj.at(key).is_null()) return;
    const auto& arr = obj.at(key);
    XS_CHECK(arr.is_array() && arr.size() == 3, where, ": '", key, "' must be a 3-element array");
    for (size_t i = 0; i < 3; ++i) {
        XS_CHECK(arr[i].is_number(), where, ": '", key, "' element ", i, " must be a number");
        out[i] = static_cast<float>(arr[i].get<double>());
    }
}

std::string trim_copy(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

std::string strip_locations_and_inline_tags(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        if (s[i] == '<') {
            const size_t close = s.find('>', i + 1);
            if (close != std::string_view::npos) {
                const std::string_view tag = s.substr(i + 1, close - i - 1);
                if (tag.rfind("location ", 0) == 0 || tag.rfind("loc_", 0) == 0) {
                    i = close + 1;
                    continue;
                }
                if (tag == "br/" || tag == "br") {
                    out += " ";
                    i = close + 1;
                    continue;
                }
                if (tag == "bold" || tag == "/bold") {
                    out += "**";
                    i = close + 1;
                    continue;
                }
                if (tag == "italic" || tag == "/italic") {
                    out += "*";
                    i = close + 1;
                    continue;
                }
                if (tag == "inline class=\"code\"" || tag == "code") {
                    out += "`";
                    i = close + 1;
                    continue;
                }
                if (tag == "inline class=\"formula\"") {
                    out += "$";
                    i = close + 1;
                    continue;
                }
                if (tag == "/inline" || tag == "/code") {
                    // Close code or formula if opened; caller handles simple inline spans cleanly below.
                    i = close + 1;
                    continue;
                }
                if (!tag.empty() && (std::isalpha(static_cast<unsigned char>(tag[0])) || tag[0] == '/')) {
                    i = close + 1;
                    continue;
                }
            }
        }
        out.push_back(s[i++]);
    }
    return trim_copy(out);
}

// Converts an OTSL block (<otsl>...</otsl> inner text) into a GitHub-Flavored Markdown table.
std::string otsl_to_markdown(std::string_view body) {
    struct Row {
        std::vector<std::string> cells;
        bool is_header = false;
    };
    std::vector<Row> rows;
    Row current;
    bool in_cell = false;
    std::string cell_buf;

    const auto flush_cell = [&] {
        if (!in_cell) return;
        std::string text = strip_locations_and_inline_tags(cell_buf);
        // Escape raw pipes and collapse newlines inside table cells.
        std::string cleaned;
        cleaned.reserve(text.size());
        for (char c : text) {
            if (c == '|') {
                cleaned += "\\|";
            } else if (c == '\n' || c == '\r') {
                if (!cleaned.empty() && cleaned.back() != ' ') cleaned.push_back(' ');
            } else {
                cleaned.push_back(c);
            }
        }
        current.cells.push_back(trim_copy(cleaned));
        cell_buf.clear();
        in_cell = false;
    };

    const auto flush_row = [&] {
        flush_cell();
        if (!current.cells.empty()) {
            rows.push_back(std::move(current));
            current = Row{};
        }
    };

    for (size_t i = 0; i < body.size();) {
        if (body[i] == '<') {
            const size_t close = body.find('>', i + 1);
            if (close != std::string_view::npos) {
                const std::string_view tag = body.substr(i + 1, close - i - 1);
                if (tag == "nl/" || tag == "nl") {
                    flush_row();
                    i = close + 1;
                    continue;
                }
                if (tag == "ched/" || tag == "rhed/" || tag == "srow/" || tag == "fcel/" || tag == "ecel/" ||
                    tag == "lcel/" || tag == "ucel/" || tag == "xcel/" || tag == "corn/") {
                    flush_cell();
                    if (tag == "ched/") current.is_header = true;
                    in_cell = true;
                    i = close + 1;
                    continue;
                }
                if (tag.rfind("location ", 0) == 0 || tag.rfind("loc_", 0) == 0) {
                    i = close + 1;
                    continue;
                }
            }
        }
        if (in_cell) cell_buf.push_back(body[i]);
        ++i;
    }
    flush_row();

    if (rows.empty()) return "";
    size_t max_cols = 0;
    for (const Row& r : rows) max_cols = std::max(max_cols, r.cells.size());
    if (max_cols == 0) return "";

    std::string out;
    const auto emit_row = [&](const std::vector<std::string>& cells) {
        out += "|";
        for (size_t c = 0; c < max_cols; ++c) {
            out += " ";
            if (c < cells.size()) out += cells[c];
            out += " |";
        }
        out += "\n";
    };
    const auto emit_sep = [&] {
        out += "|";
        for (size_t c = 0; c < max_cols; ++c) out += " --- |";
        out += "\n";
    };

    emit_row(rows[0].cells);
    emit_sep();
    for (size_t r = 1; r < rows.size(); ++r) emit_row(rows[r].cells);
    return out;
}

}  // namespace

Config parse_config(const nlohmann::json& root) {
    Config cfg;
    const std::string where = "config.json";
    cfg.image_token_id = static_cast<int32_t>(cfg::get_int_or(root, "image_token_id", 100337, where));
    cfg.tie_word_embeddings = cfg::get_bool_or(root, "tie_word_embeddings", true, where);

    XS_CHECK(root.contains("vision_config") && root.at("vision_config").is_object(),
             "granite_docling: config.json missing vision_config");
    {
        const auto& vc = root.at("vision_config");
        const std::string vw = "config.json vision_config";
        cfg.vision.hidden_size = cfg::get_int_or(vc, "hidden_size", 1152, vw);
        cfg.vision.intermediate_size = cfg::get_int_or(vc, "intermediate_size", 4304, vw);
        cfg.vision.num_hidden_layers = cfg::get_int_or(vc, "num_hidden_layers", 27, vw);
        cfg.vision.num_attention_heads = cfg::get_int_or(vc, "num_attention_heads", 16, vw);
        cfg.vision.num_channels = cfg::get_int_or(vc, "num_channels", 3, vw);
        cfg.vision.image_size = cfg::get_int_or(vc, "image_size", 512, vw);
        cfg.vision.patch_size = cfg::get_int_or(vc, "patch_size", 16, vw);
        cfg.vision.scale_factor = cfg::get_int_or(vc, "scale_factor", 2, vw);
        cfg.vision.out_hidden_size = cfg::get_int_or(vc, "out_hidden_size", 2048, vw);
        cfg.vision.layer_norm_eps = get_float_or(vc, "layer_norm_eps", 1e-6, vw);
        cfg.vision.use_fine_route = cfg::get_bool_or(vc, "use_fine_route", false, vw);
        if (vc.contains("deepstack_visual_indexes") && vc.at("deepstack_visual_indexes").is_array()) {
            for (const auto& idx : vc.at("deepstack_visual_indexes")) {
                XS_CHECK(idx.is_number_integer(), vw, ": deepstack_visual_indexes must contain integers");
                cfg.vision.deepstack_visual_indexes.push_back(idx.get<int64_t>());
            }
        }
        XS_CHECK(cfg.vision.hidden_size % cfg.vision.num_attention_heads == 0,
                 vw, ": hidden_size must be divisible by num_attention_heads");
        XS_CHECK(cfg.vision.image_size % (cfg.vision.patch_size * cfg.vision.scale_factor) == 0,
                 vw, ": image_size must be divisible by patch_size * scale_factor");
        XS_CHECK(cfg.vision.out_hidden_size % 4 == 0, vw, ": out_hidden_size must be divisible by 4");
    }

    XS_CHECK(root.contains("text_config") && root.at("text_config").is_object(),
             "granite_docling: config.json missing text_config");
    {
        const auto& tc = root.at("text_config");
        const std::string tw = "config.json text_config";
        cfg.text.vocab_size = cfg::get_int(tc, "vocab_size", tw);
        cfg.text.hidden_size = cfg::get_int(tc, "hidden_size", tw);
        cfg.text.intermediate_size = cfg::get_int(tc, "intermediate_size", tw);
        cfg.text.num_hidden_layers = cfg::get_int(tc, "num_hidden_layers", tw);
        cfg.text.num_attention_heads = cfg::get_int(tc, "num_attention_heads", tw);
        cfg.text.num_key_value_heads = cfg::get_int_or(tc, "num_key_value_heads", cfg.text.num_attention_heads, tw);
        cfg.text.max_position_embeddings = cfg::get_int_or(tc, "max_position_embeddings", 131072, tw);
        cfg.text.rms_norm_eps = get_float_or(tc, "rms_norm_eps", 1e-5, tw);
        cfg.text.embedding_multiplier = get_float_or(tc, "embedding_multiplier", 1.0, tw);
        cfg.text.attention_multiplier = get_float_or(tc, "attention_multiplier",
                                                     1.0 / std::sqrt(static_cast<double>(cfg.text.head_dim())), tw);
        cfg.text.residual_multiplier = get_float_or(tc, "residual_multiplier", 1.0, tw);
        cfg.text.logits_scaling = get_float_or(tc, "logits_scaling", 1.0, tw);
        cfg.text.attention_bias = cfg::get_bool_or(tc, "attention_bias", false, tw);
        cfg.text.mlp_bias = cfg::get_bool_or(tc, "mlp_bias", false, tw);
        cfg.text.tie_word_embeddings = cfg::get_bool_or(tc, "tie_word_embeddings", cfg.tie_word_embeddings, tw);
        cfg.text.bos_token_id = static_cast<int32_t>(cfg::get_int_or(tc, "bos_token_id", 100257, tw));
        cfg.text.eos_token_id = static_cast<int32_t>(cfg::get_int_or(tc, "eos_token_id", 100257, tw));
        cfg.text.pad_token_id = static_cast<int32_t>(cfg::get_int_or(tc, "pad_token_id", 100256, tw));
        if (tc.contains("rope_parameters") && tc.at("rope_parameters").is_object()) {
            const auto& rp = tc.at("rope_parameters");
            cfg.text.rope_theta = get_float_or(rp, "rope_theta", 10000000.0, tw + " rope_parameters");
            const std::string rope_type = rp.value("rope_type", "default");
            XS_CHECK(rope_type == "default", tw, ": unsupported rope_type '", rope_type, "'");
        } else {
            cfg.text.rope_theta = get_float_or(tc, "rope_theta", 10000000.0, tw);
        }
        XS_CHECK(!cfg.text.attention_bias && !cfg.text.mlp_bias, tw, ": biased attention/mlp not supported");
        XS_CHECK(cfg.text.hidden_size % cfg.text.num_attention_heads == 0,
                 tw, ": hidden_size must be divisible by num_attention_heads");
    }

    return cfg;
}

ProcessorConfig read_processor_config(const std::filesystem::path& dir, const VisionConfig& vision) {
    ProcessorConfig p;
    p.tile_height = vision.image_size;
    p.tile_width = vision.image_size;
    p.image_seq_len = vision.tokens_per_tile();

    const std::filesystem::path path = dir / "processor_config.json";
    if (!std::filesystem::exists(path)) return p;
    const nlohmann::json root = cfg::read_json(path);
    const std::string where = "processor_config.json";
    p.image_seq_len = cfg::get_int_or(root, "image_seq_len", p.image_seq_len, where);
    if (!root.contains("image_processor") || !root.at("image_processor").is_object()) return p;

    const auto& ip = root.at("image_processor");
    const std::string iw = "processor_config.json image_processor";
    p.crop_to_patches = cfg::get_bool_or(ip, "crop_to_patches", p.crop_to_patches, iw);
    p.min_patches = cfg::get_int_or(ip, "min_patches", p.min_patches, iw);
    p.max_patches = cfg::get_int_or(ip, "max_patches", p.max_patches, iw);
    p.max_tiles_per_side = cfg::get_int_or(ip, "max_tiles_per_side", p.max_tiles_per_side, iw);
    p.dense_max_patches = cfg::get_int_or(ip, "dense_max_patches", p.dense_max_patches, iw);
    p.dense_max_scale = get_float_or(ip, "dense_max_scale", p.dense_max_scale, iw);
    p.dense_min_aspect = get_float_or(ip, "dense_min_aspect", p.dense_min_aspect, iw);
    p.dense_max_aspect = get_float_or(ip, "dense_max_aspect", p.dense_max_aspect, iw);
    p.rescale_factor = static_cast<float>(get_float_or(ip, "rescale_factor", p.rescale_factor, iw));
    if (ip.contains("size") && ip.at("size").is_object()) {
        p.tile_height = cfg::get_int_or(ip.at("size"), "height", p.tile_height, iw + " size");
        p.tile_width = cfg::get_int_or(ip.at("size"), "width", p.tile_width, iw + " size");
    }
    read_rgb_triple(ip, "image_mean", p.image_mean, iw);
    read_rgb_triple(ip, "image_std", p.image_std, iw);
    return p;
}

MarkerTokens read_marker_tokens(const std::filesystem::path& dir, int32_t image_token_id) {
    MarkerTokens m;
    m.image_token_id = image_token_id;
    for (auto& row : m.row_col) row.fill(-1);

    const std::filesystem::path path = dir / "tokenizer.json";
    XS_CHECK(std::filesystem::exists(path), "granite_docling: missing ", path.string());
    const nlohmann::json root = cfg::read_json(path);

    std::unordered_map<std::string, int32_t> added;
    if (root.contains("added_tokens") && root.at("added_tokens").is_array()) {
        for (const auto& t : root.at("added_tokens")) {
            if (t.is_object() && t.contains("content") && t.contains("id") && t.at("content").is_string() &&
                t.at("id").is_number_integer()) {
                added.emplace(t.at("content").get<std::string>(), t.at("id").get<int32_t>());
            }
        }
    }
    const auto require_added = [&](const std::string& name) -> int32_t {
        const auto it = added.find(name);
        XS_CHECK(it != added.end(), "granite_docling: tokenizer.json missing added token '", name, "'");
        return it->second;
    };
    m.fake_image_token_id = require_added("<fake_token_around_image>");
    m.global_img_token_id = require_added("<global-img>");
    if (const auto it = added.find("<image>"); it != added.end()) {
        XS_CHECK(it->second == m.image_token_id, "granite_docling: <image> id ", it->second,
                 " differs from config image_token_id ", m.image_token_id);
    }
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; ++c) {
            const std::string tag = "<row_" + std::to_string(r + 1) + "_col_" + std::to_string(c + 1) + ">";
            m.row_col[static_cast<size_t>(r)][static_cast<size_t>(c)] = require_added(tag);
        }
    }
    if (root.contains("model") && root.at("model").is_object() && root.at("model").contains("vocab") &&
        root.at("model").at("vocab").is_object()) {
        const auto& vocab = root.at("model").at("vocab");
        // ByteLevel BPE encodes '\n' as U+010A ("\xc4\x8a") and "\n\n" as "\xc4\x8a\xc4\x8a".
        const std::string nl_bpe = "\xc4\x8a";
        const std::string nl2_bpe = "\xc4\x8a\xc4\x8a";
        if (vocab.contains(nl_bpe) && vocab.at(nl_bpe).is_number_integer()) {
            m.newline_token_id = vocab.at(nl_bpe).get<int32_t>();
        } else if (vocab.contains("\n") && vocab.at("\n").is_number_integer()) {
            m.newline_token_id = vocab.at("\n").get<int32_t>();
        }
        if (vocab.contains(nl2_bpe) && vocab.at(nl2_bpe).is_number_integer()) {
            m.double_newline_token_id = vocab.at(nl2_bpe).get<int32_t>();
        } else if (vocab.contains("\n\n") && vocab.at("\n\n").is_number_integer()) {
            m.double_newline_token_id = vocab.at("\n\n").get<int32_t>();
        }
    }
    XS_CHECK(m.newline_token_id >= 0, "granite_docling: tokenizer.json missing newline token");
    return m;
}

std::pair<int64_t, int64_t> optimal_tiled_canvas(int64_t orig_h, int64_t orig_w, int64_t tile_h, int64_t tile_w,
                                                 int64_t min_tiles, int64_t max_tiles, int64_t max_side) {
    XS_CHECK(orig_h > 0 && orig_w > 0, "granite_docling: image dimensions must be positive");
    const int64_t side_limit = std::min(max_tiles, max_side);
    std::vector<std::pair<int64_t, int64_t>> candidates;
    for (int64_t w = 1; w <= side_limit; ++w) {
        for (int64_t h = 1; h <= side_limit; ++h) {
            const int64_t n = w * h;
            if (n >= min_tiles && n <= max_tiles) candidates.emplace_back(w, h);
        }
    }
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const auto& a, const auto& b) { return a.first * a.second < b.first * b.second; });

    const double aspect = static_cast<double>(orig_w) / static_cast<double>(orig_h);
    const double area = static_cast<double>(orig_w) * static_cast<double>(orig_h);
    double best_diff = std::numeric_limits<double>::infinity();
    std::pair<int64_t, int64_t> best{1, 1};

    for (const auto& grid : candidates) {
        const double grid_aspect = static_cast<double>(grid.first) / static_cast<double>(grid.second);
        const double diff = std::fabs(aspect - grid_aspect);
        if (diff < best_diff) {
            best_diff = diff;
            best = grid;
        } else if (diff == best_diff) {
            if (area > 0.5 * static_cast<double>(tile_h) * static_cast<double>(tile_w) *
                           static_cast<double>(grid.first) * static_cast<double>(grid.second)) {
                best = grid;
            }
        }
    }
    return best;  // {num_columns, num_rows}
}

std::pair<int64_t, int64_t> page_tile_grid(int64_t orig_h, int64_t orig_w, const ProcessorConfig& p) {
    if (!p.crop_to_patches || p.max_patches <= 1) return {1, 1};
    int64_t max_tiles = p.max_patches;
    if (p.dense_max_patches > 0 && (p.dense_max_scale > 0.0 || p.dense_min_aspect > 0.0) && orig_h > 0 && orig_w > 0) {
        const double aspect = static_cast<double>(orig_w) / static_cast<double>(orig_h);
        bool dense = true;
        if (p.dense_min_aspect > 0.0 && !(aspect > p.dense_min_aspect)) dense = false;
        if (p.dense_max_aspect > 0.0 && aspect > p.dense_max_aspect) dense = false;
        if (dense && p.dense_max_scale > 0.0) {
            const auto [cols, rows] = optimal_tiled_canvas(orig_h, orig_w, p.tile_height, p.tile_width, p.min_patches,
                                                           p.max_patches, p.max_tiles_per_side);
            (void)rows;
            if (!(static_cast<double>(cols * p.tile_width) / static_cast<double>(orig_w) < p.dense_max_scale)) {
                dense = false;
            }
        }
        if (dense) max_tiles = p.dense_max_patches;
    }
    if (max_tiles <= 1) return {1, 1};
    const auto [cols, rows] = optimal_tiled_canvas(orig_h, orig_w, p.tile_height, p.tile_width,
                                                   std::min(p.min_patches, max_tiles), max_tiles, p.max_tiles_per_side);
    return {rows, cols};
}

HostTensor sinusoidal_2d_pos_embed(int64_t grid_size, int64_t embed_dim) {
    XS_CHECK(embed_dim % 4 == 0, "granite_docling: pos_embed dim must be divisible by 4");
    const int64_t pos_dim = embed_dim / 4;
    std::vector<double> omega(static_cast<size_t>(pos_dim));
    for (int64_t i = 0; i < pos_dim; ++i) {
        omega[static_cast<size_t>(i)] =
            1.0 / std::pow(10000.0, static_cast<double>(i) / static_cast<double>(pos_dim));
    }
    HostTensor out(DType::F32, {grid_size * grid_size, embed_dim});
    float* dst = out.data<float>();
    // GraniteDoclingPositionEmbedding.build rolls [sin_h | cos_h | sin_w | cos_w] by embed_dim/2
    // -> [sin_w | cos_w | sin_h | cos_h], in row-major (h, w) order.
    for (int64_t h = 0; h < grid_size; ++h) {
        for (int64_t w = 0; w < grid_size; ++w) {
            float* row = dst + (h * grid_size + w) * embed_dim;
            for (int64_t i = 0; i < pos_dim; ++i) {
                const double aw = static_cast<double>(w) * omega[static_cast<size_t>(i)];
                const double ah = static_cast<double>(h) * omega[static_cast<size_t>(i)];
                row[i] = static_cast<float>(std::sin(aw));
                row[pos_dim + i] = static_cast<float>(std::cos(aw));
                row[2 * pos_dim + i] = static_cast<float>(std::sin(ah));
                row[3 * pos_dim + i] = static_cast<float>(std::cos(ah));
            }
        }
    }
    return out;
}

std::string doclang_to_markdown(std::string_view doclang) {
    std::string out;
    out.reserve(doclang.size());

    // Inline state stack for nested <inline class="code|formula"> so </inline> emits the matching delimiter.
    std::vector<std::string> inline_close_stack;
    bool in_code_block = false;
    bool in_formula_block = false;
    bool in_caption = false;
    bool in_description = false;
    bool in_skip_tag = false;
    std::string skip_end_tag;

    const auto ensure_newlines = [&](int count) {
        if (out.empty()) return;
        int trailing = 0;
        for (size_t k = out.size(); k > 0 && out[k - 1] == '\n'; --k) ++trailing;
        while (trailing < count) {
            out.push_back('\n');
            ++trailing;
        }
    };

    for (size_t i = 0; i < doclang.size();) {
        if (in_skip_tag) {
            const size_t pos = doclang.find(skip_end_tag, i);
            if (pos == std::string_view::npos) break;
            i = pos + skip_end_tag.size();
            in_skip_tag = false;
            continue;
        }
        if (doclang[i] == '<') {
            const size_t close = doclang.find('>', i + 1);
            if (close != std::string_view::npos) {
                const std::string_view tag = doclang.substr(i + 1, close - i - 1);

                // Location / wrapper tags to strip silently.
                if (tag.rfind("location ", 0) == 0 || tag.rfind("loc_", 0) == 0 ||
                    tag == "doclang" || tag.rfind("doclang ", 0) == 0 || tag == "/doclang" ||
                    tag == "document" || tag == "/document" ||
                    tag == "floating_group" || tag.rfind("floating_group ", 0) == 0 || tag == "/floating_group" ||
                    tag == "group" || tag.rfind("group ", 0) == 0 || tag == "/group" ||
                    tag == "content" || tag == "/content" ||
                    tag == "picture" || tag.rfind("picture ", 0) == 0 || tag == "/picture" ||
                    tag == "table" || tag.rfind("table ", 0) == 0 || tag == "/table" ||
                    tag == "list" || tag.rfind("list ", 0) == 0 || tag == "/list" ||
                    tag == "ordered_list" || tag == "/ordered_list" ||
                    tag == "unordered_list" || tag == "/unordered_list" ||
                    tag == "form" || tag == "/form" || tag == "form_item" || tag == "/form_item" ||
                    tag == "field_region" || tag == "/field_region" || tag == "field_item" || tag == "/field_item" ||
                    tag == "handwriting" || tag == "/handwriting") {
                    i = close + 1;
                    continue;
                }
                // Metadata-only blocks skipped from plain Markdown.
                if (tag == "classification" || tag == "facets" || tag == "head" || tag == "index") {
                    in_skip_tag = true;
                    skip_end_tag = "</" + std::string(tag) + ">";
                    i = close + 1;
                    continue;
                }
                // OTSL tables: find matching </otsl> and convert whole table.
                if (tag == "otsl") {
                    const size_t end = doclang.find("</otsl>", close + 1);
                    const std::string_view body =
                        end == std::string_view::npos ? doclang.substr(close + 1)
                                                      : doclang.substr(close + 1, end - (close + 1));
                    const std::string md_table = otsl_to_markdown(body);
                    if (!md_table.empty()) {
                        ensure_newlines(2);
                        out += md_table;
                        ensure_newlines(2);
                    }
                    i = end == std::string_view::npos ? doclang.size() : end + 7;
                    continue;
                }
                if (tag == "br/" || tag == "br") {
                    out += "\n";
                    i = close + 1;
                    continue;
                }
                // Headings: <heading level="N">, <title>, <section_header_level_N>, <form_heading level="N">
                if (tag == "title") {
                    ensure_newlines(2);
                    out += "# ";
                    i = close + 1;
                    continue;
                }
                if (tag == "/title" || tag == "/heading" || tag == "/form_heading" || tag == "/field_heading" ||
                    tag.rfind("/section_header", 0) == 0) {
                    ensure_newlines(2);
                    i = close + 1;
                    continue;
                }
                if (tag.rfind("heading ", 0) == 0 || tag.rfind("form_heading ", 0) == 0 ||
                    tag.rfind("field_heading ", 0) == 0 || tag.rfind("section_header_level_", 0) == 0) {
                    int level = 2;
                    for (char c : tag) {
                        if (c >= '1' && c <= '6') {
                            level = c - '0';
                            break;
                        }
                    }
                    ensure_newlines(2);
                    out.append(static_cast<size_t>(level), '#');
                    out.push_back(' ');
                    i = close + 1;
                    continue;
                }
                // Paragraphs / text / footnotes / page headers & footers
                if (tag == "text" || tag == "paragraph" || tag == "form_text" || tag == "footnote" ||
                    tag == "page_header" || tag == "page_footer") {
                    ensure_newlines(2);
                    i = close + 1;
                    continue;
                }
                if (tag == "/text" || tag == "/paragraph" || tag == "/form_text" || tag == "/footnote" ||
                    tag == "/page_header" || tag == "/page_footer") {
                    ensure_newlines(2);
                    i = close + 1;
                    continue;
                }
                // Lists
                if (tag == "list_item" || tag == "item") {
                    ensure_newlines(1);
                    out += "- ";
                    i = close + 1;
                    continue;
                }
                if (tag == "/list_item" || tag == "/item") {
                    ensure_newlines(1);
                    i = close + 1;
                    continue;
                }
                // Formulas
                if (tag == "formula") {
                    ensure_newlines(2);
                    out += "$$\n";
                    in_formula_block = true;
                    i = close + 1;
                    continue;
                }
                if (tag == "/formula") {
                    if (in_formula_block) {
                        if (!out.empty() && out.back() != '\n') out.push_back('\n');
                        out += "$$";
                        in_formula_block = false;
                    }
                    ensure_newlines(2);
                    i = close + 1;
                    continue;
                }
                // Code blocks
                if (tag == "code" || tag.rfind("code ", 0) == 0) {
                    std::string lang;
                    const size_t q1 = tag.find('"');
                    if (q1 != std::string_view::npos) {
                        const size_t q2 = tag.find('"', q1 + 1);
                        if (q2 != std::string_view::npos) lang = std::string(tag.substr(q1 + 1, q2 - q1 - 1));
                    }
                    ensure_newlines(2);
                    out += "```" + lang + "\n";
                    in_code_block = true;
                    i = close + 1;
                    continue;
                }
                if (tag == "/code") {
                    if (in_code_block) {
                        if (!out.empty() && out.back() != '\n') out.push_back('\n');
                        out += "```";
                        in_code_block = false;
                    }
                    ensure_newlines(2);
                    i = close + 1;
                    continue;
                }
                // Captions & picture descriptions
                if (tag == "caption") {
                    ensure_newlines(2);
                    out += "*";
                    in_caption = true;
                    i = close + 1;
                    continue;
                }
                if (tag == "/caption") {
                    if (in_caption) {
                        out += "*";
                        in_caption = false;
                    }
                    ensure_newlines(2);
                    i = close + 1;
                    continue;
                }
                if (tag == "description") {
                    ensure_newlines(2);
                    out += "> ";
                    in_description = true;
                    i = close + 1;
                    continue;
                }
                if (tag == "/description") {
                    in_description = false;
                    ensure_newlines(2);
                    i = close + 1;
                    continue;
                }
                // Inline formatting
                if (tag == "bold" || tag == "/bold") {
                    out += "**";
                    i = close + 1;
                    continue;
                }
                if (tag == "italic" || tag == "/italic") {
                    out += "*";
                    i = close + 1;
                    continue;
                }
                if (tag == "strikethrough" || tag == "/strikethrough") {
                    out += "~~";
                    i = close + 1;
                    continue;
                }
                if (tag == "inline class=\"code\"") {
                    out += "`";
                    inline_close_stack.push_back("`");
                    i = close + 1;
                    continue;
                }
                if (tag == "inline class=\"formula\"") {
                    out += "$";
                    inline_close_stack.push_back("$");
                    i = close + 1;
                    continue;
                }
                if (tag == "inline" || tag.rfind("inline ", 0) == 0) {
                    inline_close_stack.push_back("");
                    i = close + 1;
                    continue;
                }
                if (tag == "/inline") {
                    if (!inline_close_stack.empty()) {
                        out += inline_close_stack.back();
                        inline_close_stack.pop_back();
                    }
                    i = close + 1;
                    continue;
                }
                if (tag == "checkbox selected=\"true\"" || tag == "checkbox class=\"selected\"/") {
                    out += "[x] ";
                    i = close + 1;
                    continue;
                }
                if (tag == "checkbox selected=\"false\"" || tag == "checkbox class=\"unselected\"/") {
                    out += "[ ] ";
                    i = close + 1;
                    continue;
                }
                // Strip any other DocLang XML-like tag (<tag...> or </tag>) while preserving math inequalities.
                if (!in_code_block && !in_formula_block && !tag.empty() &&
                    (std::isalpha(static_cast<unsigned char>(tag[0])) || tag[0] == '/')) {
                    i = close + 1;
                    continue;
                }
            }
        }
        out.push_back(doclang[i++]);
    }

    // Collapse runs of >2 newlines and trim outer whitespace.
    std::string collapsed;
    collapsed.reserve(out.size());
    int nl = 0;
    for (char c : out) {
        if (c == '\n') {
            if (++nl <= 2) collapsed.push_back(c);
        } else {
            nl = 0;
            collapsed.push_back(c);
        }
    }
    return trim_copy(collapsed);
}

}  // namespace xs::granite_docling
