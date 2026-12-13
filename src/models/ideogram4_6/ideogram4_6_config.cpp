#include "models/ideogram4_6/ideogram4_6.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "models/config_util.h"
#include "util/error.h"

namespace xs::ideogram4_6 {
namespace {

double get_float_or(const nlohmann::json& j, const char* key, double fallback, const std::string& where) {
    return j.contains(key) && !j.at(key).is_null() ? cfg::get_float(j, key, where) : fallback;
}

}  // namespace

const std::array<float, 128> kLatentShift = {
    0.01984364f,  0.10149707f,  0.29689495f,  0.27188619f,  -0.21445648f, -0.15979549f, 0.05021099f,  -0.15083604f,
    -0.15360136f, -0.20131799f, 0.01922352f,  0.0622626f,   0.10140969f,  -0.06739428f, 0.3758261f,   -0.233712f,
    0.35164491f,  -0.02590912f, -0.0271935f,  -0.10833897f, -0.1476848f,  -0.01130957f, -0.2298372f,  0.23526423f,
    -0.10893522f, 0.11957631f,  0.04047799f,  0.3134589f,   -0.17225064f, -0.18646109f, -0.34691978f, -0.03571246f,
    0.02583857f,  0.10190072f,  0.28402294f,  0.26952152f,  -0.21634675f, -0.17938656f, 0.04358909f,  -0.15007621f,
    -0.1548502f,  -0.18971131f, 0.02710861f,  0.05609494f,  0.10697846f,  -0.06854968f, 0.38167698f,  -0.24269937f,
    0.35705471f,  -0.03063305f, -0.02946109f, -0.11244286f, -0.14336038f, -0.01362137f, -0.21863696f, 0.23228983f,
    -0.11739769f, 0.11693044f,  0.02563311f,  0.31356594f,  -0.17420591f, -0.19006285f, -0.34905377f, -0.04025005f,
    0.01924137f,  0.07652984f,  0.2995608f,   0.2628057f,   -0.22011674f, -0.12715361f, 0.04879879f,  -0.14075719f,
    -0.15935895f, -0.2123584f,  0.01974813f,  0.05523547f,  0.10011992f,  -0.06428964f, 0.37781868f,  -0.21491644f,
    0.34254215f,  -0.03153528f, -0.0310082f,  -0.10761415f, -0.14730405f, -0.02475182f, -0.2285588f,  0.2515081f,
    -0.10445128f, 0.12446f,     0.07062869f,  0.30880162f,  -0.18016875f, -0.18869164f, -0.34533499f, -0.0129177f,
    0.02578168f,  0.07993659f,  0.28642181f,  0.26038408f,  -0.22459419f, -0.14820155f, 0.04059549f,  -0.14043529f,
    -0.16111187f, -0.2020305f,  0.02602069f,  0.04852717f,  0.10432153f,  -0.06309942f, 0.38402443f,  -0.22397003f,
    0.34814481f,  -0.03774432f, -0.03381438f, -0.11245691f, -0.14128767f, -0.02853208f, -0.21752016f, 0.24872463f,
    -0.11399775f, 0.1222687f,   0.05620835f,  0.309178f,    -0.18065738f, -0.19401479f, -0.34495114f, -0.01760592f,
};

const std::array<float, 128> kLatentScale = {
    1.63933691f, 1.70204478f, 1.73642566f, 1.90004803f, 1.6675316f,  1.69059584f, 1.56853198f, 1.62314944f,
    1.89106626f, 1.58086668f, 1.60822129f, 1.60962993f, 1.63322129f, 1.56074359f, 1.73419528f, 1.7919265f,
    1.64040632f, 1.66802808f, 1.60390303f, 1.75480492f, 1.63187587f, 1.64334594f, 1.61722884f, 1.60146046f,
    1.63459219f, 1.55291476f, 1.68771497f, 1.68415657f, 1.78966054f, 1.66631641f, 1.65626686f, 1.65976433f,
    1.63487607f, 1.69513249f, 1.72933756f, 1.91310663f, 1.67035057f, 1.72286863f, 1.56719251f, 1.61934825f,
    1.88628859f, 1.56911539f, 1.59455129f, 1.60829869f, 1.62470611f, 1.56052853f, 1.73677003f, 1.77563606f,
    1.63732541f, 1.66370527f, 1.59508952f, 1.75153949f, 1.63029275f, 1.64517667f, 1.61659342f, 1.59722044f,
    1.64103121f, 1.5408531f,  1.68610394f, 1.67772755f, 1.78998563f, 1.66621713f, 1.65458955f, 1.66041308f,
    1.64710857f, 1.68163503f, 1.74000294f, 1.92784786f, 1.67411194f, 1.67395548f, 1.57406532f, 1.62199356f,
    1.87618195f, 1.5584375f,  1.57438785f, 1.61711053f, 1.63094305f, 1.55644029f, 1.73124302f, 1.80666627f,
    1.6463621f,  1.65932006f, 1.60816188f, 1.75682671f, 1.64695873f, 1.63121722f, 1.61380832f, 1.60478651f,
    1.63396035f, 1.53505068f, 1.65534289f, 1.67132281f, 1.80317197f, 1.6767314f,  1.65700938f, 1.68426259f,
    1.65339716f, 1.67540638f, 1.73298504f, 1.94067348f, 1.67893609f, 1.70635117f, 1.5730906f,  1.61928553f,
    1.87148809f, 1.56244866f, 1.56697152f, 1.61584394f, 1.62759496f, 1.55480378f, 1.73484107f, 1.79055143f,
    1.64688773f, 1.66121492f, 1.60135887f, 1.75254572f, 1.64798332f, 1.62989921f, 1.61381592f, 1.60792883f,
    1.63939668f, 1.53075757f, 1.65371318f, 1.66801185f, 1.80029087f, 1.67591476f, 1.65655173f, 1.68533454f,
};

Config parse_config(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    const auto idx = cfg::read_json(dir / "model_index.json");
    const std::string cls = cfg::get_string(idx, "_class_name", "model_index.json");
    XS_CHECK(cls == "Ideogram46Pipeline", "ideogram4_6: expected Ideogram46Pipeline, got '", cls, "'");

    Config c;

    // Text encoder (Qwen3-VL 8B, NF4).
    const fs::path text_cfg_path = dir / "text_encoder" / "config.json";
    const auto text_root = cfg::read_json(text_cfg_path);
    const auto& text_json = text_root.contains("text_config") ? text_root.at("text_config") : text_root;
    c.text = qwen3::parse_config(text_json, "text_encoder/config.json");
    XS_CHECK(c.text.num_layers > kTextTapLayers.back(), "ideogram4_6: text encoder has ", c.text.num_layers,
             " layers, need at least ", kTextTapLayers.back() + 1);

    // Transformer (Ideogram46Transformer2DModel).
    const auto dit_json = cfg::read_json(dir / "transformer" / "config.json");
    const std::string dit_where = "transformer/config.json";
    c.dit.num_heads = cfg::get_int_or(dit_json, "num_attention_heads", 18, dit_where);
    c.dit.head_dim = cfg::get_int_or(dit_json, "attention_head_dim", 256, dit_where);
    c.dit.emb_dim = c.dit.num_heads * c.dit.head_dim;
    c.dit.num_layers = cfg::get_int_or(dit_json, "num_layers", 34, dit_where);
    c.dit.intermediate_size = cfg::get_int_or(dit_json, "intermediate_size", 12288, dit_where);
    c.dit.adaln_dim = cfg::get_int_or(dit_json, "adaln_dim", 512, dit_where);
    c.dit.in_channels = cfg::get_int_or(dit_json, "in_channels", 128, dit_where);
    c.dit.ref_in_channels = cfg::get_int_or(dit_json, "ref_in_channels", 512, dit_where);
    c.dit.llm_features_dim = cfg::get_int_or(dit_json, "llm_features_dim", 53248, dit_where);
    c.dit.rope_theta = get_float_or(dit_json, "rope_theta", 5000000.0, dit_where);
    c.dit.norm_eps = get_float_or(dit_json, "norm_eps", 1e-5, dit_where);
    if (dit_json.contains("mrope_section")) {
        const std::vector<int32_t> sec = cfg::get_int_list(dit_json, "mrope_section", dit_where);
        XS_CHECK(sec.size() == 3, dit_where, ": mrope_section must have 3 entries");
        c.dit.mrope_section = {sec[0], sec[1], sec[2]};
    }
    XS_CHECK(c.dit.llm_features_dim == c.text.hidden_size * static_cast<int64_t>(kTextTapLayers.size()),
             "ideogram4_6: llm_features_dim ", c.dit.llm_features_dim, " != text hidden_size ", c.text.hidden_size,
             " * ", kTextTapLayers.size());

    // VAE (AutoencoderKLFlux2).
    const auto vae_json = cfg::read_json(dir / "vae" / "config.json");
    const std::string vae_where = "vae/config.json";
    c.vae.in_channels = cfg::get_int_or(vae_json, "in_channels", 3, vae_where);
    c.vae.out_channels = cfg::get_int_or(vae_json, "out_channels", 3, vae_where);
    c.vae.z_channels = cfg::get_int_or(vae_json, "latent_channels", 32, vae_where);
    c.vae.num_res_blocks = cfg::get_int_or(vae_json, "layers_per_block", 2, vae_where);
    c.vae.norm_num_groups = cfg::get_int_or(vae_json, "norm_num_groups", 32, vae_where);
    if (vae_json.contains("block_out_channels")) {
        const std::vector<int32_t> chs = cfg::get_int_list(vae_json, "block_out_channels", vae_where);
        XS_CHECK(!chs.empty() && chs[0] > 0, vae_where, ": invalid block_out_channels");
        c.vae.ch = chs[0];
        c.vae.ch_mult.clear();
        for (int32_t v : chs) {
            XS_CHECK(v % c.vae.ch == 0, vae_where, ": block_out_channels entry ", v, " not a multiple of ", c.vae.ch);
            c.vae.ch_mult.push_back(v / c.vae.ch);
        }
    }
    c.vae.scale = int64_t{1} << (c.vae.levels() - 1);

    // Scheduler config (optional overrides).
    if (fs::exists(dir / "scheduler" / "scheduler_config.json")) {
        const auto sched = cfg::read_json(dir / "scheduler" / "scheduler_config.json");
        const std::string sw = "scheduler/scheduler_config.json";
        c.scheduler.default_steps = static_cast<int>(cfg::get_int_or(sched, "num_inference_steps", 12, sw));
        c.scheduler.mu = get_float_or(sched, "mu", 1.25, sw);
        c.scheduler.std = get_float_or(sched, "std", 2.25, sw);
        c.scheduler.alpha = get_float_or(sched, "alpha", 0.25, sw);
        c.scheduler.logsnr_min = get_float_or(sched, "logsnr_min", -15.0, sw);
        c.scheduler.logsnr_max = get_float_or(sched, "logsnr_max", 18.0, sw);
    }

    return c;
}

std::string prompt_template(std::string_view prompt, bool has_references) {
    std::string s = "<|im_start|>user\n";
    s += prompt;
    s += "<|im_end|>\n";
    if (!has_references) s += "<|im_start|>assistant\n";
    return s;
}

double ndtri(double p) {
    if (p <= 0.0) return -std::numeric_limits<double>::infinity();
    if (p >= 1.0) return std::numeric_limits<double>::infinity();
    // Acklam's rational approximation to the inverse normal CDF.
    static constexpr double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                                   1.383577518672690e+02,  -3.066479806614716e+01, 2.506628277459239e+00};
    static constexpr double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                                   6.680131188771972e+01, -1.328068155288572e+01};
    static constexpr double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                                   -2.549732539343734e+00, 4.374664141464968e+00,  2.938163982698783e+00};
    static constexpr double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                                   3.754408661907416e+00};
    constexpr double p_low = 0.02425;
    constexpr double p_high = 1.0 - p_low;
    double x = 0.0;
    if (p < p_low) {
        const double q = std::sqrt(-2.0 * std::log(p));
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    } else if (p <= p_high) {
        const double q = p - 0.5;
        const double r = q * q;
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    } else {
        const double q = std::sqrt(-2.0 * std::log(1.0 - p));
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    // One Halley refinement step for full float64 precision.
    const double e = 0.5 * std::erfc(-x / std::sqrt(2.0)) - p;
    const double u = e * std::sqrt(2.0 * 3.14159265358979323846) * std::exp(0.5 * x * x);
    return x - u / (1.0 + 0.5 * x * u);
}

std::vector<float> logit_normal_sigmas(int64_t width, int64_t height, int steps, const SchedulerConfig& cfg) {
    XS_CHECK(steps >= 1, "ideogram4_6: steps must be >= 1");
    const double mean = cfg.mu + cfg.alpha * std::log(static_cast<double>(width * height) / (512.0 * 512.0));
    const double t_min = 1.0 / (1.0 + std::exp(0.5 * cfg.logsnr_max));
    const double t_max = 1.0 / (1.0 + std::exp(0.5 * cfg.logsnr_min));
    std::vector<float> out(static_cast<size_t>(steps + 1));
    // Pipeline integrates i = steps-1 down to 0: step_intervals = linspace(0, 1, steps+1),
    // t_val = schedule(u[i+1]), s_val = schedule(u[i]), delta = s_val - t_val (> 0).
    // So sigmas[k] = schedule(u[steps - k]) ascends from t_min to t_max.
    for (int k = 0; k <= steps; ++k) {
        const double u = static_cast<double>(steps - k) / static_cast<double>(steps);
        double t_val = 0.0;
        if (u <= 0.0) {
            t_val = t_max;
        } else if (u >= 1.0) {
            t_val = t_min;
        } else {
            const double y = mean + cfg.std * ndtri(u);
            const double expit = 1.0 / (1.0 + std::exp(-y));
            t_val = std::clamp(1.0 - expit, t_min, t_max);
        }
        out[static_cast<size_t>(k)] = static_cast<float>(t_val);
    }
    return out;
}

std::pair<int64_t, int64_t> snap_reference_size(int64_t width, int64_t height) {
    XS_CHECK(width > 0 && height > 0, "ideogram4_6: reference image size must be positive");
    const int64_t step = kAeScaleFactor * kRefPatchSize;  // 32
    const double scale =
        std::min(1.0, std::sqrt(static_cast<double>(kMaxImagePixels) / static_cast<double>(width * height)));
    const int64_t nw = std::max(step, static_cast<int64_t>(width * scale) / step * step);
    const int64_t nh = std::max(step, static_cast<int64_t>(height * scale) / step * step);
    return {nw, nh};
}

std::vector<std::pair<int64_t, int64_t>> check_reference_sizes(std::span<const image::Image> refs) {
    const int64_t step = kAeScaleFactor * kRefPatchSize;  // 32
    std::vector<std::pair<int64_t, int64_t>> sizes;
    sizes.reserve(refs.size());
    int64_t total_tokens = 0;
    for (size_t i = 0; i < refs.size(); ++i) {
        const auto [w, h] = snap_reference_size(refs[i].width, refs[i].height);
        const int64_t lo = std::min(w, h), hi = std::max(w, h);
        XS_CHECK(lo >= kMinImageSide && hi <= kMaxImageSide && w * h <= kMaxImagePixels &&
                     static_cast<double>(hi) <= static_cast<double>(kMaxAspectRatio) * static_cast<double>(lo),
                 "ideogram4_6: reference image ", i, " (", refs[i].width, "x", refs[i].height, " -> ", w, "x", h,
                 ") is outside supported dimensions (256..8192, <=4096^2 pixels, <=6:1 aspect)");
        total_tokens += (w / step) * (h / step);
        sizes.push_back({w, h});
    }
    XS_CHECK(total_tokens <= kMaxRefTokens, "ideogram4_6: reference images need ", total_tokens,
             " tokens, exceeding max ", kMaxRefTokens);
    return sizes;
}

HostTensor build_position_ids(int64_t text_rows, std::span<const std::pair<int64_t, int64_t>> ref_grids,
                              int64_t grid_h, int64_t grid_w) {
    int64_t ref_rows = 0;
    for (const auto& [gh, gw] : ref_grids) ref_rows += gh * gw;
    const int64_t img_rows = grid_h * grid_w;
    const int64_t total = text_rows + ref_rows + img_rows;
    HostTensor pos(DType::I32, {total, 3});
    int32_t* p = pos.data<int32_t>();
    int64_t row = 0;

    // Text tokens: (i, i, i).
    for (int64_t i = 0; i < text_rows; ++i, ++row) {
        const auto v = static_cast<int32_t>(i);
        p[row * 3 + 0] = v;
        p[row * 3 + 1] = v;
        p[row * 3 + 2] = v;
    }

    // Reference tokens: offset blocks shifted so min == text_rows.
    if (!ref_grids.empty()) {
        const int64_t ref_start_row = row;
        int64_t next_start = 0;
        int32_t min_val = std::numeric_limits<int32_t>::max();
        for (const auto& [gh, gw] : ref_grids) {
            const int64_t offset = next_start + 1;
            for (int64_t h = 0; h < gh; ++h) {
                for (int64_t w = 0; w < gw; ++w, ++row) {
                    const auto pt = static_cast<int32_t>(offset);
                    const auto ph = static_cast<int32_t>(h + offset);
                    const auto pw = static_cast<int32_t>(w + offset);
                    p[row * 3 + 0] = pt;
                    p[row * 3 + 1] = ph;
                    p[row * 3 + 2] = pw;
                    min_val = std::min({min_val, pt, ph, pw});
                }
            }
            next_start = offset + std::max(gh, gw);
        }
        const int32_t shift = static_cast<int32_t>(text_rows) - min_val;
        for (int64_t r = ref_start_row; r < row; ++r) {
            p[r * 3 + 0] += shift;
            p[r * 3 + 1] += shift;
            p[r * 3 + 2] += shift;
        }
    }

    // Output image tokens: (0, h, w) + IMAGE_POSITION_OFFSET.
    for (int64_t h = 0; h < grid_h; ++h) {
        for (int64_t w = 0; w < grid_w; ++w, ++row) {
            p[row * 3 + 0] = static_cast<int32_t>(kImagePositionOffset);
            p[row * 3 + 1] = static_cast<int32_t>(h + kImagePositionOffset);
            p[row * 3 + 2] = static_cast<int32_t>(w + kImagePositionOffset);
        }
    }
    return pos;
}

HostTensor time_embedding(float t, int64_t dim) {
    HostTensor emb(DType::F32, {1, dim});
    float* out = emb.data<float>();
    const int64_t half = dim / 2;
    const double scaled = 1e4 * static_cast<double>(t);
    const double step = std::log(1e4) / static_cast<double>(half - 1);
    for (int64_t j = 0; j < half; ++j) {
        const double angle = scaled * std::exp(-static_cast<double>(j) * step);
        out[j] = static_cast<float>(std::sin(angle));
        out[half + j] = static_cast<float>(std::cos(angle));
    }
    if (dim % 2 == 1) out[dim - 1] = 0.0f;
    return emb;
}

std::vector<int32_t> mrope_pair_axes(const DitConfig& c) {
    const int64_t pairs = c.head_dim / 2;
    std::vector<int32_t> axes(static_cast<size_t>(pairs), 0);
    for (int32_t axis : {1, 2}) {
        const int64_t len = static_cast<int64_t>(c.mrope_section[static_cast<size_t>(axis)]) * 3;
        for (int64_t idx = axis; idx < len && idx < pairs; idx += 3) {
            axes[static_cast<size_t>(idx)] = axis;
        }
    }
    return axes;
}

namespace {

// Separable 2D Gaussian blur (reflect-101 border, matching cv2.GaussianBlur(d, (0, 0), sigma)).
void gaussian_blur_2d(std::vector<float>& img, int64_t w, int64_t h, float sigma) {
    if (sigma <= 0.0f) return;
    int radius = static_cast<int>(std::ceil(3.0f * sigma));
    if (radius < 1) return;
    std::vector<float> k(static_cast<size_t>(2 * radius + 1));
    double sum = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        const double v = std::exp(-0.5 * (static_cast<double>(i) * i) / (static_cast<double>(sigma) * sigma));
        k[static_cast<size_t>(i + radius)] = static_cast<float>(v);
        sum += v;
    }
    for (float& v : k) v = static_cast<float>(v / sum);

    const auto reflect = [](int64_t idx, int64_t n) -> int64_t {
        if (n <= 1) return 0;
        while (idx < 0 || idx >= n) {
            if (idx < 0) idx = -idx;
            if (idx >= n) idx = 2 * n - 2 - idx;
        }
        return idx;
    };

    std::vector<float> tmp(img.size());
    for (int64_t y = 0; y < h; ++y) {
        const float* row = &img[static_cast<size_t>(y * w)];
        float* dst = &tmp[static_cast<size_t>(y * w)];
        for (int64_t x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int i = -radius; i <= radius; ++i) {
                acc += row[reflect(x + i, w)] * k[static_cast<size_t>(i + radius)];
            }
            dst[x] = acc;
        }
    }
    for (int64_t y = 0; y < h; ++y) {
        float* dst = &img[static_cast<size_t>(y * w)];
        for (int64_t x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int i = -radius; i <= radius; ++i) {
                acc += tmp[static_cast<size_t>(reflect(y + i, h) * w + x)] * k[static_cast<size_t>(i + radius)];
            }
            dst[x] = acc;
        }
    }
}

// Felzenszwalb & Huttenlocher exact 1D squared Euclidean distance transform in O(n).
void dt_1d(const float* f, float* d, int64_t n, std::vector<int64_t>& v, std::vector<float>& z) {
    int64_t k = 0;
    v[0] = 0;
    z[0] = -std::numeric_limits<float>::infinity();
    z[1] = std::numeric_limits<float>::infinity();
    for (int64_t q = 1; q < n; ++q) {
        float s = 0.0f;
        for (;;) {
            const int64_t r = v[static_cast<size_t>(k)];
            s = ((f[q] + static_cast<float>(q * q)) - (f[r] + static_cast<float>(r * r))) /
                static_cast<float>(2 * (q - r));
            if (s > z[static_cast<size_t>(k)]) break;
            if (k == 0) {
                --k;
                break;
            }
            --k;
        }
        ++k;
        v[static_cast<size_t>(k)] = q;
        z[static_cast<size_t>(k)] = s;
        z[static_cast<size_t>(k + 1)] = std::numeric_limits<float>::infinity();
    }
    k = 0;
    for (int64_t q = 0; q < n; ++q) {
        while (z[static_cast<size_t>(k + 1)] < static_cast<float>(q)) ++k;
        const float dx = static_cast<float>(q - v[static_cast<size_t>(k)]);
        d[q] = dx * dx + f[v[static_cast<size_t>(k)]];
    }
}

// Exact 2D Euclidean distance to the nearest `core[i] != 0` pixel.
std::vector<float> euclidean_dt(const std::vector<uint8_t>& core, int64_t w, int64_t h) {
    constexpr float kInf = 1e20f;
    std::vector<float> g(static_cast<size_t>(w * h));
    for (size_t i = 0; i < core.size(); ++i) g[i] = core[i] ? 0.0f : kInf;

    const int64_t max_dim = std::max(w, h);
    std::vector<int64_t> v(static_cast<size_t>(max_dim));
    std::vector<float> z(static_cast<size_t>(max_dim + 1));
    std::vector<float> col_in(static_cast<size_t>(h)), col_out(static_cast<size_t>(h));
    std::vector<float> row_out(static_cast<size_t>(w));

    for (int64_t x = 0; x < w; ++x) {
        for (int64_t y = 0; y < h; ++y) col_in[static_cast<size_t>(y)] = g[static_cast<size_t>(y * w + x)];
        dt_1d(col_in.data(), col_out.data(), h, v, z);
        for (int64_t y = 0; y < h; ++y) g[static_cast<size_t>(y * w + x)] = col_out[static_cast<size_t>(y)];
    }
    for (int64_t y = 0; y < h; ++y) {
        dt_1d(&g[static_cast<size_t>(y * w)], row_out.data(), w, v, z);
        for (int64_t x = 0; x < w; ++x) g[static_cast<size_t>(y * w + x)] = std::sqrt(row_out[static_cast<size_t>(x)]);
    }
    return g;
}

// sRGB [0, 1] <-> CIE Lab (D65), matching OpenCV COLOR_RGB2LAB / COLOR_LAB2RGB.
void rgb_to_lab(float r, float g, float b, float& L, float& a, float& bb) {
    const auto lin = [](float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); };
    const float rl = lin(r), gl = lin(g), bl = lin(b);
    const float X = (0.412453f * rl + 0.357580f * gl + 0.180423f * bl) / 0.950456f;
    const float Y = 0.212671f * rl + 0.715160f * gl + 0.072169f * bl;
    const float Z = (0.019334f * rl + 0.119193f * gl + 0.950227f * bl) / 1.088754f;
    const auto f = [](float t) { return t > 0.008856f ? std::cbrt(t) : (7.787f * t + 16.0f / 116.0f); };
    const float fx = f(X), fy = f(Y), fz = f(Z);
    L = Y > 0.008856f ? (116.0f * fy - 16.0f) : (903.3f * Y);
    a = 500.0f * (fx - fy);
    bb = 200.0f * (fy - fz);
}

void lab_to_rgb(float L, float a, float bb, float& r, float& g, float& b) {
    const float fy = (L + 16.0f) / 116.0f;
    const float fx = a / 500.0f + fy;
    const float fz = fy - bb / 200.0f;
    const auto finv = [](float t) { return t > 0.206893f ? t * t * t : (t - 16.0f / 116.0f) / 7.787f; };
    const float X = 0.950456f * finv(fx);
    const float Y = L > 8.0f ? fy * fy * fy : L / 903.3f;
    const float Z = 1.088754f * finv(fz);
    const float rl = 3.240479f * X - 1.537150f * Y - 0.498535f * Z;
    const float gl = -0.969256f * X + 1.875992f * Y + 0.041556f * Z;
    const float bl = 0.055648f * X - 0.204043f * Y + 1.057311f * Z;
    const auto gamma = [](float c) {
        c = std::clamp(c, 0.0f, 1.0f);
        return c <= 0.0031308f ? 12.92f * c : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
    };
    r = gamma(rl);
    g = gamma(gl);
    b = gamma(bl);
}

}  // namespace

void diff_snapback(std::vector<uint8_t>& output_rgb, const image::Image& reference, int64_t width, int64_t height,
                   float change_thr, float blur, float feather, bool shade_match) {
    if (width <= 0 || height <= 0 || reference.width != width || reference.height != height) return;
    const size_t n = static_cast<size_t>(width * height);
    if (output_rgb.size() != n * 3 || reference.rgb.size() != n * 3) return;

    std::vector<float> diff(n);
    for (size_t i = 0; i < n; ++i) {
        const float dr = std::abs(static_cast<float>(output_rgb[3 * i + 0]) - static_cast<float>(reference.rgb[3 * i + 0]));
        const float dg = std::abs(static_cast<float>(output_rgb[3 * i + 1]) - static_cast<float>(reference.rgb[3 * i + 1]));
        const float db = std::abs(static_cast<float>(output_rgb[3 * i + 2]) - static_cast<float>(reference.rgb[3 * i + 2]));
        diff[i] = (dr + dg + db) * (1.0f / 3.0f);
    }
    gaussian_blur_2d(diff, width, height, blur);

    std::vector<uint8_t> core(n, 0);
    bool any_core = false;
    for (size_t i = 0; i < n; ++i) {
        if (diff[i] >= change_thr) {
            core[i] = 1;
            any_core = true;
        }
    }
    if (!any_core) {
        output_rgb = reference.rgb;
        return;
    }

    const std::vector<float> dist = euclidean_dt(core, width, height);
    std::vector<float> alpha(n);
    for (size_t i = 0; i < n; ++i) {
        if (feather > 0.0f) {
            const float a = std::clamp(1.0f - dist[i] / feather, 0.0f, 1.0f);
            alpha[i] = a * a * (3.0f - 2.0f * a);
        } else {
            alpha[i] = core[i] ? 1.0f : 0.0f;
        }
    }

    std::vector<float> out_f(n * 3);
    for (size_t i = 0; i < n * 3; ++i) out_f[i] = static_cast<float>(output_rgb[i]);

    if (shade_match && feather > 0.0f) {
        double dL = 0.0, da = 0.0, db = 0.0;
        size_t ring_count = 0;
        const float r_max = std::max(std::round(feather), 1.0f);
        for (size_t i = 0; i < n; ++i) {
            if (!core[i] && dist[i] <= r_max) {
                float oL, oa, ob, rL, ra, rb;
                rgb_to_lab(out_f[3 * i] / 255.0f, out_f[3 * i + 1] / 255.0f, out_f[3 * i + 2] / 255.0f, oL, oa, ob);
                rgb_to_lab(reference.rgb[3 * i] / 255.0f, reference.rgb[3 * i + 1] / 255.0f,
                           reference.rgb[3 * i + 2] / 255.0f, rL, ra, rb);
                dL += (rL - oL);
                da += (ra - oa);
                db += (rb - ob);
                ++ring_count;
            }
        }
        if (ring_count > 50) {
            const float shift_L = static_cast<float>(dL / static_cast<double>(ring_count));
            const float shift_a = static_cast<float>(da / static_cast<double>(ring_count));
            const float shift_b = static_cast<float>(db / static_cast<double>(ring_count));
            for (size_t i = 0; i < n; ++i) {
                if (alpha[i] <= 0.0f) continue;
                float L, a, b, rr, gg, bb;
                rgb_to_lab(out_f[3 * i] / 255.0f, out_f[3 * i + 1] / 255.0f, out_f[3 * i + 2] / 255.0f, L, a, b);
                lab_to_rgb(L + shift_L, a + shift_a, b + shift_b, rr, gg, bb);
                out_f[3 * i + 0] = std::round(std::clamp(rr, 0.0f, 1.0f) * 255.0f);
                out_f[3 * i + 1] = std::round(std::clamp(gg, 0.0f, 1.0f) * 255.0f);
                out_f[3 * i + 2] = std::round(std::clamp(bb, 0.0f, 1.0f) * 255.0f);
            }
        }
    }

    for (size_t i = 0; i < n; ++i) {
        const float a = alpha[i];
        const float inv = 1.0f - a;
        for (int c = 0; c < 3; ++c) {
            const float v = inv * static_cast<float>(reference.rgb[3 * i + c]) + a * out_f[3 * i + c];
            output_rgb[3 * i + c] = static_cast<uint8_t>(std::clamp(v, 0.0f, 255.0f));
        }
    }
}

}  // namespace xs::ideogram4_6
