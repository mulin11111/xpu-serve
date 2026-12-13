#pragma once

// Ideogram 4.6 dev (diffusers Ideogram46Pipeline, NF4 quantized): Qwen3-VL 8B text encoder (13 tapped layers
// interleaved on the innermost axis -> 53,248-dim features), 34-layer single-stream bidirectional DiT with
// interleaved 3-axis MRoPE (head_dim=256) and CFG-free resolution-aware logit-normal flow matching, and
// AutoencoderKLFlux2 (32 latent channels, 2x2 output patches -> 128 channels, 4x4 reference patches -> 512 channels).
// Supports both text-to-image generation and multi-reference image editing with diff_snapback.

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "graph/graph.h"
#include "image/image.h"
#include "io/safetensors.h"
#include "models/image_model.h"
#include "models/qwen3/qwen3.h"

namespace xs::ideogram4_6 {

inline constexpr std::array<int64_t, 13> kTextTapLayers = {0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35};
inline constexpr int64_t kImagePositionOffset = 65536;
inline constexpr int64_t kPatchSize = 2;
inline constexpr int64_t kRefPatchSize = 4;
inline constexpr int64_t kAeScaleFactor = 8;
inline constexpr int64_t kAeChannels = 32;
inline constexpr int64_t kMinImageSide = 256;
inline constexpr int64_t kMaxImageSide = 8192;
inline constexpr int64_t kMaxImagePixels = 4096 * 4096;
inline constexpr int64_t kMaxRefTokens = 20480;
inline constexpr int64_t kMaxTextTokens = 2048;
inline constexpr float kMaxAspectRatio = 6.0f;

struct DitConfig {
    int64_t emb_dim = 4608;
    int64_t num_layers = 34;
    int64_t num_heads = 18;
    int64_t head_dim = 256;
    int64_t intermediate_size = 12288;
    int64_t adaln_dim = 512;
    int64_t in_channels = 128;
    int64_t ref_in_channels = 512;
    int64_t llm_features_dim = 53248;
    double rope_theta = 5000000.0;
    std::array<int32_t, 3> mrope_section = {24, 20, 20};
    double norm_eps = 1e-5;
};

struct VaeConfig {
    int64_t in_channels = 3;
    int64_t out_channels = 3;
    int64_t z_channels = 32;
    int64_t ch = 128;
    std::vector<int64_t> ch_mult = {1, 2, 4, 4};
    int64_t num_res_blocks = 2;
    int64_t norm_num_groups = 32;
    int64_t scale = 8;  // spatial down/up factor of the autoencoder (pixels per latent cell)

    size_t levels() const { return ch_mult.size(); }
    int64_t down_in(size_t i) const { return i == 0 ? ch : ch * ch_mult[i - 1]; }
    int64_t down_out(size_t i) const { return ch * ch_mult[i]; }
    int64_t up_in(size_t i) const {
        const size_t rev = levels() - 1 - i;
        return rev + 1 == levels() ? ch * ch_mult[rev] : ch * ch_mult[rev + 1];
    }
    int64_t up_out(size_t i) const { return ch * ch_mult[levels() - 1 - i]; }
};

struct SchedulerConfig {
    int default_steps = 12;
    double mu = 1.25;
    double std = 2.25;
    double alpha = 0.25;
    double logsnr_min = -15.0;
    double logsnr_max = 18.0;
};

struct Config {
    qwen3::Config text;
    DitConfig dit;
    VaeConfig vae;
    SchedulerConfig scheduler;
};

// Fixed 128-element latent normalization statistics (latent_norm.py).
extern const std::array<float, 128> kLatentShift;
extern const std::array<float, 128> kLatentScale;

Config parse_config(const std::filesystem::path& dir);

// Prompt formatting (add_generation_prompt = !has_references).
std::string prompt_template(std::string_view prompt, bool has_references);

// Inverse standard normal CDF (Acklam rational approximation, max error < 1.2e-9).
double ndtri(double p);

// Resolution-aware logit-normal flow schedule: `steps + 1` ascending flow times from t_min (~0) to t_max (~1),
// so Euler update latents += (t[i+1] - t[i]) * v integrates from noise to clean image.
std::vector<float> logit_normal_sigmas(int64_t width, int64_t height, int steps, const SchedulerConfig& cfg);

// Snap a reference image's (width, height) to multiples of 32 while staying within max_reference_pixels.
std::pair<int64_t, int64_t> snap_reference_size(int64_t width, int64_t height);

// Validate and snap all reference images (checks min/max sides, aspect ratio, and total token budget <= 20480).
std::vector<std::pair<int64_t, int64_t>> check_reference_sizes(std::span<const image::Image> refs);

// Build (t, h, w) position IDs for [text tokens; ref_0; ref_1; ...; output image tokens].
HostTensor build_position_ids(int64_t text_rows, std::span<const std::pair<int64_t, int64_t>> ref_grids,
                              int64_t grid_h, int64_t grid_w);

// Sinusoidal scalar embedding for flow time t in [0, 1], dim = emb_dim ([sin, cos]).
HostTensor time_embedding(float t, int64_t dim);

// Interleaved MRoPE pair axes (head_dim / 2 entries): H at 1, 4, ..., 58; W at 2, 5, ..., 59; T elsewhere.
std::vector<int32_t> mrope_pair_axes(const DitConfig& c);

// Restore pixels untouched by an edit from `reference` (C++ port of ideogram4/snapback.py).
void diff_snapback(std::vector<uint8_t>& output_rgb, const image::Image& reference, int64_t width, int64_t height,
                   float change_thr = 15.0f, float blur = 8.0f, float feather = 60.0f, bool shade_match = true);

// The 4 denoiser programs sharing one session: [kPrefixProgram, kStepProgram, kRefPrefixProgram, kImgProjProgram].
std::vector<graph::Graph> denoiser_programs(const DitConfig& c, const WeightStore& w);

// AutoencoderKLFlux2 encoder (RGB [-1, 1] [1, 3, H, W] -> normalized 4x4-packed reference latents [gh*gw, 512]).
graph::Graph vae_encoder_graph(const VaeConfig& c, const WeightStore& w, int64_t width, int64_t height);

// AutoencoderKLFlux2 windowed decoder stages (2x2-packed output latents [gh*gw, 128] -> RGB [-1, 1] [3, H, W]).
std::vector<DecoderStage> vae_decoder_stages(const VaeConfig& c, const WeightStore& w, int64_t width, int64_t height,
                                             int64_t band_elements);

std::unique_ptr<ImageModel> load(const std::filesystem::path& dir);

}  // namespace xs::ideogram4_6
