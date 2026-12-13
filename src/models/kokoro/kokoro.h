#pragma once

// Kokoro-82M (hexgrad/Kokoro-82M, Apache-2.0): non-autoregressive StyleTTS 2 + iSTFTNet TTS at 24 kHz.
//   - PL-BERT (12-layer weight-shared ALBERT) + DurationEncoder (3x BiLSTM + AdaLayerNorm) + TextEncoder (3x Conv1d + BiLSTM)
//   - ProsodyPredictor (shared BiLSTM + F0/N AdainResBlk1d stacks)
//   - StyleTTS 2 Decoder + iSTFTNet Generator (Hn-NSF harmonic source, 10x6 upsample, AdaIN+Snake ResBlocks, iSTFT 20/5)
//   - Native Misaki English G2P (embedded Apache-2.0 US/GB gold lexicons) and voices/*.pt style vectors.

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "models/speech_model.h"

namespace xs::kokoro {

struct PlbertConfig {
    int64_t hidden_size = 768;
    int64_t num_attention_heads = 12;
    int64_t intermediate_size = 2048;
    int64_t max_position_embeddings = 512;
    int64_t num_hidden_layers = 12;
    int64_t embedding_size = 128;
    float layer_norm_eps = 1e-12f;
};

struct IstftNetConfig {
    std::vector<int64_t> upsample_rates = {10, 6};
    std::vector<int64_t> upsample_kernel_sizes = {20, 12};
    int64_t upsample_initial_channel = 512;
    std::vector<int64_t> resblock_kernel_sizes = {3, 7, 11};
    std::vector<std::vector<int64_t>> resblock_dilation_sizes = {{1, 3, 5}, {1, 3, 5}, {1, 3, 5}};
    int64_t gen_istft_n_fft = 20;
    int64_t gen_istft_hop_size = 5;
};

struct Config {
    int64_t dim_in = 64;
    int64_t hidden_dim = 512;
    int64_t max_dur = 50;
    int64_t n_layer = 3;
    int64_t n_mels = 80;
    int64_t n_token = 178;
    int64_t style_dim = 128;
    int64_t text_encoder_kernel_size = 5;
    int sample_rate = 24000;
    PlbertConfig plbert;
    IstftNetConfig istftnet;
    std::map<std::string, int32_t> vocab;
};

struct VoicePack {
    std::string name;
    int64_t max_len = 0;       // 510
    std::vector<float> data;   // [max_len, 256]
};

struct CheckpointData {
    std::unique_ptr<WeightStore> weights;
    std::map<std::string, VoicePack> voices;
    std::vector<std::string> voice_names;  // "default" first, then sorted voice stems
    std::string default_voice;             // e.g. "af_heart"
    // Small DSP weights kept on host for F0_conv, N_conv, and SourceModuleHnNSF.l_linear:
    float f0_conv_w[3] = {};
    float f0_conv_b = 0.0f;
    float n_conv_w[3] = {};
    float n_conv_b = 0.0f;
    float source_linear_w[9] = {};
    float source_linear_b = 0.0f;
};

bool is_checkpoint(const std::filesystem::path& dir);
Config parse_config(const nlohmann::json& j);
CheckpointData load_checkpoint(const std::filesystem::path& dir, const Config& cfg);
std::unique_ptr<SpeechModel> load(const std::filesystem::path& dir, const nlohmann::json& config_json);

}  // namespace xs::kokoro
