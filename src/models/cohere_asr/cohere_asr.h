#pragma once

// Cohere Transcribe 2.0 / 2.0 Nano (model_type: "cohere_asr_v2"):
//   FastConformer encoder (24 or 48 Macaron Conformer layers, 8x Conv2d subsampling, QK-RMSNorm + RoPE, GLU + DWConv)
//   + Transformer decoder (4 or 8 layers, GQA self-attn + cached MHA cross-attn + SwiGLU, tied embeddings)
//   + 2-stage word-level alignment head (CTC at encoder layer 8 + dilated Conv1d word-boundary head at layer 18/24).

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "audio/audio.h"
#include "engine/types.h"
#include "models/transcriber_model.h"

namespace xs::cohere_asr {

struct EncoderConfig {
    int64_t hidden_size = 768;
    int64_t num_hidden_layers = 24;
    int64_t num_attention_heads = 8;
    int64_t num_key_value_heads = 8;
    int64_t head_dim = 96;
    int64_t intermediate_size = 2304;
    float rms_norm_eps = 2.44140625e-10f;
    float rope_theta = 10000.0f;
    int64_t conv_kernel_size = 9;
    int64_t subsampling_factor = 8;
    int64_t subsampling_conv_channels = 256;
    int64_t subsampling_conv_kernel_size = 3;
    int64_t subsampling_conv_stride = 2;
    int64_t num_mel_bins = 128;
    float feed_forward_residual_scale = 0.5f;
};

struct DecoderConfig {
    int64_t vocab_size = 16384;
    int64_t hidden_size = 1024;
    int64_t num_hidden_layers = 4;
    int64_t num_attention_heads = 8;
    int64_t num_key_value_heads = 4;
    int64_t head_dim = 128;
    int64_t intermediate_size = 3072;
    float rms_norm_eps = 2.44140625e-10f;
    float rope_theta = 10000.0f;
    int64_t max_position_embeddings = 4096;
    int32_t pad_token_id = 2;
    int32_t bos_token_id = 4;
    int32_t eos_token_id = 3;
    int32_t decoder_start_token_id = 13764;
};

struct AlignmentHeadConfig {
    bool present = false;
    int64_t word_timestamp_layer = 8;
    int64_t vocab_size = 14965;
    int64_t word_boundary_layer = 18;
    int64_t hidden_size = 256;
    int64_t kernel_size = 5;
    std::vector<int64_t> dilations = {1, 2, 4, 8};
    int64_t boundary_window_frames = 48;
    float boundary_penalty = 0.05f;
    int64_t boundary_min_duration_frames = 6;
};

struct FeatureConfig {
    int sample_rate = 16000;
    int n_fft = 512;
    int win_length = 400;
    int hop_length = 160;
    int n_mels = 128;
    float preemphasis = 0.97f;
    float dither = 1e-5f;
    double max_audio_clip_s = 35.0;
    double overlap_chunk_second = 5.0;
    int64_t min_energy_window_samples = 1600;
};

struct Config {
    EncoderConfig encoder;
    DecoderConfig decoder;
    AlignmentHeadConfig alignment;
    FeatureConfig features;
    int max_length = 512;
    std::vector<std::string> supported_languages = {"ar", "de", "el", "en", "es", "fr", "it",
                                                    "ja", "ko", "nl", "pl", "pt", "vi", "zh"};
};

Config parse_config(const nlohmann::json& config_json, const nlohmann::json& processor_json,
                    const nlohmann::json& generation_json);

// Normalizes ISO 639-1 code or English language name (case-insensitive) to one of Cohere's 14 language codes,
// or "" when empty (auto-detect). Throws xs::Error on unsupported languages.
std::string normalize_language(std::string_view language, const std::vector<std::string>& supported);

// Validates transcript_mode ("verbatim" or "clean"; empty defaults to "verbatim"). Throws xs::Error otherwise.
std::string normalize_transcript_mode(std::string_view mode);

// True if `text` is predominantly CJK characters or Japanese kana (no-space joining & token-level timing).
bool is_cjk_or_kana_script(std::string_view text);

// --- Audio feature extraction (CohereAsrFeatureExtractor) ---

struct ChunkFeatures {
    std::vector<float> mel;   // [num_frames, n_mels] row-major, normalized over valid frames
    int64_t num_frames = 0;   // M = chunk_samples / hop_length (valid mel frames; frame M is masked 0)
    int64_t enc_frames = 0;   // T_enc after 3x stride-2 subsampling of num_frames
    double offset_s = 0.0;    // chunk start offset in seconds
    double duration_s = 0.0;  // chunk duration in seconds (num_frames * hop / sr)
};

// Computes exact Slaney mel filterbank [n_mels, n_fft/2 + 1] matching transformers.audio_utils.mel_filter_bank.
std::vector<float> slaney_mel_filterbank(int n_fft, int n_mels, int sample_rate);

// Exact output frame count after `layers` stride-2 Conv2d(k=3, s=2, pad=1) layers.
int64_t subsampled_length(int64_t length, int layers = 3);

// Splits long audio (> max_audio_clip_s - overlap_chunk_second) at energy minima and extracts normalized log-mel
// features per chunk. If `mel_fb` is non-empty ([n_mels * (n_fft/2 + 1)]), uses it directly (e.g. from checkpoint).
std::vector<ChunkFeatures> extract_features(const audio::Audio& clip, const FeatureConfig& cfg,
                                            std::span<const float> mel_fb = {},
                                            std::span<const float> hann_window = {});

// --- 2-stage forced alignment (CTC Viterbi + word boundary DP) ---

struct LabelSpan {
    int32_t label = 0;
    int64_t start = 0;  // inclusive frame index
    int64_t end = 0;    // exclusive frame index
};

// Pure C++ CTC Viterbi forced alignment matching torchaudio.functional.forced_align + merge_tokens.
// `log_probs`: [T, V] row-major log-probabilities (f32). `targets`: [L] non-blank label IDs.
// Returns `L` merged spans in frame coordinates [0, T], or empty if infeasible (T < L + repeats).
std::vector<LabelSpan> ctc_forced_align(const float* log_probs, int64_t num_frames, int64_t vocab_size,
                                        std::span<const int32_t> targets, int32_t blank_id);

// Exact port of CohereAsrV2Processor._place_word_boundaries DP.
// `start_scores`, `end_scores`: [M + 1] log-sigmoid scores (f64). `anchors`: (start_frame, end_frame) per word.
// Returns refined (start_frame, end_frame) per word, or empty if infeasible.
std::vector<std::pair<int64_t, int64_t>> place_word_boundaries(std::span<const double> start_scores,
                                                               std::span<const double> end_scores,
                                                               std::span<const std::pair<double, double>> anchors,
                                                               double window, double penalty, int64_t min_duration);

// Aligns one chunk's decoded transcript using CTC logits [T_enc, V_ctc] and optional boundary logits [M, 2].
std::vector<TimedWord> align_chunk_words(std::string_view text, std::string_view language,
                                         const tok::Tokenizer& main_tokenizer, const AlignEncoder& align_encoder,
                                         const float* ctc_logits, int64_t enc_frames, int64_t ctc_vocab,
                                         const float* wb_logits, int64_t mel_frames, const Config& cfg,
                                         double chunk_offset_s);

// Groups word timestamps into sentence/pause segments (for verbose_json, srt, vtt).
std::vector<TimedSegment> build_segments(std::span<const TimedWord> words, bool no_space,
                                         std::string_view fallback_text, double total_seconds);

// Subtitle formatters (SRT and WebVTT).
std::string format_srt(std::span<const TimedSegment> segments);
std::string format_vtt(std::span<const TimedSegment> segments);

// Loads a Cohere Transcribe 2.0 / 2.0 Nano model from `dir`.
std::unique_ptr<TranscriberModel> load(const std::filesystem::path& dir, const nlohmann::json& config_json);

}  // namespace xs::cohere_asr
