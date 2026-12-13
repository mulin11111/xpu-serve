#pragma once

// Host DSP stages for Kokoro-82M (parallelized with ThreadPool):
//   - F0_conv / N_conv (1-channel stride-2 Conv1d, k=3, pad=1)
//   - SourceModuleHnNSF (SineGen 9 harmonics + l_linear + tanh) + TorchSTFT(n_fft=20, hop=5, periodic Hann)
//   - Unfolding har [22, 120*F+1] into noise_convs[0] patches [20*F, 264]
//   - TorchSTFT::inverse (exp(spec), sin(phase), 20-point iSTFT with hop=5 periodic Hann) -> 24 kHz mono audio.

#include <cstdint>
#include <span>
#include <vector>

#include "util/parallel.h"

namespace xs::kokoro {

// Stride-2 1-channel Conv1d (k=3, pad=1): in [2F] -> out [F].
std::vector<float> conv1d_s2_1ch(std::span<const float> in, const float w[3], float bias);

// SourceModuleHnNSF + TorchSTFT(n_fft=20, hop=5, periodic Hann, reflect pad 10):
// f0 [2F] -> har [22, 120*F + 1] (channel-major: [0..10] magnitude, [11..21] phase).
// If `deterministic_zero_noise` is true, rand_ini=0 and noise=0 (for deterministic parity tests).
std::vector<float> harmonic_stft(std::span<const float> f0, const float l_w[9], float l_b, uint64_t seed,
                                 int64_t n_fft, int64_t hop, int64_t upsample_scale, int sample_rate,
                                 bool deterministic_zero_noise = false);

// Unfolds har [22, 120*F + 1] into [20*F, 22*12 = 264] matching noise_convs[0] (k=12, stride=6, pad=3).
std::vector<float> unfold_noise_conv0(std::span<const float> har, int64_t frames, int64_t n_bins2);

// Generator final iSTFT: conv_post_out [22, L] (channel-major, L = 120*F + 1) -> audio [(L - 1) * hop].
// Applies spec = exp(x[:11]), phase = sin(x[11:]), then center-trimmed overlap-add iSTFT with periodic Hann window.
std::vector<float> istft_audio(std::span<const float> conv_post_out, int64_t n_frames, int64_t n_fft, int64_t hop);

}  // namespace xs::kokoro
