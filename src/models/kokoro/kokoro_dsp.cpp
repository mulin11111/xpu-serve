#include "models/kokoro/kokoro_dsp.h"

#include <algorithm>
#include <cmath>
#include <numbers>

#include "util/error.h"
#include "util/parallel.h"

namespace xs::kokoro {
namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi;

// Fast deterministic counter-based PRNG (SplitMix64) for parallel Gaussian noise generation (zero heap allocation).
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline void box_muller_pair(uint64_t state, float& z0, float& z1) {
    const uint64_t a = splitmix64(state);
    const uint64_t b = splitmix64(state + 1);
    // Map to (0, 1] safely so log never sees 0
    constexpr float kScale = 1.0f / 16777216.0f;
    const float u1 = (static_cast<float>((a >> 40) & 0xFFFFFFu) + 0.5f) * kScale;
    const float u2 = (static_cast<float>((b >> 40) & 0xFFFFFFu) + 0.5f) * kScale;
    const float r = std::sqrt(-2.0f * std::log(u1));
    const float th = static_cast<float>(kTwoPi) * u2;
    z0 = r * std::cos(th);
    z1 = r * std::sin(th);
}

}  // namespace

std::vector<float> conv1d_s2_1ch(std::span<const float> in, const float w[3], float bias) {
    const int64_t n = static_cast<int64_t>(in.size());
    const int64_t out_n = (n + 2 - 3) / 2 + 1;  // == n / 2 for even n
    std::vector<float> out(static_cast<size_t>(out_n));
    for (int64_t i = 0; i < out_n; ++i) {
        const int64_t base = i * 2 - 1;
        double acc = bias;
        for (int64_t k = 0; k < 3; ++k) {
            const int64_t p = base + k;
            if (p >= 0 && p < n) acc += static_cast<double>(in[static_cast<size_t>(p)]) * w[k];
        }
        out[static_cast<size_t>(i)] = static_cast<float>(acc);
    }
    return out;
}

std::vector<float> harmonic_stft(std::span<const float> f0, const float l_w[9], float l_b, uint64_t seed,
                                 int64_t n_fft, int64_t hop, int64_t upsample_scale, int sample_rate,
                                 bool deterministic_zero_noise) {
    constexpr int kHarmonics = 9;  // harmonic_num = 8 -> 9 components
    constexpr float kSineAmp = 0.1f;
    constexpr float kNoiseStd = 0.003f;
    constexpr float kVoicedThresh = 10.0f;

    const int64_t f0_len = static_cast<int64_t>(f0.size());
    const int64_t sig_len = f0_len * upsample_scale;  // 2F * 300 = 600*F

    // 1. Cumulative phase at frame rate [kHarmonics, f0_len] (~12 KB, L1-resident).
    //    Matches SineGen._f02sine: f0_up is nearest-neighbor upsampled by upsample_scale, and
    //    F.interpolate(..., scale_factor=1/upsample_scale, mode='linear', align_corners=False) samples
    //    (i + 0.5) * upsample_scale - 0.5 inside each constant block, so rad_down[i] == (f0[i]*(h+1)/sr) % 1.
    std::vector<float> phase_f0(static_cast<size_t>(kHarmonics * f0_len));
    for (int h = 0; h < kHarmonics; ++h) {
        const double mult = static_cast<double>(h + 1) / static_cast<double>(sample_rate);
        float* ph_h = phase_f0.data() + static_cast<size_t>(h) * f0_len;
        double cum = 0.0;
        for (int64_t i = 0; i < f0_len; ++i) {
            double r = std::fmod(static_cast<double>(f0[static_cast<size_t>(i)]) * mult, 1.0);
            if (r < 0.0) r += 1.0;
            cum += static_cast<double>(static_cast<float>(r));
            ph_h[i] = static_cast<float>(cum * kTwoPi * static_cast<double>(upsample_scale));
        }
    }

    // 2. Synthesize har_source directly into reflect-padded STFT input buffer in parallel (zero temp buffers!).
    const int64_t pad = n_fft / 2;
    const int64_t n_bins = n_fft / 2 + 1;
    const int64_t n_frames = sig_len / hop + 1;
    std::vector<float> padded(static_cast<size_t>(sig_len + 2 * pad));
    float* har_source = padded.data() + pad;

    const double inv_scale = 1.0 / static_cast<double>(upsample_scale);
    const uint64_t seed_mix = splitmix64(seed ^ 0x4b4f4b4f524fULL);
    parallel_ranges(sig_len, [&](int64_t begin, int64_t end) {
        for (int64_t s = begin; s < end; ++s) {
            const float f0v = f0[static_cast<size_t>(s / upsample_scale)];
            const float uv = f0v > kVoicedThresh ? 1.0f : 0.0f;
            const float namp = uv > 0.5f ? kNoiseStd : (kSineAmp / 3.0f);

            // PyTorch linear interpolate (align_corners=False) from f0_len -> sig_len
            double pos = (static_cast<double>(s) + 0.5) * inv_scale - 0.5;
            if (pos < 0.0) pos = 0.0;
            const auto i0 = static_cast<int64_t>(pos);
            const bool clamped = i0 >= f0_len - 1;
            const float frac = clamped ? 0.0f : static_cast<float>(pos - static_cast<double>(i0));
            const float omf = 1.0f - frac;
            const int64_t idx0 = clamped ? (f0_len - 1) : i0;

            float acc = l_b;
            if (uv > 0.5f) {
                for (int h = 0; h < kHarmonics; ++h) {
                    const float* ph_h = phase_f0.data() + static_cast<size_t>(h) * f0_len;
                    const float ph = clamped ? ph_h[idx0] : (ph_h[idx0] * omf + ph_h[idx0 + 1] * frac);
                    acc += (std::sin(ph) * kSineAmp) * l_w[h];
                }
            }
            if (!deterministic_zero_noise) {
                const uint64_t base = seed_mix + static_cast<uint64_t>(s) * 10u;
                float z0, z1;
                for (int h = 0; h < 8; h += 2) {
                    box_muller_pair(base + static_cast<uint64_t>(h), z0, z1);
                    acc += namp * (z0 * l_w[h] + z1 * l_w[h + 1]);
                }
                box_muller_pair(base + 8u, z0, z1);
                acc += namp * z0 * l_w[8];
            }
            har_source[s] = std::tanh(acc);
        }
    });

    // Reflect padding on left & right (PyTorch torch.stft center=True)
    for (int64_t i = 0; i < pad; ++i) {
        padded[static_cast<size_t>(i)] = har_source[static_cast<size_t>(pad - i)];
        padded[static_cast<size_t>(pad + sig_len + i)] = har_source[static_cast<size_t>(sig_len - 2 - i)];
    }

    // 3. TorchSTFT(n_fft=20, hop=5, win=20, periodic Hann, center=True) using even/odd Hermitian symmetry (half MACs!).
    std::vector<float> win(static_cast<size_t>(n_fft));
    for (int64_t n = 0; n < n_fft; ++n) {
        win[static_cast<size_t>(n)] =
            static_cast<float>(0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(n) / static_cast<double>(n_fft))));
    }
    const int64_t half_n = n_fft / 2;  // 10 for n_fft=20
    std::vector<float> cos_tab(static_cast<size_t>(n_bins * (half_n + 1)));
    std::vector<float> sin_tab(static_cast<size_t>(n_bins * (half_n + 1)));
    for (int64_t k = 0; k < n_bins; ++k) {
        for (int64_t n = 0; n <= half_n; ++n) {
            const double ang = kTwoPi * static_cast<double>(k * n) / static_cast<double>(n_fft);
            cos_tab[static_cast<size_t>(k * (half_n + 1) + n)] = static_cast<float>(std::cos(ang));
            sin_tab[static_cast<size_t>(k * (half_n + 1) + n)] = static_cast<float>(-std::sin(ang));
        }
    }

    std::vector<float> har(static_cast<size_t>(2 * n_bins * n_frames));
    parallel_ranges(n_frames, [&](int64_t fb, int64_t fe) {
        float even[32], odd[32];
        for (int64_t t = fb; t < fe; ++t) {
            const float* seg = padded.data() + t * hop;
            even[0] = seg[0] * win[0];
            even[half_n] = seg[half_n] * win[half_n];
            for (int64_t n = 1; n < half_n; ++n) {
                const float a = seg[n] * win[n];
                const float b = seg[n_fft - n] * win[n_fft - n];
                even[n] = a + b;
                odd[n] = a - b;
            }
            for (int64_t k = 0; k < n_bins; ++k) {
                const float* ct = cos_tab.data() + k * (half_n + 1);
                const float* st = sin_tab.data() + k * (half_n + 1);
                float re = even[0] + even[half_n] * ct[half_n];
                float im = 0.0f;
                for (int64_t n = 1; n < half_n; ++n) {
                    re += even[n] * ct[n];
                    im += odd[n] * st[n];
                }
                har[static_cast<size_t>(k * n_frames + t)] = std::sqrt(re * re + im * im);
                har[static_cast<size_t>((n_bins + k) * n_frames + t)] = std::atan2(im, re);
            }
        }
    });
    return har;
}

std::vector<float> unfold_noise_conv0(std::span<const float> har, int64_t frames, int64_t n_bins2) {
    // noise_convs[0]: Conv1d(in=22, out=256, k=12, stride=6, pad=3) over har [22, 120*F + 1] -> out length 20*F.
    const int64_t in_len = 120 * frames + 1;
    const int64_t out_len = 20 * frames;
    constexpr int64_t kK = 12;
    constexpr int64_t kStride = 6;
    constexpr int64_t kPad = 3;
    const int64_t raw_w = n_bins2 * kK;
    const int64_t row_w = (raw_w + 15) & ~int64_t{15};
    std::vector<float> patches(static_cast<size_t>(out_len * row_w));
    parallel_ranges(out_len, [&](int64_t tb, int64_t te) {
        for (int64_t t = tb; t < te; ++t) {
            float* dst = patches.data() + t * row_w;
            const int64_t base = t * kStride - kPad;
            if (base >= 0 && base + kK <= in_len) {
                for (int64_t c = 0; c < n_bins2; ++c) {
                    const float* src = har.data() + c * in_len + base;
                    float* dc = dst + c * kK;
                    for (int64_t k = 0; k < kK; ++k) dc[k] = src[k];
                }
            } else {
                for (int64_t c = 0; c < n_bins2; ++c) {
                    const float* src = har.data() + c * in_len;
                    float* dc = dst + c * kK;
                    for (int64_t k = 0; k < kK; ++k) {
                        const int64_t p = base + k;
                        dc[k] = (p >= 0 && p < in_len) ? src[p] : 0.0f;
                    }
                }
            }
            for (int64_t k = raw_w; k < row_w; ++k) dst[k] = 0.0f;
        }
    });
    return patches;
}

std::vector<float> istft_audio(std::span<const float> conv_post_out, int64_t n_frames, int64_t n_fft, int64_t hop) {
    const int64_t n_bins = n_fft / 2 + 1;
    const int64_t pad = n_fft / 2;
    const int64_t out_len = (n_frames - 1) * hop;  // == 600 * F

    // Periodic Hann window and Hermitian-symmetric IDFT synthesis basis for n in [0..n_fft/2] (half the MACs!).
    const int64_t half_n = n_fft / 2;
    std::vector<float> win(static_cast<size_t>(n_fft));
    std::vector<float> cos_tab(static_cast<size_t>((half_n + 1) * n_bins));
    std::vector<float> sin_tab(static_cast<size_t>((half_n + 1) * n_bins));
    for (int64_t n = 0; n < n_fft; ++n) {
        win[static_cast<size_t>(n)] =
            static_cast<float>(0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(n) / static_cast<double>(n_fft))));
    }
    for (int64_t n = 0; n <= half_n; ++n) {
        const double w = static_cast<double>(win[static_cast<size_t>(n)]);
        for (int64_t k = 0; k < n_bins; ++k) {
            const double mult = ((k == 0 || k == n_bins - 1) ? 1.0 : 2.0) * w / static_cast<double>(n_fft);
            const double ang = kTwoPi * static_cast<double>(k * n) / static_cast<double>(n_fft);
            cos_tab[static_cast<size_t>(n * n_bins + k)] = static_cast<float>(mult * std::cos(ang));
            sin_tab[static_cast<size_t>(n * n_bins + k)] = static_cast<float>(-mult * std::sin(ang));
        }
    }

    // Compute per-frame synthesized time-domain windows [n_frames, n_fft] in parallel
    std::vector<float> frame_buf(static_cast<size_t>(n_frames * n_fft));
    parallel_ranges(n_frames, [&](int64_t fb, int64_t fe) {
        float re[32], im[32];
        for (int64_t t = fb; t < fe; ++t) {
            for (int64_t k = 0; k < n_bins; ++k) {
                const float mag = std::exp(conv_post_out[static_cast<size_t>(k * n_frames + t)]);
                const float ph = std::sin(conv_post_out[static_cast<size_t>((n_bins + k) * n_frames + t)]);
                re[k] = mag * std::cos(ph);
                im[k] = mag * std::sin(ph);
            }
            float* dst = frame_buf.data() + t * n_fft;
            // n = 0 and n = half_n (sin == 0; note win[0] == 0 for periodic Hann, keep general)
            {
                const float* ct0 = cos_tab.data();
                const float* cth = cos_tab.data() + half_n * n_bins;
                float a0 = 0.0f, ah = 0.0f;
                for (int64_t k = 0; k < n_bins; ++k) {
                    a0 += re[k] * ct0[k];
                    ah += re[k] * cth[k];
                }
                dst[0] = a0;
                dst[half_n] = ah;
            }
            // Symmetric pairs (n, n_fft - n): win[n_fft - n] == win[n], cos same, sin negated!
            for (int64_t n = 1; n < half_n; ++n) {
                const float* ct = cos_tab.data() + n * n_bins;
                const float* st = sin_tab.data() + n * n_bins;
                float ev = 0.0f, od = 0.0f;
                for (int64_t k = 0; k < n_bins; ++k) {
                    ev += re[k] * ct[k];
                    od += im[k] * st[k];
                }
                dst[n] = ev + od;
                dst[n_fft - n] = ev - od;
            }
        }
    });

    // Pull-based parallel overlap-add + window-square normalization + center trim [pad, pad + out_len).
    // Each output sample s = pad + i is contributed by frames t in [ceil((s - n_fft + 1)/hop), floor(s/hop)].
    std::vector<float> audio(static_cast<size_t>(out_len));
    parallel_ranges(out_len, [&](int64_t ib, int64_t ie) {
        for (int64_t i = ib; i < ie; ++i) {
            const int64_t s = pad + i;
            const int64_t t_min = std::max<int64_t>(0, (s - n_fft + hop) / hop);
            const int64_t t_max = std::min<int64_t>(n_frames - 1, s / hop);
            float num = 0.0f, den = 0.0f;
            for (int64_t t = t_min; t <= t_max; ++t) {
                const int64_t n = s - t * hop;
                num += frame_buf[static_cast<size_t>(t * n_fft + n)];
                const float w = win[static_cast<size_t>(n)];
                den += w * w;
            }
            audio[static_cast<size_t>(i)] = den > 1e-11f ? num / den : 0.0f;
        }
    });
    return audio;
}

}  // namespace xs::kokoro
