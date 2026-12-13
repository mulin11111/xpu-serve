#include "models/cohere_asr/cohere_asr.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

#include "audio/resample.h"
#include "util/error.h"

namespace xs::cohere_asr {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kLogZeroGuard = 5.9604644775390625e-8;  // 2^-24
constexpr double kNormEps = 1e-5;

double hertz_to_mel_slaney(double freq) {
    constexpr double kMinLogHz = 1000.0;
    constexpr double kMinLogMel = 15.0;  // 1000 / (200/3)
    const double logstep = 27.0 / std::log(6.4);
    return freq >= kMinLogHz ? kMinLogMel + std::log(freq / kMinLogHz) * logstep : 3.0 * freq / 200.0;
}

double mel_to_hertz_slaney(double mel) {
    constexpr double kMinLogHz = 1000.0;
    constexpr double kMinLogMel = 15.0;
    const double logstep = std::log(6.4) / 27.0;
    return mel >= kMinLogMel ? kMinLogHz * std::exp(logstep * (mel - kMinLogMel)) : 200.0 * mel / 3.0;
}

// In-place iterative radix-2 Cooley-Tukey FFT (`n` power of 2) with precomputed bit-reversal & twiddles.
struct FftPlan {
    size_t n = 0;
    std::vector<size_t> bitrev;
    std::vector<double> cos_t;
    std::vector<double> sin_t;

    explicit FftPlan(size_t size) : n(size), bitrev(size, 0) {
        for (size_t i = 1, j = 0; i < n; ++i) {
            size_t bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            bitrev[i] = j;
        }
        cos_t.reserve(n);
        sin_t.reserve(n);
        for (size_t len = 2; len <= n; len <<= 1) {
            const double ang = -2.0 * kPi / static_cast<double>(len);
            for (size_t j = 0; j < len / 2; ++j) {
                cos_t.push_back(std::cos(ang * static_cast<double>(j)));
                sin_t.push_back(std::sin(ang * static_cast<double>(j)));
            }
        }
    }

    void run(double* re, double* im) const {
        for (size_t i = 0; i < n; ++i) {
            const size_t j = bitrev[i];
            if (i < j) {
                std::swap(re[i], re[j]);
                std::swap(im[i], im[j]);
            }
        }
        size_t tw_off = 0;
        for (size_t len = 2; len <= n; len <<= 1) {
            const size_t half = len >> 1;
            const double* wr = cos_t.data() + tw_off;
            const double* wi = sin_t.data() + tw_off;
            tw_off += half;
            for (size_t i = 0; i < n; i += len) {
                for (size_t j = 0; j < half; ++j) {
                    const size_t a = i + j;
                    const size_t b = a + half;
                    const double vr = re[b] * wr[j] - im[b] * wi[j];
                    const double vi = re[b] * wi[j] + im[b] * wr[j];
                    re[b] = re[a] - vr;
                    im[b] = im[a] - vi;
                    re[a] += vr;
                    im[a] += vi;
                }
            }
        }
    }
};

int64_t find_split_point_energy(std::span<const float> waveform, int64_t start_idx, int64_t end_idx,
                                int64_t min_window) {
    const int64_t seg_len = end_idx - start_idx;
    if (seg_len <= min_window) return (start_idx + end_idx) / 2;
    double min_energy = std::numeric_limits<double>::infinity();
    int64_t quietest = start_idx;
    const int64_t upper = seg_len - min_window;
    for (int64_t i = 0; i < upper; i += min_window) {
        double sq = 0.0;
        for (int64_t k = 0; k < min_window; ++k) {
            const double v = waveform[static_cast<size_t>(start_idx + i + k)];
            sq += v * v;
        }
        const double energy = std::sqrt(sq / static_cast<double>(min_window));
        if (energy < min_energy) {
            min_energy = energy;
            quietest = start_idx + i;
        }
    }
    return quietest;
}

std::vector<std::pair<int64_t, int64_t>> split_audio_chunks_energy(std::span<const float> waveform,
                                                                   const FeatureConfig& cfg) {
    const int64_t total = static_cast<int64_t>(waveform.size());
    const double duration_s = static_cast<double>(total) / cfg.sample_rate;
    const double fast_threshold = std::max(0.0, cfg.max_audio_clip_s - cfg.overlap_chunk_second);
    const int64_t chunk_size = std::max<int64_t>(1, static_cast<int64_t>(std::llround(cfg.max_audio_clip_s * cfg.sample_rate)));
    if (duration_s <= fast_threshold || total <= chunk_size) {
        return {{0, total}};
    }
    const int64_t boundary_ctx =
        std::max<int64_t>(1, static_cast<int64_t>(std::llround(cfg.overlap_chunk_second * cfg.sample_rate)));
    std::vector<std::pair<int64_t, int64_t>> chunks;
    int64_t idx = 0;
    while (idx < total) {
        if (idx + chunk_size >= total) {
            chunks.emplace_back(idx, total);
            break;
        }
        const int64_t search_start = std::max(idx, idx + chunk_size - boundary_ctx);
        const int64_t search_end = std::min(idx + chunk_size, total);
        int64_t split_point =
            search_end <= search_start
                ? idx + chunk_size
                : find_split_point_energy(waveform, search_start, search_end, cfg.min_energy_window_samples);
        split_point = std::max(idx + 1, std::min(split_point, total));
        chunks.emplace_back(idx, split_point);
        idx = split_point;
    }
    return chunks;
}

bool env_zero_dither() {
    const char* v = std::getenv("XS_COHERE_ZERO_DITHER");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

}  // namespace

int64_t subsampled_length(int64_t length, int layers) {
    int64_t cur = length;
    for (int i = 0; i < layers; ++i) {
        cur = (cur + 1 + 1 - 3) / 2 + 1;
    }
    return cur;
}

std::vector<float> slaney_mel_filterbank(int n_fft, int n_mels, int sample_rate) {
    const int n_freqs = n_fft / 2 + 1;
    const double f_min = 0.0;
    const double f_max = static_cast<double>(sample_rate) / 2.0;
    const double mel_min = hertz_to_mel_slaney(f_min);
    const double mel_max = hertz_to_mel_slaney(f_max);

    std::vector<double> mel_freqs(static_cast<size_t>(n_mels + 2));
    for (int i = 0; i < n_mels + 2; ++i) {
        const double m = mel_min + (mel_max - mel_min) * static_cast<double>(i) / (n_mels + 1);
        mel_freqs[static_cast<size_t>(i)] = mel_to_hertz_slaney(m);
    }

    std::vector<double> fft_freqs(static_cast<size_t>(n_freqs));
    for (int k = 0; k < n_freqs; ++k) {
        fft_freqs[static_cast<size_t>(k)] = f_max * static_cast<double>(k) / (n_freqs - 1);
    }

    // [n_mels, n_freqs] row-major
    std::vector<float> fb(static_cast<size_t>(n_mels * n_freqs), 0.0f);
    for (int m = 0; m < n_mels; ++m) {
        const double f_left = mel_freqs[static_cast<size_t>(m)];
        const double f_center = mel_freqs[static_cast<size_t>(m + 1)];
        const double f_right = mel_freqs[static_cast<size_t>(m + 2)];
        const double enorm = 2.0 / (f_right - f_left);
        for (int k = 0; k < n_freqs; ++k) {
            const double f = fft_freqs[static_cast<size_t>(k)];
            const double down = (f - f_left) / (f_center - f_left);
            const double up = (f_right - f) / (f_right - f_center);
            const double w = std::max(0.0, std::min(down, up)) * enorm;
            fb[static_cast<size_t>(m * n_freqs + k)] = static_cast<float>(w);
        }
    }
    return fb;
}

std::vector<ChunkFeatures> extract_features(const audio::Audio& clip, const FeatureConfig& cfg,
                                            std::span<const float> mel_fb, std::span<const float> hann_window) {
    XS_CHECK(clip.sample_rate > 0, "cohere_asr: invalid audio sample rate ", clip.sample_rate);
    XS_CHECK(!clip.samples.empty(), "cohere_asr: empty audio clip");
    XS_CHECK((cfg.n_fft & (cfg.n_fft - 1)) == 0 && cfg.n_fft >= cfg.win_length,
             "cohere_asr: n_fft must be a power of 2 >= win_length");

    const std::vector<float> resampled =
        clip.sample_rate == cfg.sample_rate
            ? clip.samples
            : audio::resample(clip.samples, clip.sample_rate, cfg.sample_rate);

    const int n_fft = cfg.n_fft;
    const int n_freqs = n_fft / 2 + 1;
    const int win_len = cfg.win_length;
    const int hop = cfg.hop_length;
    const int n_mels = cfg.n_mels;

    std::vector<float> fb_owned;
    if (mel_fb.empty()) {
        fb_owned = slaney_mel_filterbank(n_fft, n_mels, cfg.sample_rate);
        mel_fb = fb_owned;
    }
    XS_CHECK(static_cast<int>(mel_fb.size()) == n_mels * n_freqs, "cohere_asr: mel filterbank size mismatch");

    // Symmetric Hann window (torch.hann_window(win_length, periodic=False)) centered in n_fft buffer
    std::vector<double> window(static_cast<size_t>(n_fft), 0.0);
    const int win_pad = (n_fft - win_len) / 2;
    if (!hann_window.empty() && static_cast<int>(hann_window.size()) == win_len) {
        for (int i = 0; i < win_len; ++i) window[static_cast<size_t>(win_pad + i)] = hann_window[static_cast<size_t>(i)];
    } else {
        for (int i = 0; i < win_len; ++i) {
            window[static_cast<size_t>(win_pad + i)] =
                0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(win_len - 1)));
        }
    }

    const bool zero_dither = env_zero_dither();
    const auto chunk_ranges = split_audio_chunks_energy(resampled, cfg);
    std::vector<ChunkFeatures> out;
    out.reserve(chunk_ranges.size());

    // Precompute FFT plan and non-zero [lo, hi) frequency bin range for each triangular mel filter.
    const FftPlan fft_plan(static_cast<size_t>(n_fft));
    struct MelSpan {
        int lo = 0;
        int hi = 0;
    };
    std::vector<MelSpan> mel_spans(static_cast<size_t>(n_mels));
    for (int m = 0; m < n_mels; ++m) {
        const float* row = mel_fb.data() + m * n_freqs;
        int lo = n_freqs, hi = 0;
        for (int k = 0; k < n_freqs; ++k) {
            if (row[k] != 0.0f) {
                if (lo == n_freqs) lo = k;
                hi = k + 1;
            }
        }
        mel_spans[static_cast<size_t>(m)] = lo < hi ? MelSpan{lo, hi} : MelSpan{0, 0};
    }

    std::vector<double> fft_re(static_cast<size_t>(n_fft));
    std::vector<double> fft_im(static_cast<size_t>(n_fft));
    std::vector<double> power(static_cast<size_t>(n_freqs));

    for (const auto& [start_s, end_s] : chunk_ranges) {
        const int64_t valid_samples = end_s - start_s;
        if (valid_samples < hop * 2) continue;  // need >= 2 frames for unbiased variance

        // Copy chunk samples, apply deterministic dither (unless disabled) and preemphasis.
        std::vector<float> sig(static_cast<size_t>(valid_samples));
        std::copy(resampled.begin() + start_s, resampled.begin() + end_s, sig.begin());
        if (cfg.dither > 0.0f && !zero_dither) {
            std::mt19937 gen(static_cast<uint32_t>(valid_samples));
            std::normal_distribution<float> dist(0.0f, 1.0f);
            for (float& s : sig) s += cfg.dither * dist(gen);
        }
        if (cfg.preemphasis > 0.0f) {
            for (int64_t i = valid_samples - 1; i >= 1; --i) {
                sig[static_cast<size_t>(i)] -= cfg.preemphasis * sig[static_cast<size_t>(i - 1)];
            }
        }

        // Valid mel frame count matches CohereAsrFeatureExtractor:
        //   features_lengths = (valid_samples + n_fft//2 * 2 - n_fft) // hop_length = valid_samples // hop_length.
        // torch.stft(center=True, pad_mode="constant") zero-pads by n_fft/2 on both sides.
        const int64_t num_frames = valid_samples / hop;
        if (num_frames < 2) continue;
        const int64_t pad = n_fft / 2;

        ChunkFeatures cf;
        cf.num_frames = num_frames;
        cf.enc_frames = subsampled_length(num_frames, 3);
        cf.offset_s = static_cast<double>(start_s) / cfg.sample_rate;
        cf.duration_s = static_cast<double>(num_frames * hop) / cfg.sample_rate;
        cf.mel.resize(static_cast<size_t>(num_frames * n_mels));

        // STFT -> power -> sparse mel -> log(mel + 2^-24)
        for (int64_t f = 0; f < num_frames; ++f) {
            const int64_t center_origin = f * hop - pad;
            std::fill(fft_im.begin(), fft_im.end(), 0.0);
            for (int n = 0; n < n_fft; ++n) {
                const int64_t idx = center_origin + n;
                const double sample = (idx >= 0 && idx < valid_samples) ? static_cast<double>(sig[static_cast<size_t>(idx)]) : 0.0;
                fft_re[static_cast<size_t>(n)] = sample * window[static_cast<size_t>(n)];
            }
            fft_plan.run(fft_re.data(), fft_im.data());
            for (int k = 0; k < n_freqs; ++k) {
                const double re = fft_re[static_cast<size_t>(k)];
                const double im = fft_im[static_cast<size_t>(k)];
                power[static_cast<size_t>(k)] = re * re + im * im;
            }
            float* dst = cf.mel.data() + f * n_mels;
            for (int m = 0; m < n_mels; ++m) {
                const float* row = mel_fb.data() + m * n_freqs;
                const MelSpan sp = mel_spans[static_cast<size_t>(m)];
                double acc = 0.0;
                for (int k = sp.lo; k < sp.hi; ++k) acc += static_cast<double>(row[k]) * power[static_cast<size_t>(k)];
                dst[m] = static_cast<float>(std::log(acc + kLogZeroGuard));
            }
        }

        // Per-mel-bin normalization over [0, num_frames) with unbiased variance (/(M - 1)) + 1e-5
        for (int m = 0; m < n_mels; ++m) {
            double sum = 0.0;
            for (int64_t f = 0; f < num_frames; ++f) sum += cf.mel[static_cast<size_t>(f * n_mels + m)];
            const double mean = sum / static_cast<double>(num_frames);
            double var = 0.0;
            for (int64_t f = 0; f < num_frames; ++f) {
                const double d = cf.mel[static_cast<size_t>(f * n_mels + m)] - mean;
                var += d * d;
            }
            const double inv_std = 1.0 / (std::sqrt(var / static_cast<double>(num_frames - 1)) + kNormEps);
            for (int64_t f = 0; f < num_frames; ++f) {
                cf.mel[static_cast<size_t>(f * n_mels + m)] =
                    static_cast<float>((cf.mel[static_cast<size_t>(f * n_mels + m)] - mean) * inv_std);
            }
        }

        out.push_back(std::move(cf));
    }
    return out;
}

}  // namespace xs::cohere_asr
