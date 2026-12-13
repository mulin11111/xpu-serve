#include "models/cohere_asr/cohere_asr.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "tokenizer/tokenizer.h"
#include "util/error.h"

namespace xs::cohere_asr {
namespace {

size_t utf8_char_len(std::string_view s, size_t pos) {
    const uint8_t b = static_cast<uint8_t>(s[pos]);
    if (b < 0x80) return 1;
    if ((b & 0xE0) == 0xC0 && pos + 1 < s.size()) return 2;
    if ((b & 0xF0) == 0xE0 && pos + 2 < s.size()) return 3;
    if ((b & 0xF8) == 0xF0 && pos + 3 < s.size()) return 4;
    return 1;
}

bool is_ws_at(std::string_view s, size_t pos, size_t len) {
    if (len == 1) {
        const unsigned char c = static_cast<unsigned char>(s[pos]);
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v' || (c >= 0x1C && c <= 0x1F);
    }
    if (len == 2 && static_cast<uint8_t>(s[pos]) == 0xC2 && static_cast<uint8_t>(s[pos + 1]) == 0xA0) return true;
    if (len == 3 && static_cast<uint8_t>(s[pos]) == 0xE3 && static_cast<uint8_t>(s[pos + 1]) == 0x80 &&
        static_cast<uint8_t>(s[pos + 2]) == 0x80) {
        return true;  // U+3000 ideographic space
    }
    return false;
}

double log_sigmoid(double x) {
    if (x >= 0.0) return -std::log1p(std::exp(-x));
    return x - std::log1p(std::exp(x));
}

double round_centisecond(double s) { return std::round(s * 100.0) / 100.0; }

bool ends_sentence(std::string_view word) {
    if (word.empty()) return false;
    while (!word.empty() && (word.back() == '"' || word.back() == '\'' || word.back() == ')' || word.back() == ']')) {
        word.remove_suffix(1);
    }
    if (word.empty()) return false;
    const char last = word.back();
    if (last == '.' || last == '!' || last == '?') return true;
    if (word.size() >= 3) {
        const std::string_view tail = word.substr(word.size() - 3);
        if (tail == "\xE3\x80\x82" || tail == "\xEF\xBC\x81" || tail == "\xEF\xBC\x9F") return true;
    }
    return false;
}

std::string format_timestamp(double seconds, char ms_sep) {
    if (seconds < 0.0) seconds = 0.0;
    const auto total_ms = static_cast<int64_t>(std::llround(seconds * 1000.0));
    const int64_t ms = total_ms % 1000;
    const int64_t total_s = total_ms / 1000;
    const int64_t s = total_s % 60;
    const int64_t total_m = total_s / 60;
    const int64_t m = total_m % 60;
    const int64_t h = total_m / 60;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld%c%03lld", static_cast<long long>(h),
                  static_cast<long long>(m), static_cast<long long>(s), ms_sep, static_cast<long long>(ms));
    return buf;
}

std::vector<std::string> split_words_for_alignment(std::string_view text, bool no_space,
                                                   const tok::Tokenizer& main_tokenizer) {
    std::vector<std::string> words;
    if (no_space) {
        const std::vector<int32_t> ids = main_tokenizer.encode_ordinary(text);
        std::vector<int32_t> byte_run;
        for (int32_t id : ids) {
            if (main_tokenizer.is_special(id)) continue;
            const std::string piece = main_tokenizer.decode(std::span<const int32_t>(&id, 1), true);
            if (piece == "\xEF\xBF\xBD") {
                byte_run.push_back(id);
            } else {
                if (!byte_run.empty()) {
                    const std::string joined = main_tokenizer.decode(byte_run, true);
                    for (size_t pos = 0; pos < joined.size();) {
                        const size_t l = utf8_char_len(joined, pos);
                        words.push_back(joined.substr(pos, l));
                        pos += l;
                    }
                    byte_run.clear();
                }
                if (!piece.empty() && piece != " ") words.push_back(piece);
            }
        }
        if (!byte_run.empty()) {
            const std::string joined = main_tokenizer.decode(byte_run, true);
            for (size_t pos = 0; pos < joined.size();) {
                const size_t l = utf8_char_len(joined, pos);
                words.push_back(joined.substr(pos, l));
                pos += l;
            }
        }
        return words;
    }

    size_t pos = 0;
    while (pos < text.size()) {
        while (pos < text.size()) {
            const size_t l = utf8_char_len(text, pos);
            if (!is_ws_at(text, pos, l)) break;
            pos += l;
        }
        const size_t start = pos;
        while (pos < text.size()) {
            const size_t l = utf8_char_len(text, pos);
            if (is_ws_at(text, pos, l)) break;
            pos += l;
        }
        if (pos > start) words.emplace_back(text.substr(start, pos - start));
    }
    return words;
}

}  // namespace

std::vector<LabelSpan> ctc_forced_align(const float* log_probs, int64_t num_frames, int64_t vocab_size,
                                        std::span<const int32_t> targets, int32_t blank_id) {
    const int64_t L = static_cast<int64_t>(targets.size());
    if (L == 0 || num_frames <= 0) return {};

    int64_t repeats = 0;
    for (int64_t i = 0; i + 1 < L; ++i) {
        if (targets[static_cast<size_t>(i)] == targets[static_cast<size_t>(i + 1)]) ++repeats;
    }
    if (num_frames < L + repeats) return {};

    const int64_t S = 2 * L + 1;
    constexpr double kNegInf = -1e30;
    std::vector<double> prev(static_cast<size_t>(S), kNegInf);
    std::vector<double> curr(static_cast<size_t>(S), kNegInf);
    std::vector<uint8_t> bp(static_cast<size_t>(num_frames * S), 0);

    prev[0] = log_probs[blank_id];
    prev[1] = log_probs[targets[0]];

    for (int64_t t = 1; t < num_frames; ++t) {
        const float* lp = log_probs + t * vocab_size;
        uint8_t* bp_row = bp.data() + t * S;
        std::fill(curr.begin(), curr.end(), kNegInf);
        for (int64_t s = 0; s < S; ++s) {
            const int32_t tok = (s % 2 == 0) ? blank_id : targets[static_cast<size_t>(s / 2)];
            double best = prev[static_cast<size_t>(s)];
            uint8_t move = 0;
            if (s >= 1 && prev[static_cast<size_t>(s - 1)] > best) {
                best = prev[static_cast<size_t>(s - 1)];
                move = 1;
            }
            if ((s & 1) == 1 && s >= 3 &&
                targets[static_cast<size_t>(s / 2)] != targets[static_cast<size_t>(s / 2 - 1)] &&
                prev[static_cast<size_t>(s - 2)] > best) {
                best = prev[static_cast<size_t>(s - 2)];
                move = 2;
            }
            if (best > kNegInf * 0.5) {
                curr[static_cast<size_t>(s)] = best + static_cast<double>(lp[tok]);
                bp_row[static_cast<size_t>(s)] = move;
            }
        }
        std::swap(prev, curr);
    }

    int64_t state = (prev[static_cast<size_t>(S - 1)] >= prev[static_cast<size_t>(S - 2)]) ? (S - 1) : (S - 2);
    if (prev[static_cast<size_t>(state)] <= kNegInf * 0.5) return {};

    std::vector<int64_t> path(static_cast<size_t>(num_frames));
    for (int64_t t = num_frames - 1; t >= 0; --t) {
        path[static_cast<size_t>(t)] = state;
        if (t > 0) state -= bp[static_cast<size_t>(t * S + state)];
    }

    std::vector<LabelSpan> spans;
    spans.reserve(static_cast<size_t>(L));
    int64_t t = 0;
    while (t < num_frames) {
        const int64_t st = path[static_cast<size_t>(t)];
        int64_t t_end = t + 1;
        while (t_end < num_frames && path[static_cast<size_t>(t_end)] == st) ++t_end;
        if ((st & 1) == 1) {
            spans.push_back(LabelSpan{targets[static_cast<size_t>(st / 2)], t, t_end});
        }
        t = t_end;
    }
    if (static_cast<int64_t>(spans.size()) != L) return {};
    return spans;
}

std::vector<std::pair<int64_t, int64_t>> place_word_boundaries(std::span<const double> start_scores,
                                                               std::span<const double> end_scores,
                                                               std::span<const std::pair<double, double>> anchors,
                                                               double window, double penalty, int64_t min_duration) {
    if (anchors.empty()) return {};
    const int64_t num_positions = static_cast<int64_t>(start_scores.size());
    constexpr double kUnreachable = -1e18;

    int64_t prev_start = 0;
    std::vector<double> prev_values;
    std::vector<double> prev_best;
    std::vector<int64_t> prev_best_idx;
    struct BackPtr {
        int64_t prev_start = 0;
        std::vector<int64_t> indices;
    };
    std::vector<BackPtr> backpointers;
    backpointers.reserve(2 * anchors.size());

    for (size_t boundary = 0; boundary < 2 * anchors.size(); ++boundary) {
        const double anchor = (boundary % 2 == 0) ? anchors[boundary / 2].first : anchors[boundary / 2].second;
        const int64_t low = std::max<int64_t>(0, static_cast<int64_t>(std::floor(anchor - window)));
        const int64_t high = std::min<int64_t>(num_positions - 1, static_cast<int64_t>(std::ceil(anchor + window)));
        if (low > high) return {};
        const size_t len = static_cast<size_t>(high - low + 1);
        const auto& score_arr = (boundary % 2 == 0) ? start_scores : end_scores;

        std::vector<double> values(len, kUnreachable);
        BackPtr bp;
        if (prev_values.empty()) {
            for (size_t i = 0; i < len; ++i) {
                const int64_t pos = low + static_cast<int64_t>(i);
                values[i] = score_arr[static_cast<size_t>(pos)] - penalty * std::abs(static_cast<double>(pos) - anchor);
            }
        } else {
            bp.prev_start = prev_start;
            bp.indices.resize(len, 0);
            const int64_t gap = (boundary % 2 == 1) ? min_duration : 0;
            const int64_t prev_max = prev_start + static_cast<int64_t>(prev_values.size()) - 1;
            for (size_t i = 0; i < len; ++i) {
                const int64_t pos = low + static_cast<int64_t>(i);
                const double sc =
                    score_arr[static_cast<size_t>(pos)] - penalty * std::abs(static_cast<double>(pos) - anchor);
                const int64_t latest = std::min(pos - gap, prev_max) - prev_start;
                if (latest >= 0) {
                    const double b = prev_best[static_cast<size_t>(latest)];
                    if (b > kUnreachable * 0.5) {
                        values[i] = sc + b;
                        bp.indices[i] = prev_best_idx[static_cast<size_t>(latest)];
                    }
                }
            }
        }
        double vmax = kUnreachable;
        for (double v : values) vmax = std::max(vmax, v);
        if (vmax < kUnreachable * 0.5) return {};

        backpointers.push_back(std::move(bp));
        prev_start = low;
        prev_values = std::move(values);
        prev_best.resize(len);
        prev_best_idx.resize(len);
        double run_max = -std::numeric_limits<double>::infinity();
        int64_t run_idx = 0;
        for (size_t i = 0; i < len; ++i) {
            if (prev_values[i] >= run_max) {
                run_max = prev_values[i];
                run_idx = static_cast<int64_t>(i);
            }
            prev_best[i] = run_max;
            prev_best_idx[i] = run_idx;
        }
    }

    size_t best_last = 0;
    for (size_t i = 1; i < prev_values.size(); ++i) {
        if (prev_values[i] > prev_values[best_last]) best_last = i;
    }
    int64_t position = prev_start + static_cast<int64_t>(best_last);
    std::vector<int64_t> path(2 * anchors.size());
    path.back() = position;
    int64_t win_start = prev_start;
    for (size_t boundary = 2 * anchors.size() - 1; boundary > 0; --boundary) {
        const BackPtr& bp = backpointers[boundary];
        position = bp.prev_start + bp.indices[static_cast<size_t>(position - win_start)];
        win_start = bp.prev_start;
        path[boundary - 1] = position;
    }

    std::vector<std::pair<int64_t, int64_t>> out;
    out.reserve(anchors.size());
    for (size_t w = 0; w < anchors.size(); ++w) {
        out.emplace_back(path[2 * w], path[2 * w + 1]);
    }
    return out;
}

std::vector<TimedWord> align_chunk_words(std::string_view text, std::string_view language,
                                         const tok::Tokenizer& main_tokenizer, const AlignEncoder& align_encoder,
                                         const float* ctc_logits, int64_t enc_frames, int64_t ctc_vocab,
                                         const float* wb_logits, int64_t mel_frames, const Config& cfg,
                                         double chunk_offset_s) {
    if (text.empty() || enc_frames <= 0 || mel_frames <= 0) return {};

    const bool no_space = (language == "ja" || language == "zh") ||
                          (language.empty() && is_cjk_or_kana_script(text));
    const std::vector<std::string> raw_words = split_words_for_alignment(text, no_space, main_tokenizer);
    struct WordTarget {
        std::string word;
        std::vector<int32_t> labels;
    };
    std::vector<WordTarget> word_targets;
    std::vector<int32_t> all_labels;
    for (const std::string& w : raw_words) {
        std::vector<int32_t> lbls = align_encoder.encode_word(w);
        all_labels.insert(all_labels.end(), lbls.begin(), lbls.end());
        word_targets.push_back(WordTarget{w, std::move(lbls)});
    }
    if (all_labels.empty()) return {};

    int64_t repeats = 0;
    for (size_t i = 0; i + 1 < all_labels.size(); ++i) {
        if (all_labels[i] == all_labels[i + 1]) ++repeats;
    }
    const int64_t need = static_cast<int64_t>(all_labels.size()) + repeats;
    int split = 0;
    if (enc_frames >= need) {
        split = 1;
    } else if (enc_frames * 2 >= need) {
        split = 2;
    } else {
        return {};
    }

    // Compact to only the unique CTC classes used in this utterance + blank, and compute denormal-free logsumexp.
    // Ignoring logits < max - 40 (exp(-40) < 4e-18) is exact to float32 precision and avoids subnormal exp() stalls.
    const int32_t blank_id = align_encoder.blank_id();
    std::vector<int32_t> classes;
    classes.reserve(all_labels.size() + 1);
    std::vector<int32_t> remap(static_cast<size_t>(ctc_vocab), -1);
    for (int32_t lbl : all_labels) {
        if (lbl >= 0 && lbl < ctc_vocab && remap[static_cast<size_t>(lbl)] < 0) {
            remap[static_cast<size_t>(lbl)] = static_cast<int32_t>(classes.size());
            classes.push_back(lbl);
        }
    }
    const int32_t compact_blank = static_cast<int32_t>(classes.size());
    classes.push_back(blank_id);
    const int64_t compact_v = static_cast<int64_t>(classes.size());

    std::vector<int32_t> compact_targets(all_labels.size());
    for (size_t i = 0; i < all_labels.size(); ++i) {
        compact_targets[i] = remap[static_cast<size_t>(all_labels[i])];
    }

    const int64_t lp_frames = enc_frames * split;
    std::vector<float> log_probs(static_cast<size_t>(lp_frames * compact_v));
    for (int64_t t = 0; t < enc_frames; ++t) {
        const float* src = ctc_logits + t * ctc_vocab;
        float mx = src[0];
        for (int64_t v = 1; v < ctc_vocab; ++v) mx = std::max(mx, src[v]);
        const float cutoff = mx - 40.0f;
        float sum = 0.0f;
        for (int64_t v = 0; v < ctc_vocab; ++v) {
            if (src[v] > cutoff) sum += std::exp(src[v] - mx);
        }
        const float lse = mx + std::log(sum);
        for (int s = 0; s < split; ++s) {
            float* dst = log_probs.data() + (t * split + s) * compact_v;
            for (int64_t c = 0; c < compact_v; ++c) dst[c] = src[classes[static_cast<size_t>(c)]] - lse;
        }
    }

    const std::vector<LabelSpan> spans =
        ctc_forced_align(log_probs.data(), lp_frames, compact_v, compact_targets, compact_blank);
    if (spans.size() != all_labels.size()) return {};

    const int64_t step = cfg.encoder.subsampling_factor / split;
    const double hop_s = static_cast<double>(cfg.features.hop_length) / cfg.features.sample_rate;

    struct WordAnchor {
        std::string word;
        int64_t start_frame = 0;
        int64_t end_frame = 0;
    };
    std::vector<WordAnchor> word_anchors;
    size_t span_idx = 0;
    for (const WordTarget& wt : word_targets) {
        if (wt.labels.empty()) continue;
        const int64_t s = spans[span_idx].start * step;
        const int64_t e = spans[span_idx + wt.labels.size() - 1].end * step;
        span_idx += wt.labels.size();
        word_anchors.push_back(WordAnchor{wt.word, s, e});
    }
    if (word_anchors.empty()) return {};

    if (wb_logits != nullptr) {
        std::vector<double> start_scores(static_cast<size_t>(mel_frames + 1));
        std::vector<double> end_scores(static_cast<size_t>(mel_frames + 1));
        for (int64_t f = 0; f < mel_frames; ++f) {
            start_scores[static_cast<size_t>(f)] = log_sigmoid(wb_logits[2 * f]);
            end_scores[static_cast<size_t>(f)] = log_sigmoid(wb_logits[2 * f + 1]);
        }
        start_scores[static_cast<size_t>(mel_frames)] = start_scores[static_cast<size_t>(mel_frames - 1)];
        end_scores[static_cast<size_t>(mel_frames)] = end_scores[static_cast<size_t>(mel_frames - 1)];

        std::vector<std::pair<double, double>> anchors;
        anchors.reserve(word_anchors.size());
        for (const WordAnchor& wa : word_anchors) {
            anchors.emplace_back(static_cast<double>(wa.start_frame), static_cast<double>(wa.end_frame));
        }

        const auto refined = place_word_boundaries(start_scores, end_scores, anchors,
                                                   static_cast<double>(cfg.alignment.boundary_window_frames),
                                                   static_cast<double>(cfg.alignment.boundary_penalty),
                                                   cfg.alignment.boundary_min_duration_frames);
        if (refined.size() == word_anchors.size()) {
            std::vector<TimedWord> out;
            out.reserve(word_anchors.size());
            for (size_t i = 0; i < word_anchors.size(); ++i) {
                const double st = round_centisecond(chunk_offset_s + static_cast<double>(refined[i].first) * hop_s);
                const double en = round_centisecond(chunk_offset_s + static_cast<double>(refined[i].second) * hop_s);
                out.push_back(TimedWord{word_anchors[i].word, st, en});
            }
            return out;
        }
    }

    std::vector<TimedWord> out;
    out.reserve(word_anchors.size());
    for (const WordAnchor& wa : word_anchors) {
        const double st = round_centisecond(chunk_offset_s + static_cast<double>(wa.start_frame) * hop_s);
        const double en =
            round_centisecond(chunk_offset_s + static_cast<double>(std::min(wa.end_frame, mel_frames)) * hop_s);
        out.push_back(TimedWord{wa.word, st, en});
    }
    return out;
}

std::vector<TimedSegment> build_segments(std::span<const TimedWord> words, bool no_space,
                                         std::string_view fallback_text, double total_seconds) {
    std::vector<TimedSegment> segs;
    if (words.empty()) {
        if (!fallback_text.empty()) {
            segs.push_back(TimedSegment{0, 0.0, round_centisecond(total_seconds), std::string(fallback_text)});
        }
        return segs;
    }

    constexpr double kPauseThreshold = 0.7;
    constexpr double kMaxSegDuration = 8.0;
    constexpr size_t kMaxSegWords = 18;

    size_t i = 0;
    int id = 0;
    while (i < words.size()) {
        const double start = words[i].start;
        std::string text;
        size_t count = 0;
        double end = words[i].end;
        while (i < words.size()) {
            if (count > 0 && (words[i].start - end > kPauseThreshold || words[i].end - start > kMaxSegDuration ||
                              count >= kMaxSegWords)) {
                break;
            }
            if (count > 0 && !no_space) text += ' ';
            text += words[i].word;
            end = words[i].end;
            ++count;
            const bool sentence_end = ends_sentence(words[i].word);
            ++i;
            if (sentence_end) break;
        }
        segs.push_back(TimedSegment{id++, start, end, std::move(text)});
    }
    return segs;
}

std::string format_srt(std::span<const TimedSegment> segments) {
    std::ostringstream os;
    for (size_t i = 0; i < segments.size(); ++i) {
        os << (i + 1) << "\n"
           << format_timestamp(segments[i].start, ',') << " --> " << format_timestamp(segments[i].end, ',') << "\n"
           << segments[i].text << "\n\n";
    }
    return os.str();
}

std::string format_vtt(std::span<const TimedSegment> segments) {
    std::ostringstream os;
    os << "WEBVTT\n\n";
    for (const TimedSegment& seg : segments) {
        os << format_timestamp(seg.start, '.') << " --> " << format_timestamp(seg.end, '.') << "\n"
           << seg.text << "\n\n";
    }
    return os.str();
}

}  // namespace xs::cohere_asr
