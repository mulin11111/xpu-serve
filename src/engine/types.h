#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "audio/audio.h"
#include "engine/constraint.h"
#include "tensor/tensor.h"

namespace xs {

struct SamplingParams {
    float temperature = 1.0f;  // 0 = greedy
    int top_k = 0;             // 0 = off
    float top_p = 1.0f;        // 1 = off
    float min_p = 0.0f;        // 0 = off
    float repetition_penalty = 1.0f;  // 1 = off; applied to tokens of prompt + output
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    std::optional<uint64_t> seed;
};

// What a request's media item is: which of the model's encoders reads it.
enum class Modality : uint8_t { Image, Audio };
inline constexpr size_t kModalities = 2;
const char* modality_name(Modality m);  // "image", "audio"

// A token's rotary position on three axes (time, height, width): what a model with multimodal RoPE reads (Qwen's).
// Text, and media without positions of their own, take one position each, the same on all three: the token's index
// in the sequence, for every model whose media leave positions empty.
using RotaryPosition = std::array<int32_t, 3>;

// `n` tokens of text from position `start`: start + i on every axis.
inline std::vector<RotaryPosition> consecutive_positions(int64_t start, int64_t n) {
    std::vector<RotaryPosition> out(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const auto p = static_cast<int32_t>(start + i);
        out[static_cast<size_t>(i)] = {p, p, p};
    }
    return out;
}

// One run of an encoder program over (a part of) a media item: its inputs, and how many leading rows of its
// "embeddings" output are the item's (the rest pads the program's static shape).
struct EncoderRun {
    size_t program = 0;  // which of the encoder's programs runs it (MediaEncoder::programs)
    TensorMap inputs;
    int64_t rows = 0;
};

// One media item of a request (an image, an audio clip), preprocessed for the model's encoder of its modality.
struct MediaInput {
    Modality modality = Modality::Image;
    uint64_t key = 0;               // content hash of the decoded item; tells items apart in the prefix cache
    std::vector<EncoderRun> runs;   // in order: the item's rows are each run's leading `rows`, one after another
    int64_t num_tokens = 0;         // the rows of all runs = soft tokens the prompt holds for this item
    // Each soft token's position from the item's first (an image's (0, row, column)); empty: 0, 1, 2, ... on all
    // three axes. The token after the item takes one past the item's largest position on any axis.
    std::vector<RotaryPosition> positions;
    // When non-empty, what this item's placeholder expands to in the prompt instead of MediaEncoder::token_run(num_tokens)
    // (a tiled vision encoder whose prompt interleaves tile marker tokens between runs of soft tokens).
    std::vector<int32_t> prompt_tokens;
};

struct GenerateRequest {
    std::vector<int32_t> prompt;  // with every image's placeholder already expanded to its token run
    std::vector<MediaInput> media;  // in prompt order; item k fills the k-th run of soft tokens
    SamplingParams sampling;
    int max_new_tokens = 512;
    std::vector<int32_t> stop_token_ids;  // generation ends after emitting none of these (they are not passed on)
    // Where the next request's prompt is likely to depart from this one: a chat's messages end there, before the
    // generation prompt. A model with conv or recurrent state saves its state at that prompt position, so that a
    // prompt sharing the tokens up to it starts from there (decision 0029). 0: nowhere.
    int64_t snapshot_at = 0;
    // What the output must follow (engine/constraint.h); null: anything. A constrained request needs a stop token, the
    // only way its output can end once complete.
    std::shared_ptr<const OutputConstraint> constraint;
    // Each generated token's log-probability, with this many of the most likely tokens' beside it (TokenLogprobs);
    // -1: none. Such a request reads its rows' logits, not their argmax.
    int logprobs = -1;
};

// A generated token's log-probability and the most likely tokens' at its position (GenerateRequest::logprobs): the
// log-softmax of the row it came from, after the request's output constraint masked the row and before penalties,
// temperature and the sampler's cuts (vLLM's raw_logprobs). A masked token's is -infinity.
struct TokenLogprobs {
    float logprob = 0.0f;
    std::vector<std::pair<int32_t, float>> top;  // the most likely tokens, most likely first (ties: the lower id)
};

enum class FinishReason { Stop, Length, Cancelled, Error };

const char* finish_reason_name(FinishReason r);  // "stop", "length", "cancelled", "error"

struct GenerateStats {
    int prompt_tokens = 0;
    int cached_tokens = 0;  // prompt tokens reused from the KV state of the previous request
    int generated_tokens = 0;
    int media_encoded = 0;   // media items that ran through their encoder (not served from its cache)
    double encode_ms = 0.0;  // time in the media encoders, not part of prefill_ms
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    // Speculative decoding: verify rounds, drafts proposed, drafts the target accepted; of decode_ms, the time in the
    // drafter and in the verify steps.
    int spec_rounds = 0;
    int spec_drafted = 0;
    int spec_accepted = 0;
    double spec_draft_ms = 0.0;
    double spec_verify_ms = 0.0;
    // A constrained request: the rows its constraint masked (speculating, rejected ones too), and the time it took to
    // mask them and accept the tokens chosen.
    int constrained_rows = 0;
    double constraint_ms = 0.0;
    // Rows of its steps whose candidates (blocks::head_outputs) did not tell its token, so the run's logits were read
    // (a top-p or min-p cut past them).
    int rows_read_whole = 0;
    double prefill_tok_per_s() const { return prefill_ms > 0 ? (prompt_tokens - cached_tokens) * 1000.0 / prefill_ms : 0; }
    double decode_tok_per_s() const {
        return decode_ms > 0 && generated_tokens > 1 ? (generated_tokens - 1) * 1000.0 / decode_ms : 0;
    }
    // Tokens a round yields: the accepted drafts and the target's own.
    double tokens_per_round() const { return spec_rounds > 0 ? 1.0 + double(spec_accepted) / spec_rounds : 0; }
};

struct GenerateResult {
    FinishReason finish = FinishReason::Stop;
    std::vector<int32_t> tokens;  // generated tokens, stop token excluded
    GenerateStats stats;
    std::string error;  // set when finish == Error
};

// Adds `more` (another generation's) to `total`.
void accumulate(GenerateStats& total, const GenerateStats& more);

// A timed word or segment from forced alignment (OpenAI verbose_json / srt / vtt).
struct TimedWord {
    std::string word;
    double start = 0.0;  // seconds
    double end = 0.0;    // seconds
};

struct TimedSegment {
    int id = 0;
    double start = 0.0;  // seconds
    double end = 0.0;    // seconds
    std::string text;
};

// A speech recognition request (OpenAI's /v1/audio/transcriptions).
struct TranscriptionRequest {
    audio::Audio clip;              // decoded, at its own sample rate
    std::string language;           // an ISO 639-1 code or a language name; empty: the model detects it
    std::string prompt;             // context for the model (names, terms): its system turn
    std::string transcript_mode;    // "verbatim" (default) or "clean" (Cohere Transcribe 2.0)
    SamplingParams sampling;
    std::optional<int> max_tokens;  // per piece of audio; nullopt: the model's (Transcription::max_reply_tokens)
    bool want_word_timestamps = false;
    bool want_segment_timestamps = false;
};

struct TranscriptionResult {
    FinishReason finish = FinishReason::Stop;
    std::string error;     // when finish == Error
    std::string text;
    std::string language;  // as the model names it; pieces in other languages are listed in order, comma-separated
    double seconds = 0;    // of audio
    int pieces = 0;        // long audio is transcribed in pieces
    double align_ms = 0;   // time in alignment head + forced alignment DP (when timestamps requested)
    std::vector<TimedWord> words;
    std::vector<TimedSegment> segments;
    GenerateStats stats;   // summed over the pieces
};

// Receives transcript text as it decodes; returning false cancels.
using TextCallback = std::function<bool(std::string_view delta)>;


// Called on the engine thread for every generated token (stop tokens are not passed), with its log-probabilities when
// the request asked for them (null otherwise). Return false to stop generation (finish = Cancelled); the caller uses
// this for stop strings and client disconnects.
using TokenCallback = std::function<bool(int32_t token, const TokenLogprobs* logprobs)>;

}  // namespace xs
