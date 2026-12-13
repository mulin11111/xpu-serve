#pragma once

// The speech runtime: one text-to-speech model (models/speech_model.h) on a device. It lays out the prompt (a voice
// reference's clip encoded to frames first), runs the backbone over it, then the frame loop: the backbone's token
// sampled on the host (the end of the speech stops it), the code predictor's codes one after another, the frame's row
// back into the backbone. The codec turns frames into samples as they come: its first part over the new frames
// (through KV slots), its audio part over windows of latent rows that reach back over its receptive field, so audio
// made in pieces is the audio made at once. Calls run one at a time.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "models/speech_model.h"

namespace xs {
namespace tok {
class Tokenizer;
}

struct SpeechRunnerOptions {
    std::string backend = "sycl";
    SessionOptions session;              // the backbone's and the predictor's device and precision
    DType codec_precision = DType::F32;  // the codec decoder's
    DType reference_precision =
        DType::F32;           // the reference encoder's (its nearest codebook entries move with rounding)
    std::string model_id;     // what /v1/models calls it; empty: the model directory's name
    int64_t max_context = 0;  // backbone rows a request may take (prompt and frames); 0: the model's limit
    // Frames the codec turns into audio a run (its window: these and the receptive field before them), so the frames
    // each piece of a streamed reply holds. A piece must be made before the one before it has played: n frames cost n
    // backbone and predictor steps plus a codec run, and the first piece's audio covers the second's making.
    int64_t chunk_frames = 16;
    // A frame's predictor steps as one program, the codes drawn on the device from the host sampler's stream
    // (SpeechModel::kPredictorFrame); false: a program a step and the draws on the host (a round trip a code).
    bool predictor_on_device = true;
};

// A voice to clone for speaker `speaker` (<|speaker:N|> in the text): its transcript and either a clip (samples at any
// rate, mono) or its frames already encoded.
struct SpeechReference {
    int speaker = 0;
    std::string text;
    std::vector<float> samples;
    int sample_rate = 0;
    std::vector<int32_t> codes;  // [frames, codebooks]; used when not empty
    // What SpeechService keeps the clip's frames under (an uploaded voice's); empty: the clip's content.
    std::string cache_key;
};

struct SpeechRequest {
    std::string text;
    std::string voice;                            // built-in voice name (empty or "default": model default)
    double speed = 1.0;                           // native speaking speed when spec().native_speed is true
    std::span<const SpeechReference> references;  // speakers distinct, in increasing order
    SpeechSampling sampling;
    int64_t max_frames = 0;  // 0: the model's default
};

struct SpeechTiming {
    double reference_ms = 0;    // encoding the reference clip
    double prefill_ms = 0;      // the prompt through the backbone
    double generate_ms = 0;     // the frame loop (backbone, predictor and sampling)
    double backbone_ms = 0;     // of which the backbone's steps over the frames
    double predictor_ms = 0;    // and the code predictor's
    double codec_ms = 0;        // the codec, all pieces
    double first_audio_ms = 0;  // from the call's start until the first samples went to the sink
    double total_ms = 0;
};

struct SpeechResult {
    std::vector<float> audio;    // mono at the model's sample rate
    std::vector<int32_t> codes;  // the frames' codes [frames, codebooks]
    int64_t frames = 0;
    int64_t text_tokens = 0;  // of the prompt's text rows
    int64_t reference_frames = 0;
    bool truncated = false;  // stopped at max_frames or the context before the model ended the speech
    SpeechTiming timing;
};

// Takes each piece of audio as it is made, in order; false stops the generation (the client went away).
using AudioSink = std::function<bool(std::span<const float> samples)>;

class SpeechRunner {
public:
    static std::unique_ptr<SpeechRunner> create(const std::filesystem::path& dir, const SpeechRunnerOptions& options);
    ~SpeechRunner();
    SpeechRunner(const SpeechRunner&) = delete;
    SpeechRunner& operator=(const SpeechRunner&) = delete;

    const SpeechModelSpec& spec() const { return spec_; }
    const tok::Tokenizer& tokenizer() const { return *tokenizer_; }

    // A generation. Throws SpeechRefused for what the request cannot ask (the text, a reference too long, more frames
    // than the context holds), xs::Error for the rest. With a sink the audio also goes to it in pieces as it is made.
    SpeechResult generate(const SpeechRequest& request, const AudioSink& sink = {});
    // A clip (mono, any rate) as the model's frames [frames, codebooks]: what a voice reference reads.
    std::vector<int32_t> encode_reference(std::span<const float> samples, int sample_rate, double* ms = nullptr);
    // The frames' audio, decoded at once (codes [frames, codebooks]).
    std::vector<float> decode(std::span<const int32_t> codes);
    // Generations that compile and warm the programs a request uses. Returns their ms.
    double warm_up();

private:
    SpeechRunner() = default;
    struct Codec;
    Session& reference_session();

    std::unique_ptr<SpeechModel> model_;
    SpeechModelSpec spec_;
    std::unique_ptr<tok::Tokenizer> tokenizer_;
    std::unique_ptr<Backend> backend_;
    SpeechRunnerOptions options_;
    std::unique_ptr<Session> lm_;         // backbone, predictor's first and next steps
    std::unique_ptr<Session> codec_;      // codec latent, codec audio
    std::unique_ptr<Session> reference_;  // the reference encoder's stages, compiled on first use
    int64_t codec_window_ = 0;            // rows of the codec's audio runs
    size_t reference_stages_ = 0;
};

}  // namespace xs
