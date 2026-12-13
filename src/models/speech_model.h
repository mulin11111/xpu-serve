#pragma once

// A text-to-speech model of the dual-autoregressive kind: a backbone that picks one token a frame of audio (codebook
// 0's code, or the end of the speech) over its prompt (the text, and a voice reference's frames), a code predictor
// that fills the frame's other codebooks one after another, and a codec that turns frames into samples and, for voice
// cloning, a reference clip into frames. The model builds the programs and lays out their inputs; the speech runtime
// (src/speech/) runs the frame loop, samples on the host and streams the codec's audio.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "graph/graph.h"
#include "io/safetensors.h"
#include "tensor/tensor.h"

namespace xs {
class Session;
namespace tok {
class Tokenizer;
}

// Sampling of a frame's codes: the backbone's token and the predictor's codes alike (vLLM-Omni's request fields).
struct SpeechSampling {
    float temperature = 1.0f;  // 0: the largest logit
    float top_p = 1.0f;
    int top_k = 0;                    // 0: all
    float repetition_penalty = 1.0f;  // over the backbone's candidates of the prompt's and the generated frames
    uint64_t seed = 0;
};

struct SpeechModelSpec {
    std::string id;    // display name, the checkpoint directory name by default
    std::string arch;  // e.g. "fish_s2"
    int sample_rate = 0;
    int64_t samples_per_frame = 0;
    int64_t codebooks = 0;                // codes a frame
    std::vector<int64_t> codebook_sizes;  // entries of each, codebook 0 first
    // The backbone's logits a frame: codebook 0's codes 0 .. codebook_sizes[0] - 1, then the end of the speech.
    int64_t candidates = 0;
    int64_t width = 0;                // the backbone's hidden state, which the predictor reads
    int64_t max_context = 0;          // backbone rows a request may take: its prompt and its frames
    int64_t default_max_frames = 0;   // a request's frames when it names no limit
    SpeechSampling sampling;          // a request's defaults (its seed when it names none)
    std::vector<std::string> voices;  // the model's own voices; "default" first
    // Voice cloning: the longest reference clip (seconds at sample_rate) the reference encoder takes; 0: no cloning.
    double max_reference_seconds = 0;
    // A voice per speaker: references for speakers 0 .. max_speakers - 1 in one prompt (0: one reference at most).
    int max_speakers = 0;
    int64_t latent_width = 0;  // the codec's rows between its two programs
    // The codec's audio program (codec_audio(rows)) runs over a window of latent rows a run; a row's samples are right
    // when the window holds at least `codec_halo` rows before it (or the utterance's first row): every layer is causal.
    int64_t codec_halo = 0;
    int64_t reference_frames = 0;   // the reference encoder's most frames (its clip zero-padded to them)
    int64_t reference_context = 0;  // the most rows a stage of it runs over through its KV slots
    std::string tokenizer_dir;      // the tokenizer's folder, relative to the model's
    bool non_autoregressive = false;  // true: single-pass synthesis via SpeechModel::synthesize() (e.g. Kokoro)
    bool native_speed = false;        // true: speed applied inside synthesis (no post-hoc time stretching)
};

// A voice reference in a prompt: speaker `speaker`'s transcript and the frames of its clip ([frames, codebooks]).
struct SpeechVoice {
    int speaker = 0;
    std::string_view text;
    std::span<const int32_t> codes;
};

// A request the model cannot take as it is (an unsupported control token in the text): the client's error, a 400.
struct SpeechRefused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Backbone input rows: a text row is a token; a frame's row is a token and its codes.
struct SpeechRows {
    std::vector<int32_t> ids;
    std::vector<int32_t> codes;  // `codebooks` a row, zeros at a text row
    std::vector<uint8_t> frame;  // 1 at a frame's row
    int64_t size() const { return static_cast<int64_t>(ids.size()); }
    int64_t text_tokens() const;
    int64_t frames() const { return size() - text_tokens(); }
};

class SpeechModel {
public:
    virtual ~SpeechModel() = default;
    virtual const SpeechModelSpec& spec() const = 0;
    virtual const WeightStore& weights() const = 0;

    // The programs of one session, in this order:
    //  kBackbone: rows [kT] through the backbone (KV slots), outputs "logits" [1, candidates] and "hidden"
    //    [1, width] of the step's last row;
    //  kPredictorFirst: a frame's first predictor step, the backbone's "hidden" and codebook 0's code, output
    //    "logits" [1, codebook_sizes[1]] (the predictor's KV slots, cut back to none before each frame);
    //  kPredictorNext: the next step, the code just picked (codebook j - 1's), output "logits" [1, codebook_sizes[j]];
    //  kCodecLatent: frames [kT] through the codec's first part (KV slots, positions from the utterance's first frame),
    //    output "latent" [T, latent_width];
    //  kPredictorFrame: a frame's predictor steps in one program, each code drawn on the device (graph.h Sample) from
    //    its row of "draws" [codebooks - 1, 4], output "codes" [codebooks - 1] i32 (codebooks 1 on); what
    //    kPredictorFirst and kPredictorNext give with those draws on the host, without a round trip a code.
    static constexpr size_t kBackbone = 0;
    static constexpr size_t kPredictorFirst = 1;
    static constexpr size_t kPredictorNext = 2;
    static constexpr size_t kCodecLatent = 3;
    static constexpr size_t kPredictorFrame = 4;
    virtual std::vector<graph::Graph> programs() const = 0;
    // The codec's audio part over a window of `rows` latent rows (more than codec_halo): input "latent" [rows,
    // latent_width], output "audio" [rows * samples_per_frame].
    virtual graph::Graph codec_audio(int64_t rows) const = 0;
    // The reference encoder (voice cloning only) as stages run one after another from an empty state, each fed by
    // reference_inputs (the clip, or the stage before's output "out"); the last outputs "codes" [frames, codebooks]
    // i32. Static stages run over the longest clip zero-padded, the others over the clip's own rows.
    virtual std::vector<graph::Graph> reference_encoder() const = 0;

    // The prompt of `text`, with voice references when cloning (speakers distinct, in increasing order; one at most
    // unless spec().max_speakers allows more). Throws SpeechRefused naming what the text cannot hold.
    virtual SpeechRows prompt(const tok::Tokenizer& tokenizer, std::string_view text,
                              std::span<const SpeechVoice> voices) const = 0;
    // The row of a generated frame (its codes, codebook 0's first).
    virtual void append_frame(SpeechRows& rows, std::span<const int32_t> codes) const = 0;
    // The backbone's inputs for rows [begin, end) of `rows` at positions begin, begin + 1, ...
    virtual void backbone_inputs(const SpeechRows& rows, int64_t begin, int64_t end, TensorMap& inputs) const = 0;
    // The predictor's: `hidden` [1, width] and codebook 0's code; then codebook `index - 1`'s code (index >= 2).
    virtual void predictor_first_inputs(const HostTensor& hidden, int32_t code0, TensorMap& inputs) const = 0;
    virtual void predictor_next_inputs(int64_t index, int32_t code, TensorMap& inputs) const = 0;
    // kPredictorFrame's: `hidden` [1, width], codebook 0's code and `draws` [codebooks - 1, 4].
    virtual void predictor_frame_inputs(const HostTensor& hidden, int32_t code0, HostTensor draws,
                                        TensorMap& inputs) const = 0;
    // The codec's first part over frames [begin, end) of `codes` (codebooks a frame), at positions begin, ...
    virtual void codec_latent_inputs(std::span<const int32_t> codes, int64_t begin, int64_t end,
                                     TensorMap& inputs) const = 0;
    // An audio program over `latent` [rows, latent_width].
    virtual void codec_audio_inputs(const HostTensor& latent, TensorMap& inputs) const = 0;
    // Stage `stage`'s inputs for a clip at sample_rate of `frames` frames (at most reference_frames): the clip for the
    // first, the stage before's "out" for the others.
    virtual void reference_inputs(size_t stage, std::span<const float> samples, const HostTensor* previous,
                                  int64_t frames, TensorMap& inputs) const = 0;

    // Non-autoregressive synthesis (when spec().non_autoregressive is true, e.g. Kokoro-82M).
    struct SynthesisResult {
        std::vector<float> audio;
        int64_t frames = 0;
        int64_t text_tokens = 0;
        double text_ms = 0;
        double prosody_ms = 0;
        double decoder_ms = 0;
        double first_audio_ms = 0;
    };
    virtual SynthesisResult synthesize(Session&, std::string_view, std::string_view, double, uint64_t,
                                       const std::function<bool(std::span<const float>)>&) const {
        throw std::runtime_error("speech model does not implement non-autoregressive synthesize()");
    }
};

// Reads <dir>/config.json and dispatches on model_type. Throws xs::Error naming unsupported models and features.
std::unique_ptr<SpeechModel> load_speech_model(const std::filesystem::path& dir);
std::vector<std::string> supported_speech_models();
// True when <dir> holds a text-to-speech model this build serves (its config.json's model_type).
bool is_speech_model(const std::filesystem::path& dir);

}  // namespace xs
