#pragma once

// A model = config + weights + the step graph its architecture code builds. One implementation per architecture
// family (models/<arch>/); every size of the family is served by the same code.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/types.h"
#include "graph/graph.h"
#include "image/image.h"
#include "io/safetensors.h"
#include "tensor/tensor.h"

namespace xs {

namespace audio {
struct Audio;
}

struct ModelInfo {
    std::string arch;     // e.g. "gemma4"
    std::string id;       // display name, the model directory name by default
    int64_t vocab_size = 0;
    int64_t hidden_size = 0;      // width of a token embedding (and of an image soft token's row)
    // Width of a media item's rows when it is not hidden_size: an encoder fills the first columns of each and leaves
    // the rest 0 (Qwen3-Omni's: the image's merged features, then its features for the decoder's first layers).
    int64_t media_width = 0;
    int64_t max_position = 0;     // longest context the model supports
    std::string dialect;          // chat::make_output_parser dialect
    // An image's soft tokens attend to each other both ways (Gemma 4's use_bidirectional_attention "vision"): the
    // engine prefills each image's run of them in one step, never cut by a chunk.
    bool media_whole_steps = false;
    std::vector<int32_t> stop_token_ids;
    SamplingParams default_sampling;  // generation_config.json
};

// The encoder side of one input modality of a model: the encoder graph and the prompt layout of one item.
class MediaEncoder {
public:
    virtual ~MediaEncoder() = default;
    virtual Modality modality() const = 0;
    // The stateless programs an item's runs choose from (EncoderRun::program), compiled as one session: e.g. one
    // window of audio and several at once. A run's inputs are what the subclass's prepare() fills; each program's
    // output "embeddings" is [N, hidden] f32 whose first EncoderRun::rows rows are the item's soft tokens.
    virtual std::vector<const graph::Graph*> programs() const = 0;
    // A neutral item whose runs use every program: run once at load, so no request pays a program's first-run setup.
    virtual MediaInput warm_up_item() const = 0;
    // For an encoder whose runs each take as many tokens (kT) as rows they give and vary in size within its bounds
    // (a vision tower: a run an image, resized within the processor's pixel bounds): the fewest and the most rows a
    // run of `program` gives, which a service reserves device memory for at load, and the pixels a row stands for
    // (for messages). All 0 when no run is larger than the warm-up item's.
    struct RunRows {
        int64_t fewest = 0;
        int64_t most = 0;
        int64_t pixels = 0;
    };
    virtual RunRows run_rows(size_t program) const {
        (void)program;
        return {};
    }
    // The token the chat template renders once per item.
    virtual int32_t placeholder_token() const = 0;
    // What one placeholder becomes in the prompt for an item of `num_tokens` soft tokens.
    virtual std::vector<int32_t> token_run(int64_t num_tokens) const = 0;
    // The token at every soft-token position of a run.
    virtual int32_t soft_token() const = 0;
};

class VisionEncoder : public MediaEncoder {
public:
    Modality modality() const final { return Modality::Image; }
    MediaInput warm_up_item() const override;  // a gray 768 x 768 image
    // Decoded pixels -> encoder runs and soft-token count (key is left for the caller). Throws xs::Error for an
    // image the model cannot take.
    virtual MediaInput prepare(const image::Image& img) const = 0;
};

class AudioEncoder : public MediaEncoder {
public:
    Modality modality() const final { return Modality::Audio; }
    MediaInput warm_up_item() const override;  // a second of silence at 16 kHz
    // A decoded clip at its own sample rate (the encoder brings it to the rate it reads) -> encoder runs and
    // soft-token count (key is left for the caller). Throws xs::Error for a clip the model cannot take.
    virtual MediaInput prepare(const audio::Audio& clip) const = 0;
};

// A drafter that proposes one token a run (an MTP head, an assistant): the target's prefill and verify programs
// scatter their hidden rows into a per-row session buffer at the rows of input "hidden_at" ([-1] dropped), and
// Speculation::draft_graph gathers each pair's hidden row from "hidden_at", runs it with the token at i + 1, gives
// "logits" [1, n] (over the vocabulary, or over I32 "candidates" [n]), and scatters its own next hidden row to
// "next_at" ([1] i32, -1 dropped). Speculation::batch_draft_graph gives logits (and candidates [rows, n]) for every
// row and scatters its next rows to "next_at" ([kT] i32).
class ChainDrafting {
public:
    virtual ~ChainDrafting() = default;
    // Rows the buffer holds per sequence (at least 3: draft_ring() - 2 target slots plus 2 chained-draft slots) and
    // how many sequences it holds.
    virtual int64_t draft_ring() const = 0;
    virtual int64_t draft_sequences() const { return 1; }
    // Target inputs for a prefill or verify run: each row's slot in the buffer (hidden_at [T] i32, -1 dropped).
    virtual void prepare_target_rows(std::span<const int32_t> hidden_at, TensorMap& inputs) const {
        inputs["hidden_at"] = HostTensor::from_vector(
            DType::I32, {static_cast<int64_t>(hidden_at.size())},
            std::vector<int32_t>(hidden_at.begin(), hidden_at.end()));
    }
    // Inputs of the draft (or batch draft) graph. depth 0: the pairs (each token with its hidden row at hidden_at[i]),
    // positions[i] the target's rotary position of row i (Model::prepare_positioned_inputs's), and `embeddings` empty
    // or one entry per token: the row that replaced that token's embedding in the target (an image's soft token), or
    // nullptr. depth d > 0: one chained step, the d-th draft after the last pair, whose position positions[0] is, from
    // the token drafted before it and its hidden row at hidden_at[0] (`embeddings` empty). `next_at`: [1] for
    // draft_graph (where the last pair's next row scatters, -1 dropped), or [tokens.size()] for batch_draft_graph.
    virtual void prepare_draft(std::span<const int32_t> tokens, std::span<const int32_t> hidden_at,
                               std::span<const int32_t> next_at, std::span<const RotaryPosition> positions,
                               std::span<const float* const> embeddings, int depth, TensorMap& inputs) const = 0;
    // The drafter keeps its own KV over the sequence: every pair goes through it once, in order (catching up on
    // the pairs a verify accepted). Otherwise a round starts from the last pair alone.
    virtual bool drafter_keeps_state() const = 0;
};

// A drafter that proposes a block in one run (DFlash, DSpine, DSpark): block_drafts() tokens after a pending one. The
// target's prefill and verify programs append what the drafter reads of them to state slots of its own (they count
// the same tokens as the target's), and Speculation::draft_graph, fed the pending token at its position, appends its
// block to those slots; the engine cuts them back after the run. What a drafter reads of the last token alone goes
// through the host instead (target_rows). It gives "drafts" [n] i32, or
// "candidates" [n, K] i32 with "scores" [n, K, K] f32: scores[i][j][k] ranks candidate k of draft i given that draft
// i - 1 was its candidate j (row j = 0 for the first draft), and the drafts follow the best of each row in turn.
class BlockDrafting {
public:
    virtual ~BlockDrafting() = default;
    virtual int64_t block_drafts() const = 0;
    // Inputs of the draft graph for the block after `token`, which sits at `position`.
    virtual void prepare_block(int32_t token, int64_t position, TensorMap& inputs) const = 0;
    // Outputs of the target's prefill and verify programs that the draft graph takes as inputs of the same names,
    // [1, width] each: the row of the last token the target kept. A verify gives a row per token; a prefill may give
    // its last token's alone. When single_forward() is true, the target instead outputs a mask canvas [block_size,
    // width] and the drafter slices block_drafts() rows starting at accepted + 1 (0 after prefill) for the draft head.
    virtual std::span<const std::string> target_rows() const { return {}; }
    virtual void prepare_target(int64_t /*start*/, int64_t /*n*/, bool /*prefill*/, TensorMap& /*inputs*/) const {}
    virtual bool single_forward() const { return false; }
};

// Speculative decoding with a model's drafter (an MTP head in the checkpoint, an assistant or a block drafter beside
// it): the programs it adds to the step graph. The engine compiles them into the step graph's session after it, in
// the order prefill, verify, draft (engine/spec/drafter.h); they share its weights by name and its state slots by
// label.
class Speculation {
public:
    virtual ~Speculation() = default;
    // The target with "logits" of the last row: a prefill chunk.
    virtual const graph::Graph& prefill_graph() const = 0;
    // The target with "logits" of every row: verifying a pending token and its drafts.
    virtual const graph::Graph& verify_graph() const = 0;
    // The drafter's program: what it takes and gives is its way of drafting, exactly one of the two below.
    virtual const graph::Graph& draft_graph() const = 0;
    // A chain drafter's program over the next pairs of several sequences, a segment each (Graph::allow_segments), its
    // outputs of every row ("logits" [rows, n], "candidates" [rows, n] when it picks among a shortlist, "hidden"): the
    // drafts of several requests in one run. Null when the model was loaded without LoadOptions::batch, or its drafter
    // reads across sequences (an assistant reads its target's KV).
    virtual const graph::Graph* batch_draft_graph() const { return nullptr; }
    virtual const ChainDrafting* chain() const { return nullptr; }
    virtual const BlockDrafting* block() const { return nullptr; }
    // What drafts: "mtp", "assistant", "dflash", "dflash2", "dspine", "dspark".
    virtual std::string_view drafter_name() const = 0;
    // The prefix a drafter checkpoint beside the model (LoadOptions::drafter) has its weights under in
    // Model::weights(); empty when the drafter is the checkpoint's own.
    virtual std::string_view drafter_weights() const { return {}; }
};

// What a speech recognition model adds (OpenAI's /v1/audio/transcriptions): its audio is one chat turn the model
// answers with a transcript in its own format. The service cuts long audio, renders the turn, generates, and reads the
// reply through this.
class Transcription {
public:
    virtual ~Transcription() = default;
    // Audio longer than this is cut, at quiet points, into pieces transcribed one after another.
    virtual double max_piece_seconds() const = 0;
    // A piece's reply stops after this many tokens: where a model that fell into repeating itself ends.
    virtual int max_reply_tokens() const = 0;
    // Prompt tokens a second of audio takes. With max_reply_tokens(), how long a piece a context of N tokens holds.
    virtual double audio_tokens_per_second() const = 0;
    // The text after the chat template's generation prompt that has the model write in `language` (an ISO 639-1
    // code or a language name, case-insensitive), or "" when `language` is empty (the model detects it). Throws
    // xs::Error naming a language the model does not know.
    virtual std::string language_prefix(std::string_view language) const = 0;
    struct Transcript {
        std::string language;  // as the model names it; empty when it did not say
        std::string text;
    };
    // The transcript in a reply that followed `prefix` (language_prefix()'s). With `finished` false the reply is still
    // growing: text the model may yet turn into its header is held back; with `finished` true it is the model's final
    // text, cleaned as its reference code cleans it.
    virtual Transcript parse(std::string_view prefix, std::string_view reply, bool finished) const = 0;
};

class Model {
public:
    virtual ~Model() = default;
    virtual const ModelInfo& info() const = 0;
    virtual const graph::Graph& graph() const = 0;
    virtual const WeightStore& weights() const = 0;
    // Fills every graph input for a step that feeds `tokens` at absolute positions start_pos, start_pos + 1, ...
    // `embeddings` is empty, or holds one entry per token: a row of the model's hidden size that replaces that
    // token's embedding (an image's soft token), or nullptr for an ordinary token.
    virtual void prepare_inputs(std::span<const int32_t> tokens, int64_t start_pos,
                                std::span<const float* const> embeddings, TensorMap& inputs) const = 0;
    // The engine's call: `start` the cache position of tokens[0], and each fed token's rotary position too
    // (MediaInput::positions). A model whose RoPE reads them on three axes overrides it; the default is for one
    // position a token, positions[i] = start + i on every axis, which is all such a model is ever given.
    virtual void prepare_positioned_inputs(std::span<const int32_t> tokens, int64_t start,
                                           std::span<const RotaryPosition> positions,
                                           std::span<const float* const> embeddings, TensorMap& inputs) const;
    // How many of a sequence's tokens before a step the step's inputs read: Qwen4's n-gram embedding hashes each token
    // with the ones before it. 0 for most models.
    virtual int64_t token_history() const { return 0; }
    // The engine's call for a step of one sequence: prepare_positioned_inputs, with `history` the last token_history()
    // tokens before the step (fewer at the sequence's start, none before position 0; -1 for a media item's row).
    virtual void prepare_step_inputs(std::span<const int32_t> history, std::span<const int32_t> tokens, int64_t start,
                                     std::span<const RotaryPosition> positions,
                                     std::span<const float* const> embeddings, TensorMap& inputs) const {
        (void)history;
        prepare_positioned_inputs(tokens, start, positions, embeddings, inputs);
    }
    // Null for a text-only model, or when vision was not loaded.
    virtual const VisionEncoder* vision() const { return nullptr; }
    // Null for a model that takes no audio.
    virtual const AudioEncoder* audio() const { return nullptr; }
    // The encoder of `m`: vision() or audio().
    const MediaEncoder* encoder(Modality m) const;
    // Null unless the model transcribes speech (it then has an audio() encoder).
    virtual const Transcription* transcription() const { return nullptr; }
    // Weights the model reads on the host one row at a time (embedding tables kept out of device memory, like Gemma
    // 4's per-layer embeddings). They never appear in a graph, so convert asks for them here; they may be Q8 / Q4.
    virtual std::vector<std::string> host_tables() const { return {}; }
    // Null unless the model was loaded with LoadOptions::speculation and has a drafter.
    virtual const Speculation* speculation() const { return nullptr; }
    // The step graph with "logits" and "argmax" of every row, allowing segments (Graph::allow_segments): one decode
    // step of several requests at once. Null unless the model was loaded with LoadOptions::batch.
    virtual const graph::Graph* batch_graph() const { return nullptr; }
};

struct LoadOptions {
    bool vision = true;        // load the vision encoder when the checkpoint has one
    // The most pixels an image is resized to, below the checkpoint's own bound (0: the checkpoint's), for an image
    // processor that sizes by pixel count (Qwen3-VL's); a model whose processor does not is refused it by name.
    int64_t image_max_pixels = 0;
    bool speculation = false;  // build the speculative decoding programs when the model has a drafter
    // Serving several requests at once: build batch_graph(), and let the verify graph take segments (the speculative
    // rounds of several requests verified as one step).
    bool batch = false;
    // A drafter checkpoint beside the model, for speculation: a Gemma 4 assistant, a block drafter (DFlash, DSpine).
    std::filesystem::path drafter;
    // A drafter that reads the target's head (an MTP head or a block drafter) picks among this many of its rows,
    // chosen by a one-bit sketch of the head and re-scored exactly (blocks::shortlist_head[_rows]); 0: reads the
    // whole head.
    int64_t draft_shortlist = 64;
    // The drafts a round will ask for, when known (0: the drafter's own count): a block drafter runs no more rows than
    // these and the pending token.
    int64_t drafts = 0;
    // The longest sequence the model's sessions will hold (0: unknown). A model may build simpler programs that are
    // exact within it: Qwen4's sparse attention is causal attention until a query may pick past its budget.
    int64_t max_context = 0;
    // A target program's rows also give this many candidates each (blocks::head_outputs: their largest logits, their
    // sums and a draw, from the input "draws"), what the engine's sampler reads in place of a row; 0: none.
    int64_t candidates = 0;
    // Sequences in flight (EngineOptions::sequences) and longest target step (EngineOptions::prefill_chunk, 0: default)
    // for a chain drafter's per-row device buffer.
    int64_t sequences = 1;
    int64_t prefill_chunk = 0;
};

// Per-sequence row count of a chain drafter's session buffer: target slots plus 2 ping-pong chained-draft slots.
inline int64_t chain_draft_ring(const LoadOptions& o, bool keeps_state) {
    if (!keeps_state) return std::max<int64_t>(o.drafts + 2, 16) + 2;
    const int64_t chunk = o.prefill_chunk > 0 ? o.prefill_chunk
                        : o.max_context > 0   ? std::min<int64_t>(o.max_context, 1024)
                                              : 1024;
    return std::max<int64_t>({chunk + 1, o.drafts + 2, 16}) + 2;
}

// The outputs of a target program's candidates (LoadOptions::candidates; graph.h Candidates' four, in order).
inline constexpr const char* kCandidateOutputs[] = {"head_values", "head_ids", "head_sums", "head_drawn"};

// Reads <dir>/config.json and dispatches on model_type. Throws xs::Error naming unsupported architectures.
std::unique_ptr<Model> load_model(const std::filesystem::path& dir, const LoadOptions& options = {});
std::vector<std::string> supported_model_types();

}  // namespace xs
