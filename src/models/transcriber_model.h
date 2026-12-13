#pragma once

// A dedicated encoder-decoder speech recognition model (e.g., Cohere Transcribe 2.0 / 2.0 Nano) that runs audio
// encoding, autoregressive decoding, and optional forced-alignment timestamps in one Session.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "engine/types.h"
#include "graph/graph.h"
#include "io/safetensors.h"

namespace xs {
class Session;
namespace tok {
class Tokenizer;
}

// Abstract CTC word encoder for forced-alignment heads (implemented in xs_service using xs_tokenizer).
class AlignEncoder {
public:
    virtual ~AlignEncoder() = default;
    virtual int32_t blank_id() const = 0;
    virtual std::vector<int32_t> encode_word(std::string_view word) const = 0;
};

struct TranscriberModelSpec {
    std::string id;
    std::string arch;
    int64_t max_context = 1024;
    SamplingParams default_sampling;
    std::vector<int32_t> stop_token_ids;
    bool supports_timestamps = false;
    std::filesystem::path alignment_tokenizer_path;  // empty if none
    std::vector<std::string> supported_languages;
};

class TranscriberModel {
public:
    virtual ~TranscriberModel() = default;
    virtual const TranscriberModelSpec& spec() const = 0;
    virtual const WeightStore& weights() const = 0;
    virtual std::vector<graph::Graph> programs() const = 0;
    virtual TranscriptionResult transcribe(Session& session, const tok::Tokenizer& tokenizer,
                                           const AlignEncoder* align_encoder, const TranscriptionRequest& request,
                                           const TextCallback& on_text) const = 0;
};

bool is_transcriber_model(const std::filesystem::path& dir);
std::unique_ptr<TranscriberModel> load_transcriber_model(const std::filesystem::path& dir);
std::vector<std::string> supported_transcriber_models();

}  // namespace xs
