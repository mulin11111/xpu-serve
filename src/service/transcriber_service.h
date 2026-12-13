#pragma once

// InferenceService backed by a dedicated TranscriberModel (e.g. Cohere Transcribe 2.0 / 2.0 Nano).
// Works transparently with both POST /v1/audio/transcriptions and WS /v1/realtime.

#include <filesystem>
#include <memory>
#include <mutex>
#include <string>

#include "backend/backend.h"
#include "chat/chat_template.h"
#include "engine/service.h"
#include "models/transcriber_model.h"
#include "tokenizer/tokenizer.h"

namespace xs {

// Loads a Hugging Face BPE alignment_tokenizer/tokenizer.json into an AlignEncoder.
std::unique_ptr<AlignEncoder> load_align_encoder(const std::filesystem::path& tokenizer_json_path);

class TranscriberService final : public InferenceService {
public:
    static std::unique_ptr<TranscriberService> create(const std::filesystem::path& model_dir,
                                                      const std::string& backend_name,
                                                      SessionOptions session_options,
                                                      const std::string& model_id = {});
    ~TranscriberService() override;

    const ModelCard& model() const override { return card_; }
    const tok::Tokenizer& tokenizer() const override { return *tokenizer_; }
    const chat::ChatTemplate& chat_template() const override { return *template_; }
    GenerateResult generate(const GenerateRequest&, const TokenCallback&) override {
        fail("model '", card_.id, "' is a speech transcription model; use POST /v1/audio/transcriptions");
    }
    bool transcribes() const override { return true; }
    bool supports_timestamps() const override { return model_->spec().supports_timestamps && align_encoder_ != nullptr; }
    TranscriptionResult transcribe(const TranscriptionRequest& request, const TextCallback& on_text) override;

private:
    TranscriberService(std::unique_ptr<TranscriberModel> model, std::unique_ptr<Session> session,
                       std::unique_ptr<tok::Tokenizer> tokenizer, std::unique_ptr<AlignEncoder> align_encoder,
                       ModelCard card);

    std::unique_ptr<TranscriberModel> model_;
    std::unique_ptr<Session> session_;
    std::unique_ptr<tok::Tokenizer> tokenizer_;
    std::unique_ptr<AlignEncoder> align_encoder_;
    std::unique_ptr<chat::ChatTemplate> template_;
    ModelCard card_;
    std::mutex mutex_;
};

}  // namespace xs
