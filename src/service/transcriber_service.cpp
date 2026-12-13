#include "service/transcriber_service.h"

#include <algorithm>
#include <utility>

#include "models/config_util.h"
#include "tokenizer/model.h"
#include "tokenizer/normalizer.h"
#include "tokenizer/unicode.h"
#include "tokenizer/utf8.h"
#include "util/error.h"
#include "util/log.h"

namespace xs {
namespace {

bool is_ctc_ws(char32_t c) {
    return c == U' ' || c == U'\t' || c == U'\n' || c == U'\r' || c == U'\f' || c == U'\v' ||
           (c >= 0x1C && c <= 0x1F) || tok::utf8::is_whitespace(c);
}

bool is_ctc_num(char32_t c) { return tok::unicode::category(c) == tok::unicode::Category::kNumber; }

// Matches alignment_tokenizer's 3 regex pre-normalizers + Unicode casefold:
//   1. Collapse whitespace / [\x1C-\x1F]+ -> single ' '
//   2. Arabic decimal separator U+066B between numbers -> '.'
//   3. Drop Control/Punctuation/Symbol except '.' between numbers; casefold
std::string prenormalize_for_ctc(std::string_view word) {
    std::u32string raw;
    for (size_t pos = 0; pos < word.size(); pos += tok::utf8::char_length(word, pos)) {
        raw.push_back(tok::utf8::decode_at(word, pos));
    }
    std::u32string step1;
    bool prev_ws = false;
    for (char32_t c : raw) {
        if (is_ctc_ws(c)) {
            if (!prev_ws) step1.push_back(U' ');
            prev_ws = true;
        } else {
            step1.push_back(c);
            prev_ws = false;
        }
    }
    for (size_t i = 0; i < step1.size(); ++i) {
        if (step1[i] == 0x066B && i > 0 && i + 1 < step1.size() && is_ctc_num(step1[i - 1]) &&
            is_ctc_num(step1[i + 1])) {
            step1[i] = U'.';
        }
    }
    std::u32string step3;
    for (size_t i = 0; i < step1.size(); ++i) {
        const char32_t c = step1[i];
        if (c == U' ') {
            step3.push_back(c);
            continue;
        }
        if (c == U'.') {
            if (i > 0 && i + 1 < step1.size() && is_ctc_num(step1[i - 1]) && is_ctc_num(step1[i + 1])) {
                step3.push_back(U'.');
            }
            continue;
        }
        const auto cat = tok::unicode::category(c);
        if (cat == tok::unicode::Category::kLetter || cat == tok::unicode::Category::kMark ||
            cat == tok::unicode::Category::kNumber) {
            if (c == 0x00DF) {
                step3.push_back(U's');
                step3.push_back(U's');
            } else {
                tok::unicode::append_lowercase(c, step3);
            }
        }
    }
    size_t lo = 0, hi = step3.size();
    while (lo < hi && step3[lo] == U' ') ++lo;
    while (hi > lo && step3[hi - 1] == U' ') --hi;
    std::string utf8;
    for (size_t i = lo; i < hi; ++i) tok::utf8::append(utf8, step3[i]);
    return utf8;
}

class HfAlignEncoder final : public AlignEncoder {
public:
    HfAlignEncoder(std::unique_ptr<tok::Normalizer> spm_norm, std::unique_ptr<tok::Model> bpe, int32_t blank)
        : spm_norm_(std::move(spm_norm)), bpe_(std::move(bpe)), blank_id_(blank) {}

    int32_t blank_id() const override { return blank_id_; }

    std::vector<int32_t> encode_word(std::string_view word) const override {
        const std::string pre = prenormalize_for_ctc(word);
        if (pre.empty()) return {};
        const std::string normed = spm_norm_ ? spm_norm_->normalize(pre) : pre;
        if (normed.empty()) return {};
        std::vector<int32_t> ids;
        bpe_->tokenize(normed, ids);
        std::erase(ids, blank_id_);
        return ids;
    }

private:
    std::unique_ptr<tok::Normalizer> spm_norm_;
    std::unique_ptr<tok::Model> bpe_;
    int32_t blank_id_ = 14964;
};

class EmptyChatTemplate final : public chat::ChatTemplate {
public:
    std::string render(const nlohmann::json&, const nlohmann::json&, bool, const nlohmann::json&) const override {
        fail("chat templates do not apply to transcription models");
    }
};

}  // namespace

std::unique_ptr<AlignEncoder> load_align_encoder(const std::filesystem::path& path) {
    const nlohmann::json j = cfg::read_json(path);
    nlohmann::json seq = nlohmann::json::array();
    if (j.contains("normalizer") && j.at("normalizer").is_object()) {
        const auto& norm = j.at("normalizer");
        const auto add_if_supported = [&](const nlohmann::json& step) {
            if (!step.is_object()) return;
            const std::string type = step.value("type", "");
            if (type == "Precompiled" || type == "Prepend" || type == "Strip") {
                seq.push_back(step);
            } else if (type == "Replace" && step.contains("pattern") && step.at("pattern").is_object() &&
                       step.at("pattern").contains("String")) {
                seq.push_back(step);
            }
        };
        if (norm.value("type", "") == "Sequence" && norm.contains("normalizers") && norm.at("normalizers").is_array()) {
            for (const auto& step : norm.at("normalizers")) add_if_supported(step);
        } else {
            add_if_supported(norm);
        }
    }
    std::unique_ptr<tok::Normalizer> spm_norm;
    if (!seq.empty()) {
        spm_norm = tok::make_normalizer(nlohmann::json{{"type", "Sequence"}, {"normalizers", seq}});
    }
    auto bpe = tok::make_model(j.at("model"), /*byte_level=*/false);
    const auto bid = bpe->id("\xE2\x96\x81");
    const int32_t blank_id = bid.has_value() ? *bid : (bpe->id_limit() - 1);
    return std::make_unique<HfAlignEncoder>(std::move(spm_norm), std::move(bpe), blank_id);
}

TranscriberService::TranscriberService(std::unique_ptr<TranscriberModel> model, std::unique_ptr<Session> session,
                                       std::unique_ptr<tok::Tokenizer> tokenizer,
                                       std::unique_ptr<AlignEncoder> align_encoder, ModelCard card)
    : model_(std::move(model)),
      session_(std::move(session)),
      tokenizer_(std::move(tokenizer)),
      align_encoder_(std::move(align_encoder)),
      template_(std::make_unique<EmptyChatTemplate>()),
      card_(std::move(card)) {}

TranscriberService::~TranscriberService() = default;

std::unique_ptr<TranscriberService> TranscriberService::create(const std::filesystem::path& model_dir,
                                                               const std::string& backend_name,
                                                               SessionOptions session_options,
                                                               const std::string& model_id) {
    auto model = load_transcriber_model(model_dir);
    auto tokenizer = tok::Tokenizer::load(model_dir);
    const TranscriberModelSpec& spec = model->spec();
    std::unique_ptr<AlignEncoder> align_enc;
    if (!spec.alignment_tokenizer_path.empty() && std::filesystem::exists(spec.alignment_tokenizer_path)) {
        align_enc = load_align_encoder(spec.alignment_tokenizer_path);
    }

    if (session_options.max_context <= 0) session_options.max_context = spec.max_context;
    session_options.max_context = std::max(session_options.max_context, spec.max_context);

    auto backend = make_backend(backend_name);
    const std::vector<graph::Graph> progs = model->programs();
    std::vector<const graph::Graph*> ptrs;
    ptrs.reserve(progs.size());
    for (const auto& g : progs) ptrs.push_back(&g);
    auto session = backend->compile(ptrs, model->weights(), session_options);

    ModelCard card;
    card.id = model_id.empty() ? spec.id : model_id;
    card.arch = spec.arch;
    card.context_length = session_options.max_context;
    card.default_sampling = spec.default_sampling;
    card.stop_token_ids = spec.stop_token_ids;

    // Warm up with 1 second of silence so SYCL JIT compilation happens before /ready.
    TranscriptionRequest warm;
    warm.clip.sample_rate = 16000;
    warm.clip.samples.assign(16000, 0.0f);
    warm.max_tokens = 8;
    (void)model->transcribe(*session, *tokenizer, align_enc.get(), warm, {});
    log::info("transcriber service ready: ", card.id, " (", card.arch,
              align_enc ? ", word/segment timestamps enabled" : "", ")");

    return std::unique_ptr<TranscriberService>(new TranscriberService(
        std::move(model), std::move(session), std::move(tokenizer), std::move(align_enc), std::move(card)));
}

TranscriptionResult TranscriberService::transcribe(const TranscriptionRequest& request, const TextCallback& on_text) {
    std::lock_guard<std::mutex> lock(mutex_);
    return model_->transcribe(*session_, *tokenizer_, align_encoder_.get(), request, on_text);
}

class EmptyChatTemplate final : public chat::ChatTemplate {
public:
    std::string render(const nlohmann::json&, const nlohmann::json&, bool, const nlohmann::json&) const override {
        fail("chat templates do not apply to transcription models");
    }
};

}  // namespace xs
