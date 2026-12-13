#include <algorithm>

#include "audio/audio.h"
#include "models/bert/bert.h"
#include "models/clef/clef.h"
#include "models/cohere_asr/cohere_asr.h"
#include "models/d1/d1.h"
#include "models/common/sentence_transformers.h"
#include "models/config_util.h"
#include "models/decision.h"
#include "models/embedding.h"
#include "models/fish_s2/fish_s2.h"
#include "models/gemma4/gemma4.h"
#include "models/granite_docling/granite_docling.h"
#include "models/ideogram4_6/ideogram4_6.h"
#include "models/image_model.h"
#include "models/kokoro/kokoro.h"
#include "models/laya/laya.h"
#include "models/inkling2/inkling2.h"
#include "models/lfm3/lfm3.h"
#include "models/llama/llama.h"
#include "models/model.h"
#include "models/nomic_bert/nomic_bert.h"
#include "models/pi05/pi05.h"
#include "models/smolvla/smolvla.h"
#include "models/policy.h"
#include "models/pplx_decider/pplx_decider.h"
#include "models/qwen3/qwen3.h"
#include "models/qwen3_5/qwen3_5.h"
#include "models/qwen3_asr/qwen3_asr.h"
#include "models/qwen3_omni/qwen3_omni.h"
#include "models/qwen_image/qwen_image.h"
#include "models/speech_model.h"
#include "models/transcriber_model.h"
#include "models/zaya/zaya.h"
#include "util/error.h"

namespace xs {

namespace {

bool is_embedding_type(const std::string& type) {
    const std::vector<std::string> types = supported_embedding_models();
    return std::find(types.begin(), types.end(), type) != types.end();
}

}  // namespace

void Model::prepare_positioned_inputs(std::span<const int32_t> tokens, int64_t start,
                                      std::span<const RotaryPosition> positions,
                                      std::span<const float* const> embeddings, TensorMap& inputs) const {
    XS_CHECK(positions.size() == tokens.size(), positions.size(), " positions for ", tokens.size(), " tokens");
    for (size_t i = 0; i < positions.size(); ++i) {
        const int32_t p = static_cast<int32_t>(start + static_cast<int64_t>(i));
        XS_CHECK(positions[i] == (RotaryPosition{p, p, p}), info().id, " reads one position a token, but token ", i,
                 " of the step is at (", positions[i][0], ", ", positions[i][1], ", ", positions[i][2], ")");
    }
    prepare_inputs(tokens, start, embeddings, inputs);
}

MediaInput VisionEncoder::warm_up_item() const {
    image::Image gray;
    gray.width = gray.height = 768;
    gray.rgb.assign(static_cast<size_t>(gray.width * gray.height * 3), 128);
    return prepare(gray);
}

MediaInput AudioEncoder::warm_up_item() const {
    audio::Audio silence;
    silence.sample_rate = 16000;
    silence.samples.assign(16000, 0.0f);
    return prepare(silence);
}

const MediaEncoder* Model::encoder(Modality m) const {
    switch (m) {
        case Modality::Image: return vision();
        case Modality::Audio: return audio();
    }
    return nullptr;
}

std::vector<std::string> supported_model_types() {
    return {"gemma4",      "gemma4_text",  "gemma4_unified", "granite_docling", "inkling2_loop", "lfm3",
            "llama",       "nanbeige",     "qwen3",          "qwen3_moe",       "qwen3_5",       "qwen3_5_text",
            "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_asr",  "qwen3_omni_moe",  "qwen4_moe",     "qwen4_moe_text",
            "sensenova_loop", "zaya"};
}

std::unique_ptr<Model> load_model(const std::filesystem::path& dir, const LoadOptions& options) {
    if (!std::filesystem::is_directory(dir)) fail("model directory '", dir.string(), "' does not exist");
    const auto config = cfg::read_json(dir / "config.json");
    const std::string type = cfg::get_string(config, "model_type", "config.json");
    // Inkling 2's released checkpoints are quantized their own way, which its loader checks.
    if (type != "inkling2_loop") cfg::check_quantization(config);
    // A block drafter's config names the model type of its layers (DFlash's: qwen3), not a model of its own.
    if (config.contains("dflash_config")) {
        fail("'", dir.string(), "' is a block drafter checkpoint: it drafts for the model it was trained with ",
             "(--drafter beside that model; convert --target)");
    }
    if (options.image_max_pixels > 0 && type != "qwen3_omni_moe" && type != "qwen4_moe") {
        fail("--image-max-pixels: ", type, "'s images are not sized by a pixel budget (Qwen3-VL's processor is)");
    }
    if (type == "gemma4" || type == "gemma4_text" || type == "gemma4_unified") {
        return gemma4::load(dir, config, options);
    }
    if (type == "granite_docling") return granite_docling::load(dir, config, options);
    if (type == "qwen3_5" || type == "qwen3_5_text" || type == "qwen3_5_moe" || type == "qwen3_5_moe_text" ||
        type == "sensenova_loop" || type == "qwen4_moe" || type == "qwen4_moe_text") {
        return qwen3_5::load(dir, config, options);
    }
    if (type == "lfm3") return lfm3::load(dir, config, options);
    if (type == "llama" || type == "nanbeige") return llama::load(dir, config, options);
    if (type == "qwen3" || type == "qwen3_moe") return qwen3::load(dir, config, options);
    if (type == "inkling2_loop") return inkling2::load(dir, config, options);
    if (type == "qwen3_asr") return qwen3_asr::load(dir, config, options);
    if (type == "qwen3_omni_moe") return qwen3_omni::load(dir, config, options);
    if (type == "zaya") return zaya::load(dir, config, options);
    if (is_embedding_type(type)) {
        fail("model_type '", type, "' is served as an embedding model, from a sentence-transformers checkpoint ",
             "(modules.json with a Pooling module); '", dir.string(), "' has none");
    }
    std::string list;
    for (const auto& t : supported_model_types()) list += (list.empty() ? "" : ", ") + t;
    fail("model_type '", type, "' is not supported (supported: ", list, ")");
}

ModelKind model_kind(const std::filesystem::path& dir) {
    // Laya and Julia-1 keep their encoder's config.json in a folder; Laya's variants have none at the top.
    if (laya::is_checkpoint(dir)) return ModelKind::Decision;
    // A diffusers pipeline keeps a config.json per component and model_index.json at the top.
    if (is_image_pipeline(dir)) return ModelKind::Image;
    if (is_speech_model(dir)) return ModelKind::Speech;
    if (is_transcriber_model(dir)) return ModelKind::Transcription;
    const auto config = cfg::read_json(dir / "config.json");
    // LeRobot policies name their type under "type"; Hugging Face models under "model_type".
    if (config.contains("type") && !config.contains("model_type")) return ModelKind::Policy;
    // An embedding model is an encoder that sentence-transformers pools (modules.json).
    if (config.contains("model_type") && config.at("model_type").is_string() &&
        is_embedding_type(config.at("model_type").get<std::string>()) && st::has_pooling(dir)) {
        return ModelKind::Embedding;
    }
    // A decision model's config.json is its decoder's: the head beside it tells, or the architecture it names (d1).
    return clef::is_checkpoint(dir) || pplx_decider::is_checkpoint(dir) || d1::is_checkpoint(dir)
               ? ModelKind::Decision
               : ModelKind::Language;
}

const char* question_type_name(QuestionType type) {
    switch (type) {
        case QuestionType::Noul: return "noul";
        case QuestionType::Choice: return "choice";
        case QuestionType::Score: return "score";
    }
    return "?";
}

std::vector<std::string> supported_decision_models() {
    return {"clef", "d1", "pplx_decider", "laya", "julia"};
}

std::unique_ptr<DecisionModel> load_decision_model(const std::filesystem::path& dir,
                                                   const DecisionLoadOptions& options) {
    if (!std::filesystem::is_directory(dir)) fail("model directory '", dir.string(), "' does not exist");
    const auto unpacked = [&] {
        if (options.set_size) fail("'", dir.string(), "' reads no questions packed after a state: a set size is d1's");
    };
    if (laya::is_checkpoint(dir)) {
        unpacked();
        return laya::load(dir);
    }
    const auto config = cfg::read_json(dir / "config.json");
    cfg::check_quantization(config);
    if (d1::is_checkpoint(dir)) return d1::load(dir, config, options);
    unpacked();
    if (clef::is_checkpoint(dir)) return clef::load(dir, config);
    if (pplx_decider::is_checkpoint(dir)) return pplx_decider::load(dir, config);
    std::string list;
    for (const auto& t : supported_decision_models()) list += (list.empty() ? "" : ", ") + t;
    fail("'", dir.string(), "' is not a decision model this build serves (", list, ")");
}

const char* pooling_name(Pooling pooling) {
    switch (pooling) {
        case Pooling::Mean: return "mean";
        case Pooling::Cls: return "cls";
    }
    return "?";
}

std::vector<std::string> supported_embedding_models() {
    return {"bert", "nomic_bert"};
}

std::unique_ptr<EmbeddingModel> load_embedding_model(const std::filesystem::path& dir) {
    if (!std::filesystem::is_directory(dir)) fail("model directory '", dir.string(), "' does not exist");
    const auto config = cfg::read_json(dir / "config.json");
    const std::string type = cfg::get_string(config, "model_type", "config.json");
    cfg::check_quantization(config);
    if (!is_embedding_type(type)) {
        std::string list;
        for (const auto& t : supported_embedding_models()) list += (list.empty() ? "" : ", ") + t;
        fail("model_type '", type, "' is not an embedding model this build serves (supported: ", list, ")");
    }
    const st::Pipeline pipeline = st::read_pipeline(dir);
    if (type == "bert") return bert::load(dir, config, pipeline);
    return nomic_bert::load(dir, config, pipeline);
}

std::vector<std::string> supported_policy_types() { return {"pi05", "smolvla"}; }

std::unique_ptr<Policy> load_policy(const std::filesystem::path& dir) {
    if (!std::filesystem::is_directory(dir)) fail("policy directory '", dir.string(), "' does not exist");
    const auto config = cfg::read_json(dir / "config.json");
    const std::string type = cfg::get_string(config, "type", "config.json");
    if (type == "pi05") return pi05::load(dir, config);
    if (type == "smolvla") return smolvla::load(dir, config);
    std::string list;
    for (const auto& t : supported_policy_types()) list += (list.empty() ? "" : ", ") + t;
    fail("policy type '", type, "' is not supported (supported: ", list, ")");
}

std::vector<CompanionFile> missing_companion_files(const std::filesystem::path& dir) {
    const std::filesystem::path config = dir / "config.json";
    if (!std::filesystem::exists(config) || std::filesystem::exists(dir / "tokenizer.json")) return {};
    const auto j = cfg::read_json(config);
    if (!j.is_object()) return {};
    if (j.value("type", "") == "pi05") return {{"google/paligemma-3b-pt-224", "tokenizer.json"}};
    // SmolVLA tokenizes with its VLM's tokenizer (vlm_model_name, a Hugging Face repository)
    if (j.value("type", "") == "smolvla" && j.contains("vlm_model_name") && j.at("vlm_model_name").is_string()) {
        return {{j.at("vlm_model_name").get<std::string>(), "tokenizer.json"}};
    }
    return {};
}

std::vector<int> Policy::camera_indices(const Observation& obs) const {
    const auto& cams = spec().cameras;
    std::vector<int> out;
    for (const auto& [name, img] : obs.cameras) {
        const auto it = std::find_if(cams.begin(), cams.end(), [&](const CameraSpec& c) { return c.name == name; });
        if (it == cams.end()) {
            std::string known;
            for (const auto& c : cams) known += (known.empty() ? "" : ", ") + c.name;
            fail("camera '", name, "' is not one of the policy's (", known, ")");
        }
        const int index = static_cast<int>(it - cams.begin());
        XS_CHECK(std::find(out.begin(), out.end(), index) == out.end(), "camera '", name, "' appears twice");
        out.push_back(index);
    }
    XS_CHECK(!out.empty(), "an observation needs at least one camera");
    std::sort(out.begin(), out.end());
    return out;
}

const char* image_component_name(ImageComponent c) {
    switch (c) {
        case ImageComponent::TextEncoder: return "text_encoder";
        case ImageComponent::Denoiser: return "transformer";
        case ImageComponent::Decoder: return "vae";
    }
    return "?";
}

int64_t SpeechRows::text_tokens() const {
    int64_t n = 0;
    for (const uint8_t f : frame) n += f == 0 ? 1 : 0;
    return n;
}

std::vector<std::string> supported_speech_models() { return {"fish_qwen3_omni", "kokoro"}; }

bool is_speech_model(const std::filesystem::path& dir) {
    if (kokoro::is_checkpoint(dir)) return true;
    std::error_code ec;
    if (!std::filesystem::exists(dir / "config.json", ec)) return false;
    const auto config = cfg::read_json(dir / "config.json");
    const auto types = supported_speech_models();
    return config.contains("model_type") && config.at("model_type").is_string() &&
           std::find(types.begin(), types.end(), config.at("model_type").get<std::string>()) != types.end();
}

std::unique_ptr<SpeechModel> load_speech_model(const std::filesystem::path& dir) {
    if (!std::filesystem::is_directory(dir)) fail("model directory '", dir.string(), "' does not exist");
    const auto config = cfg::read_json(dir / "config.json");
    if (kokoro::is_checkpoint(dir)) return kokoro::load(dir, config);
    const std::string type = config.value("model_type", "");
    if (type == "fish_qwen3_omni") return fish_s2::load(dir, config);
    std::string list;
    for (const auto& t : supported_speech_models()) list += (list.empty() ? "" : ", ") + t;
    fail("'", dir.string(), "' is not a text-to-speech model this build serves (", list, ")");
}

std::vector<std::string> supported_transcriber_models() { return {"cohere_asr_v2"}; }

bool is_transcriber_model(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::exists(dir / "config.json", ec)) return false;
    const auto config = cfg::read_json(dir / "config.json");
    const auto types = supported_transcriber_models();
    return config.contains("model_type") && config.at("model_type").is_string() &&
           std::find(types.begin(), types.end(), config.at("model_type").get<std::string>()) != types.end();
}

std::unique_ptr<TranscriberModel> load_transcriber_model(const std::filesystem::path& dir) {
    if (!std::filesystem::is_directory(dir)) fail("model directory '", dir.string(), "' does not exist");
    const auto config = cfg::read_json(dir / "config.json");
    const std::string type = config.value("model_type", "");
    if (type == "cohere_asr_v2") return cohere_asr::load(dir, config);
    std::string list;
    for (const auto& t : supported_transcriber_models()) list += (list.empty() ? "" : ", ") + t;
    fail("'", dir.string(), "' is not a transcription model this build serves (", list, ")");
}

std::vector<std::string> supported_image_pipelines() { return {"QwenImage21Pipeline", "Ideogram46Pipeline"}; }

bool is_image_pipeline(const std::filesystem::path& dir) { return std::filesystem::exists(dir / "model_index.json"); }

std::unique_ptr<ImageModel> load_image_model(const std::filesystem::path& dir) {
    if (!std::filesystem::is_directory(dir)) fail("model directory '", dir.string(), "' does not exist");
    const auto index = cfg::read_json(dir / "model_index.json");
    const std::string cls = cfg::get_string(index, "_class_name", "model_index.json");
    if (cls == "QwenImage21Pipeline") return qwen_image::load(dir);
    if (cls == "Ideogram46Pipeline") return ideogram4_6::load(dir);
    std::string list;
    for (const auto& t : supported_image_pipelines()) list += (list.empty() ? "" : ", ") + t;
    fail("the pipeline ", cls, " is not supported (supported: ", list, ")");
}

}  // namespace xs
