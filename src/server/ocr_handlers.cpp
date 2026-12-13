#include "server/ocr_handlers.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <limits>
#include <string_view>
#include <thread>

#include "chat/chat_template.h"
#include "image/image.h"
#include "models/granite_docling/granite_docling.h"
#include "server/channel.h"
#include "server/openai_format.h"
#include "server/openai_request.h"
#include "tokenizer/tokenizer.h"
#include "util/base64.h"
#include "util/error.h"
#include "util/log.h"

namespace xs::server {
namespace {

using ordered_json = nlohmann::ordered_json;

constexpr auto kAlivePollInterval = std::chrono::milliseconds(100);
constexpr int kDefaultOcrMaxTokens = 8192;

std::vector<uint8_t> decode_data_image_url(std::string_view text, const char* param) {
    if (text.rfind("data:", 0) != 0) {
        throw InvalidRequest(str_cat("'", param, "' must be a data: URL (data:image/png;base64,...); the server does ",
                                     "not fetch remote URLs"),
                             param);
    }
    const size_t comma = text.find(',');
    const std::string_view header = text.substr(5, comma == std::string_view::npos ? 0 : comma - 5);
    const bool base64 = header.size() >= 7 && header.substr(header.size() - 7) == ";base64";
    if (comma == std::string_view::npos || !base64 || header.rfind("image/", 0) != 0) {
        if (header.rfind("application/pdf", 0) == 0) {
            throw InvalidRequest("PDF documents must be rendered to page images (PNG/JPEG data:image/...;base64,...) "
                                 "before sending to /v1/ocr",
                                 param);
        }
        throw InvalidRequest(str_cat("'", param, "' must be a base64 image data: URL (data:image/<type>;base64,...)"),
                             param);
    }
    auto bytes = base64_decode(text.substr(comma + 1));
    if (!bytes.has_value() || bytes->empty()) {
        throw InvalidRequest(str_cat("'", param, "' holds invalid or empty base64"), param);
    }
    return std::move(*bytes);
}

GenerateResult generate_or_error(InferenceService& service, const GenerateRequest& request,
                                 const TokenCallback& on_token) {
    try {
        return service.generate(request, on_token);
    } catch (const std::exception& e) {
        GenerateResult failed;
        failed.finish = FinishReason::Error;
        failed.error = e.what();
        return failed;
    }
}

void log_ocr_summary(int64_t width, int64_t height, const GenerateResult& r, bool client_gone) {
    const GenerateStats& s = r.stats;
    char prefill[32], decode[32];
    std::snprintf(prefill, sizeof(prefill), "%.1f", s.prefill_tok_per_s());
    std::snprintf(decode, sizeof(decode), "%.1f", s.decode_tok_per_s());
    log::info("ocr: ", width, "x", height, " prompt=", s.prompt_tokens, " (encode ", static_cast<int>(s.encode_ms),
              " ms, prefill ", prefill, " tok/s) generated=", s.generated_tokens, " (decode ", decode,
              " tok/s) finish=",
              client_gone ? "cancelled (client gone)"
                          : r.finish == FinishReason::Error ? "error: " + r.error : finish_reason_name(r.finish));
}

}  // namespace

OcrRequest parse_ocr_json(const nlohmann::json& body) {
    if (!body.is_object()) throw InvalidRequest("request body must be a JSON object", "");
    if (!body.contains("document") || !body.at("document").is_object()) {
        throw InvalidRequest("'document' is required and must be a JSON object ({\"type\": \"image_url\", "
                             "\"image_url\": \"data:image/png;base64,...\"})",
                             "document");
    }
    const nlohmann::json& doc = body.at("document");
    const std::string type = doc.contains("type") && doc.at("type").is_string() ? doc.at("type").get<std::string>() : "";
    std::string url_str;
    if (type == "image_url" || type.empty()) {
        if (!doc.contains("image_url")) {
            throw InvalidRequest("'document.image_url' is required for type 'image_url'", "document.image_url");
        }
        const nlohmann::json& iu = doc.at("image_url");
        if (iu.is_string()) {
            url_str = iu.get<std::string>();
        } else if (iu.is_object() && iu.contains("url") && iu.at("url").is_string()) {
            url_str = iu.at("url").get<std::string>();
        } else {
            throw InvalidRequest("'document.image_url' must be a data: URL string or {\"url\": \"data:...\"}",
                                 "document.image_url");
        }
    } else if (type == "document_url") {
        if (!doc.contains("document_url") || !doc.at("document_url").is_string()) {
            throw InvalidRequest("'document.document_url' must be a string", "document.document_url");
        }
        url_str = doc.at("document_url").get<std::string>();
    } else {
        throw InvalidRequest(str_cat("unsupported document.type '", type, "' (use 'image_url')"), "document.type");
    }

    OcrRequest req;
    req.image_bytes = decode_data_image_url(url_str, "document.image_url");
    if (body.contains("prompt") && !body.at("prompt").is_null()) {
        if (!body.at("prompt").is_string()) throw InvalidRequest("'prompt' must be a string", "prompt");
        req.prompt = body.at("prompt").get<std::string>();
    }
    if (body.contains("max_tokens") && !body.at("max_tokens").is_null()) {
        if (!body.at("max_tokens").is_number_integer()) {
            throw InvalidRequest("'max_tokens' must be a positive integer", "max_tokens");
        }
        const int64_t n = body.at("max_tokens").get<int64_t>();
        if (n < 1 || n > std::numeric_limits<int>::max()) {
            throw InvalidRequest("'max_tokens' must be a positive integer", "max_tokens");
        }
        req.max_tokens = static_cast<int>(n);
    }
    if (body.contains("temperature") && !body.at("temperature").is_null()) {
        if (!body.at("temperature").is_number()) throw InvalidRequest("'temperature' must be a number", "temperature");
        const double t = body.at("temperature").get<double>();
        if (!(t >= 0.0 && t <= 2.0)) throw InvalidRequest("'temperature' must be between 0 and 2", "temperature");
        req.temperature = static_cast<float>(t);
    }
    if (body.contains("stream") && !body.at("stream").is_null()) {
        if (!body.at("stream").is_boolean()) throw InvalidRequest("'stream' must be a boolean", "stream");
        req.stream = body.at("stream").get<bool>();
    }
    return req;
}

OcrRequest parse_ocr_form(const httplib::MultipartFormData& form) {
    if (!form.has_file("file")) {
        throw InvalidRequest("'file' is required: send the image as a file part (curl -F file=@page.png)", "file");
    }
    const std::string& bytes = form.get_file("file").content;
    if (bytes.empty()) throw InvalidRequest("'file' is empty", "file");

    OcrRequest req;
    req.image_bytes.assign(reinterpret_cast<const uint8_t*>(bytes.data()),
                           reinterpret_cast<const uint8_t*>(bytes.data()) + bytes.size());
    if (form.has_field("prompt")) req.prompt = form.get_field("prompt");
    if (form.has_field("max_tokens")) {
        const std::string s = form.get_field("max_tokens");
        char* end = nullptr;
        const long long n = std::strtoll(s.c_str(), &end, 10);
        if (s.empty() || *end != '\0' || n < 1 || n > std::numeric_limits<int>::max()) {
            throw InvalidRequest("'max_tokens' must be a positive integer", "max_tokens");
        }
        req.max_tokens = static_cast<int>(n);
    }
    if (form.has_field("temperature")) {
        const std::string s = form.get_field("temperature");
        char* end = nullptr;
        const double t = std::strtod(s.c_str(), &end);
        if (s.empty() || *end != '\0' || !(t >= 0.0 && t <= 2.0)) {
            throw InvalidRequest("'temperature' must be between 0 and 2", "temperature");
        }
        req.temperature = static_cast<float>(t);
    }
    if (form.has_field("stream")) {
        const std::string s = form.get_field("stream");
        if (s == "true") req.stream = true;
        else if (s == "false") req.stream = false;
        else throw InvalidRequest("'stream' must be true or false", "stream");
    }
    return req;
}

ordered_json ocr_response_json(std::string_view model_id, std::string_view markdown, std::string_view doctags,
                               int64_t width, int64_t height, size_t doc_size_bytes, const GenerateStats& stats) {
    ordered_json page = {
        {"index", 0},
        {"markdown", markdown},
    };
    if (!doctags.empty()) {
        page["doctags"] = doctags;
    }
    page["images"] = ordered_json::array();
    page["dimensions"] = {
        {"dpi", 144},
        {"height", height},
        {"width", width},
    };
    return {
        {"pages", ordered_json::array({std::move(page)})},
        {"model", model_id},
        {"usage_info",
         {
             {"pages_processed", 1},
             {"doc_size_bytes", doc_size_bytes},
             {"prompt_tokens", stats.prompt_tokens},
             {"completion_tokens", stats.generated_tokens},
             {"encode_ms", stats.encode_ms},
             {"prefill_ms", stats.prefill_ms},
             {"decode_ms", stats.decode_ms},
         }},
    };
}

void OcrHandlers::ocr(const httplib::Request& req, httplib::Response& res) const {
    if (!service_.accepts(Modality::Image)) {
        throw InvalidRequest(str_cat("model '", service_.model().id, "' does not accept image input for OCR"), "model");
    }
    OcrRequest parsed;
    if (req.is_multipart_form_data()) {
        parsed = parse_ocr_form(req.form);
    } else {
        const nlohmann::json body = nlohmann::json::parse(req.body, nullptr, false);
        if (body.is_discarded()) throw InvalidRequest("request body is not valid JSON", "");
        parsed = parse_ocr_json(body);
    }

    const size_t doc_bytes = parsed.image_bytes.size();
    image::Image decoded;
    try {
        decoded = image::decode(parsed.image_bytes);
    } catch (const Error& e) {
        throw InvalidRequest(e.what(), "document");
    }
    const int64_t width = decoded.width;
    const int64_t height = decoded.height;

    MediaInput media;
    try {
        media = service_.prepare_media(Modality::Image, parsed.image_bytes);
    } catch (const Error& e) {
        throw InvalidRequest(e.what(), "document");
    }

    const ModelCard& card = service_.model();
    const bool is_granite_docling = card.arch == "granite_docling";
    const std::string prompt_text =
        !parsed.prompt.empty() ? parsed.prompt
                               : (is_granite_docling ? std::string("<doclang>")
                                                     : std::string("Convert this page to markdown."));

    const nlohmann::ordered_json messages = nlohmann::ordered_json::array(
        {{{"role", "user"},
          {"content",
           nlohmann::ordered_json::array({{{"type", "image"}}, {{"type", "text"}, {"text", prompt_text}}})}}});
    std::vector<int32_t> prompt_ids =
        service_.chat_template().tokens(service_.tokenizer(), messages, nullptr, true, nlohmann::ordered_json::object());

    GenerateRequest gen;
    gen.media.push_back(std::move(media));
    gen.prompt = service_.expand_media(std::move(prompt_ids), gen.media);
    gen.sampling = card.default_sampling;
    gen.sampling.temperature = parsed.temperature;
    gen.stop_token_ids = card.stop_token_ids;

    const int64_t prompt_tokens = static_cast<int64_t>(gen.prompt.size());
    if (card.context_length > 0) {
        if (prompt_tokens >= card.context_length) {
            throw InvalidRequest(str_cat("image prompt has ", prompt_tokens, " tokens, exceeding context length ",
                                         card.context_length),
                                 "document");
        }
        const int64_t room = card.context_length - prompt_tokens;
        const int want = parsed.max_tokens.value_or(kDefaultOcrMaxTokens);
        gen.max_new_tokens = static_cast<int>(std::min<int64_t>(want, room));
    } else {
        gen.max_new_tokens = parsed.max_tokens.value_or(kDefaultOcrMaxTokens);
    }

    if (!parsed.stream) {
        // Keep special tokens for Granite Docling so DocLang XML and <location value="..."/> tags stay intact.
        tok::StreamDecoder decoder(service_.tokenizer(), /*skip_special=*/!is_granite_docling);
        std::string raw;
        const GenerateResult r = generate_or_error(service_, gen, [&](int32_t token, const TokenLogprobs*) {
            raw += decoder.push(token);
            return true;
        });
        raw += decoder.flush();
        log_ocr_summary(width, height, r, false);
        if (r.finish == FinishReason::Error) throw InvalidRequest(r.error, "document");
        const std::string markdown = is_granite_docling ? granite_docling::doclang_to_markdown(raw) : raw;
        const std::string_view doctags = is_granite_docling ? std::string_view(raw) : std::string_view{};
        res.set_content(ocr_response_json(card.id, markdown, doctags, width, height, doc_bytes, r.stats).dump(),
                        "application/json");
        return;
    }

    // Streaming SSE extension (when client sets "stream": true): emits ocr.delta events followed by ocr.done carrying
    // the full standard Mistral OCR response object.
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, gen = std::move(gen), is_granite_docling, width, height, doc_bytes, model_id = card.id,
         &req](size_t, httplib::DataSink& sink) {
            const auto send = [&sink](const ordered_json& event) {
                const std::string text = sse_event(nlohmann::json(event));
                return sink.write(text.data(), text.size());
            };
            std::atomic<bool> client_gone = false;
            Channel<std::string> channel;
            GenerateResult result;
            std::string raw;
            std::jthread worker([&] {
                tok::StreamDecoder decoder(service_.tokenizer(), /*skip_special=*/!is_granite_docling);
                result = generate_or_error(service_, gen, [&](int32_t token, const TokenLogprobs*) {
                    if (client_gone.load()) return false;
                    std::string piece = decoder.push(token);
                    if (!piece.empty()) {
                        raw += piece;
                        channel.push(std::move(piece));
                    }
                    return true;
                });
                std::string tail = decoder.flush();
                if (!tail.empty()) {
                    raw += tail;
                    channel.push(std::move(tail));
                }
                channel.close();
            });
            std::deque<std::string> batch;
            while (channel.wait_take(batch, kAlivePollInterval)) {
                for (const std::string& delta : batch) {
                    if (!client_gone && !send({{"type", "ocr.delta"}, {"delta", delta}})) client_gone = true;
                }
                if (!client_gone && req.is_connection_closed()) client_gone = true;
            }
            worker.join();
            log_ocr_summary(width, height, result, client_gone.load());
            if (client_gone) return false;
            bool ok = true;
            if (result.finish == FinishReason::Error) {
                ok = send(ordered_json(error_body(result.error, "invalid_request_error", "document")));
            } else {
                const std::string markdown = is_granite_docling ? granite_docling::doclang_to_markdown(raw) : raw;
                const std::string_view doctags = is_granite_docling ? std::string_view(raw) : std::string_view{};
                const ordered_json body =
                    ocr_response_json(model_id, markdown, doctags, width, height, doc_bytes, result.stats);
                ordered_json done = {{"type", "ocr.done"}};
                for (const auto& [k, v] : body.items()) {
                    done[k] = v;
                }
                ok = send(done);
            }
            if (ok) sink.done();
            return ok;
        });
}

}  // namespace xs::server
