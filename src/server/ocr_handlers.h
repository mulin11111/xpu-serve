#pragma once

// Standard OCR API (POST /v1/ocr, Mistral OCR schema) over any vision-language InferenceService:
// - Accepts Mistral JSON: {"model", "document": {"type": "image_url", "image_url": "data:image/...;base64,..."},
//   "prompt"?, "max_tokens"?, "temperature"?, "stream"?}
// - Also accepts multipart/form-data (curl -F file=@page.png [-F prompt=...])
// - Returns Mistral OCR JSON: {"pages": [{"index": 0, "markdown": "...", "doctags"?: "...", "images": [],
//   "dimensions": {"dpi": 144, "height": H, "width": W}}], "model": "...", "usage_info": {"pages_processed": 1,
//   "doc_size_bytes": N, ...}}

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <httplib/httplib.h>
#include <nlohmann/json.hpp>

#include "engine/service.h"

namespace xs::server {

struct OcrRequest {
    std::vector<uint8_t> image_bytes;
    std::string prompt;  // empty -> model default ("<doclang>" for granite_docling)
    std::optional<int> max_tokens;
    float temperature = 0.0f;  // greedy by default for deterministic OCR
    bool stream = false;
};

// Parses a Mistral JSON POST /v1/ocr body. Throws InvalidRequest on invalid input.
OcrRequest parse_ocr_json(const nlohmann::json& body);

// Parses a multipart/form-data POST /v1/ocr request. Throws InvalidRequest on invalid input.
OcrRequest parse_ocr_form(const httplib::MultipartFormData& form);

// Builds a standard Mistral OCR JSON response body.
nlohmann::ordered_json ocr_response_json(std::string_view model_id, std::string_view markdown,
                                         std::string_view doctags, int64_t width, int64_t height,
                                         size_t doc_size_bytes, const GenerateStats& stats);

class OcrHandlers {
public:
    explicit OcrHandlers(InferenceService& service) : service_(service) {}

    void ocr(const httplib::Request& req, httplib::Response& res) const;

private:
    InferenceService& service_;
};

}  // namespace xs::server
