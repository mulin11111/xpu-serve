#pragma once

// POST /v1/images/generations for a text-to-image model: OpenAI's Images API, with the fields vLLM-Omni adds for
// diffusion models.
//   {"prompt", "model"?, "n"? (1 to 10), "size"? ("WIDTHxHEIGHT" | "auto"), "response_format"? ("b64_json"),
//    "output_format"? ("png" | "jpeg"), "output_compression"? (0 to 100), "background"? ("auto" | "opaque"),
//    "quality"? ("auto"), "user"?, "safety_identifier"?,
//    vLLM-Omni's: "seed"?, "num_inference_steps"?, "negative_prompt"?, "true_cfg_scale"?}
//   -> {"created", "data": [{"b64_json", "revised_prompt": null}], "output_format", "size", "background"}
// n images take seeds seed, seed + 1, ...; without a seed, one drawn per request. "background" in the reply is
// "transparent" when an image has a pixel that is not fully opaque (the model makes transparency when the prompt asks
// for it), else "opaque"; asked for "opaque", the alpha is dropped. JPEG has no alpha; output_compression is its
// quality, or for PNG vLLM-Omni's mapping (100: the least effort, 1: the most). What the model cannot do is refused
// by name (a URL response, a transparent background on request, streaming, other formats, qualities and styles,
// vLLM-Omni's LoRA, layers and VAE settings), and so is a field the API does not have. Errors are 400s with OpenAI's
// error body naming the field. Timings travel in a Server-Timing header.

#include <chrono>
#include <cstdint>
#include <string>

#include <httplib/httplib.h>
#include <nlohmann/json.hpp>

#include "imagegen/service.h"
#include "server/openai_request.h"

namespace xs::server {

struct ImagesRequest {
    ImageRequest image;  // its seed is the first image's
    int n = 1;
    bool jpeg = false;
    int compression = -1;  // -1: the encoder's default
    bool opaque = false;
};

// Throws InvalidRequest naming the field. `random_seed` gives the seed of a request that names none.
ImagesRequest parse_images_request(const RequestJson& body, const ImageModelSpec& spec, uint64_t random_seed);
ImagesRequest parse_images_edit_json(const RequestJson& body, const ImageModelSpec& spec, uint64_t random_seed);
ImagesRequest parse_images_edit_form(const httplib::MultipartFormData& form, const ImageModelSpec& spec,
                                     uint64_t random_seed);
// One image of a request's results as the response's data entry's bytes.
std::vector<uint8_t> encode_image(const ImageResult& result, const ImagesRequest& request);

class ImageHandlers {
public:
    explicit ImageHandlers(ImageService& service) : service_(service) {}
    void generate(const httplib::Request& req, httplib::Response& res) const;
    void edit(const httplib::Request& req, httplib::Response& res) const;
    void models(const httplib::Request& req, httplib::Response& res, int64_t created) const;

private:
    void respond(const httplib::Request& req, httplib::Response& res, const ImagesRequest& request,
                 std::chrono::steady_clock::time_point start) const;
    ImageService& service_;
};

}  // namespace xs::server
