#include "server/image_handlers.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>

#include "image/encode.h"
#include "image/image.h"
#include "server/openai_format.h"
#include "util/base64.h"
#include "util/log.h"

namespace xs::server {
namespace {

using Json = RequestJson;

[[noreturn]] void reject(const std::string& param, const std::string& message) {
    throw InvalidRequest(message, param);
}

const Json* find_field(const Json& object, const char* name) {
    const auto it = object.find(name);
    return it == object.end() || it->is_null() ? nullptr : &*it;
}

std::string string_field(const Json& body, const char* name) {
    const Json* v = find_field(body, name);
    if (v == nullptr) return {};
    if (!v->is_string()) reject(name, str_cat("'", name, "' must be a string"));
    return v->get<std::string>();
}

int64_t int_field(const Json& body, const char* name, int64_t lo, int64_t hi, int64_t fallback) {
    const Json* v = find_field(body, name);
    if (v == nullptr) return fallback;
    if (!v->is_number_integer()) reject(name, str_cat("'", name, "' must be an integer"));
    const bool inside = v->is_number_unsigned()
                            ? v->get<uint64_t>() <= static_cast<uint64_t>(hi) && v->get<int64_t>() >= lo
                            : v->get<int64_t>() >= lo && v->get<int64_t>() <= hi;
    if (!inside) {
        reject(name, str_cat("'", name, "' must be ", lo, " to ", hi, ", got ", v->dump()));
    }
    return v->get<int64_t>();
}

// A field that may only hold the value that changes nothing (or be absent).
void only(const Json& body, const char* name, std::initializer_list<const char*> accepted, const std::string& why) {
    const Json* v = find_field(body, name);
    if (v == nullptr) return;
    for (const char* a : accepted) {
        if (v->is_string() && *v == a) return;
        if (std::string_view(a) == "false" && v->is_boolean() && !v->get<bool>()) return;
    }
    reject(name, str_cat("'", name, "' ", v->dump(), " is not supported: ", why));
}

const std::set<std::string>& known_fields() {
    static const std::set<std::string> fields{"prompt",
                                              "model",
                                              "n",
                                              "size",
                                              "response_format",
                                              "output_format",
                                              "output_compression",
                                              "background",
                                              "quality",
                                              "user",
                                              "safety_identifier",
                                              "moderation",
                                              "style",
                                              "stream",
                                              "partial_images",
                                              "seed",
                                              "num_inference_steps",
                                              "negative_prompt",
                                              "true_cfg_scale",
                                              "guidance_scale"};
    return fields;
}

const std::set<std::string>& known_edit_fields() {
    static const std::set<std::string> fields = [] {
        std::set<std::string> s = known_fields();
        s.insert("image");
        s.insert("images");
        s.insert("snapback");
        s.insert("input_fidelity");
        return s;
    }();
    return fields;
}

image::Image decode_image_spec(const std::string& raw, const std::string& param) {
    std::string_view sv = raw;
    if (sv.rfind("data:", 0) == 0) {
        const size_t comma = sv.find(',');
        if (comma == std::string_view::npos) reject(param, str_cat("'", param, "' is not a valid data: URL"));
        sv = sv.substr(comma + 1);
    }
    try {
        const auto bytes = base64_decode(sv);
        if (!bytes) reject(param, str_cat("'", param, "' is not valid base64"));
        return image::decode(*bytes);
    } catch (const Error& e) {
        reject(param, str_cat("'", param, "': ", e.what()));
    }
}

image::Image decode_image_json(const Json& item, const std::string& param) {
    if (item.is_string()) return decode_image_spec(item.get<std::string>(), param);
    if (item.is_object()) {
        if (const Json* u = find_field(item, "image_url")) {
            if (u->is_string()) return decode_image_spec(u->get<std::string>(), param);
            if (u->is_object()) {
                if (const Json* url = find_field(*u, "url"); url != nullptr && url->is_string()) {
                    return decode_image_spec(url->get<std::string>(), param);
                }
            }
        }
        if (const Json* b = find_field(item, "b64_json"); b != nullptr && b->is_string()) {
            return decode_image_spec(b->get<std::string>(), param);
        }
    }
    reject(param, str_cat("'", param, "' must be a base64 image string, data: URL, or {\"image_url\": ...}"));
}

ImagesRequest parse_common(const RequestJson& body, const ImageModelSpec& spec, uint64_t random_seed, bool is_edit) {
    if (!body.is_object()) reject("", "the body must be a JSON object");
    const auto& allowed = is_edit ? known_edit_fields() : known_fields();
    for (const auto& [key, value] : body.items()) {
        if (allowed.count(key) == 0) reject(key, str_cat("'", key, "' is not a field of the images API"));
    }
    ImagesRequest r;
    ImageRequest& img = r.image;
    const Json* prompt = find_field(body, "prompt");
    if (prompt == nullptr) reject("prompt", "'prompt' is required");
    if (!prompt->is_string()) reject("prompt", "'prompt' must be a string");
    img.prompt = prompt->get<std::string>();
    if (img.prompt.size() > 32000) reject("prompt", "'prompt' is longer than 32000 characters");
    r.n = static_cast<int>(int_field(body, "n", 1, 10, 1));

    const std::string size = string_field(body, "size");
    if (!size.empty() && size != "auto") {
        long long w = 0, h = 0;
        char tail = 0;
        if (std::sscanf(size.c_str(), "%lldx%lld%c", &w, &h, &tail) != 2 || w <= 0 || h <= 0) {
            reject("size", str_cat("'size' must be WIDTHxHEIGHT, e.g. ", spec.default_width, "x", spec.default_height,
                                   ", or auto; got '", size, "'"));
        }
        if (w % spec.size_multiple != 0 || h % spec.size_multiple != 0) {
            reject("size",
                   str_cat("'size' ", size, ": the width and height must be multiples of ", spec.size_multiple));
        }
        if (w < spec.min_side || h < spec.min_side) {
            reject("size",
                   str_cat("'size' ", size, " is under the ", spec.min_side, " pixels a side this model makes"));
        }
        if (w * h > spec.max_pixels) {
            reject("size", str_cat("'size' ", size, " is past the ", spec.max_pixels, " pixels this model makes"));
        }
        img.width = w;
        img.height = h;
    }
    img.steps = static_cast<int>(int_field(body, "num_inference_steps", 1, spec.max_steps, 0));
    img.negative_prompt = string_field(body, "negative_prompt");
    if (const Json* scale = find_field(body, "true_cfg_scale")) {
        if (!scale->is_number() || !std::isfinite(scale->get<double>()) || scale->get<double>() < 1.0 ||
            scale->get<double>() > 20.0) {
            reject("true_cfg_scale", "'true_cfg_scale' must be a number from 1 to 20");
        }
        img.guidance = scale->get<float>();
    }
    if (!spec.supports_cfg) {
        if (!img.negative_prompt.empty()) {
            reject("negative_prompt", "'negative_prompt' is not supported by this CFG-free model");
        }
        if (img.guidance > 1.0f) {
            reject("true_cfg_scale", "'true_cfg_scale' above 1 is not supported by this CFG-free model");
        }
    }
    if (!img.negative_prompt.empty() && img.guidance <= 1.0f) {
        reject("negative_prompt", "'negative_prompt' is read only with guidance: set 'true_cfg_scale' above 1");
    }
    if (find_field(body, "guidance_scale") != nullptr) {
        reject("guidance_scale",
               "'guidance_scale' is not supported: this model takes classifier-free guidance as "
               "'true_cfg_scale' with a 'negative_prompt'");
    }
    if (const Json* seed = find_field(body, "seed")) {
        if (!seed->is_number_integer()) reject("seed", "'seed' must be an integer");
        img.seed = seed->is_number_unsigned() ? seed->get<uint64_t>() : static_cast<uint64_t>(seed->get<int64_t>());
    } else {
        img.seed = random_seed;
    }
    if (const Json* snap = find_field(body, "snapback")) {
        if (!snap->is_boolean()) reject("snapback", "'snapback' must be a boolean");
        img.snapback = snap->get<bool>();
    }

    const std::string response_format = string_field(body, "response_format");
    if (!response_format.empty() && response_format != "b64_json") {
        reject("response_format", str_cat("'response_format' '", response_format,
                                          "' is not supported: images come "
                                          "back as base64 (b64_json)"));
    }
    const std::string format = string_field(body, "output_format");
    if (!format.empty() && format != "png" && format != "jpeg") {
        reject("output_format", str_cat("'output_format' '", format, "' is not supported (png and jpeg are)"));
    }
    r.jpeg = format == "jpeg";
    if (find_field(body, "output_compression") != nullptr) {
        r.compression = static_cast<int>(int_field(body, "output_compression", 0, 100, 100));
    }
    const std::string background = string_field(body, "background");
    if (!background.empty() && background != "auto" && background != "opaque") {
        reject("background", str_cat("'background' '", background,
                                     "' is not supported (auto and opaque are): this "
                                     "model makes a transparent background when the prompt asks for one"));
    }
    r.opaque = background == "opaque";
    only(body, "quality", {"auto"}, "the model has one quality; 'num_inference_steps' sets its steps");
    only(body, "moderation", {"auto"}, "this server does not moderate images");
    only(body, "style", {}, "describe the style in the prompt");
    only(body, "stream", {"false"}, "images come back whole");
    if (is_edit) only(body, "input_fidelity", {"high", "low"}, "input fidelity is fixed by the model");
    if (find_field(body, "partial_images") != nullptr) {
        reject("partial_images", "'partial_images' is not supported: images come back whole");
    }
    for (const char* name : {"model", "user", "safety_identifier"})
        string_field(body, name);
    return r;
}

}  // namespace

ImagesRequest parse_images_request(const RequestJson& body, const ImageModelSpec& spec, uint64_t random_seed) {
    ImagesRequest r = parse_common(body, spec, random_seed, false);
    try {
        r.image = resolve_image_request(spec, r.image);
    } catch (const InvalidRequest&) {
        throw;
    } catch (const Error& e) {
        reject("", e.what());
    }
    return r;
}

ImagesRequest parse_images_edit_json(const RequestJson& body, const ImageModelSpec& spec, uint64_t random_seed) {
    if (!spec.supports_editing) reject("", "image editing is not supported by this model");
    ImagesRequest r = parse_common(body, spec, random_seed, true);
    if (const Json* imgs = find_field(body, "images")) {
        if (!imgs->is_array() || imgs->empty()) reject("images", "'images' must be a non-empty array of images");
        for (size_t i = 0; i < imgs->size(); ++i) {
            r.image.reference_images.push_back(decode_image_json((*imgs)[i], str_cat("images[", i, "]")));
        }
    }
    if (const Json* img = find_field(body, "image")) {
        if (img->is_array()) {
            for (size_t i = 0; i < img->size(); ++i) {
                r.image.reference_images.push_back(decode_image_json((*img)[i], str_cat("image[", i, "]")));
            }
        } else {
            r.image.reference_images.push_back(decode_image_json(*img, "image"));
        }
    }
    if (r.image.reference_images.empty()) {
        reject("image", "'image' (or 'images') is required for /v1/images/edits");
    }
    return r;
}

ImagesRequest parse_images_edit_form(const httplib::MultipartFormData& form, const ImageModelSpec& spec,
                                     uint64_t random_seed) {
    if (!spec.supports_editing) reject("", "image editing is not supported by this model");
    RequestJson body = RequestJson::object();
    const auto copy_str = [&](const char* name) {
        if (form.has_field(name)) body[name] = form.get_field(name);
    };
    const auto copy_int = [&](const char* name) {
        if (!form.has_field(name)) return;
        const std::string s = form.get_field(name);
        char* end = nullptr;
        const long long v = std::strtoll(s.c_str(), &end, 10);
        if (s.empty() || *end != '\0') reject(name, str_cat("'", name, "' must be an integer"));
        body[name] = v;
    };
    const auto copy_double = [&](const char* name) {
        if (!form.has_field(name)) return;
        const std::string s = form.get_field(name);
        char* end = nullptr;
        const double v = std::strtod(s.c_str(), &end);
        if (s.empty() || *end != '\0') reject(name, str_cat("'", name, "' must be a number"));
        body[name] = v;
    };
    const auto copy_bool = [&](const char* name) {
        if (!form.has_field(name)) return;
        const std::string s = form.get_field(name);
        if (s == "true" || s == "1") body[name] = true;
        else if (s == "false" || s == "0") body[name] = false;
        else reject(name, str_cat("'", name, "' must be true or false"));
    };
    for (const char* name : {"prompt", "model", "size", "response_format", "output_format", "background", "quality",
                             "user", "safety_identifier", "moderation", "style", "negative_prompt", "input_fidelity"}) {
        copy_str(name);
    }
    for (const char* name : {"n", "output_compression", "seed", "num_inference_steps", "partial_images"}) {
        copy_int(name);
    }
    copy_double("true_cfg_scale");
    copy_double("guidance_scale");
    copy_bool("stream");
    copy_bool("snapback");

    ImagesRequest r = parse_common(body, spec, random_seed, true);
    auto append_files = [&](const char* key) {
        for (const auto& file : form.get_files(key)) {
            if (file.content.empty()) reject(key, str_cat("'", key, "' file is empty"));
            try {
                r.image.reference_images.push_back(image::decode(
                    {reinterpret_cast<const uint8_t*>(file.content.data()), file.content.size()}));
            } catch (const Error& e) {
                reject(key, str_cat("'", key, "': ", e.what()));
            }
        }
    };
    append_files("image");
    append_files("image[]");
    if (r.image.reference_images.empty()) {
        reject("image", "'image' is required: send one or more image files (curl -F image=@photo.png)");
    }
    return r;
}

std::vector<uint8_t> encode_image(const ImageResult& result, const ImagesRequest& request) {
    std::span<const uint8_t> pixels = result.pixels;
    std::vector<uint8_t> rgb;
    int channels = static_cast<int>(result.channels);
    if (channels == 4 && (request.opaque || request.jpeg)) {  // the alpha dropped, as PIL's convert("RGB") does
        rgb.reserve(static_cast<size_t>(result.width * result.height * 3));
        for (size_t p = 0; p < result.pixels.size(); p += 4)
            rgb.insert(rgb.end(), &result.pixels[p], &result.pixels[p + 3]);
        pixels = rgb;
        channels = 3;
    }
    if (request.jpeg) {
        return image::encode_jpeg(pixels, result.width, result.height, channels,
                                  request.compression < 0 ? 100 : std::max(1, request.compression));
    }
    // vLLM-Omni's PNG compression: 100 the least effort (zlib level 0), 1 the most (level 9).
    const int level = request.compression < 0 ? -1 : (100 - std::max(1, request.compression)) * 9 / 99;
    return image::encode_png(pixels, result.width, result.height, channels, level);
}

void ImageHandlers::respond(const httplib::Request& req, httplib::Response& res, const ImagesRequest& request,
                            std::chrono::steady_clock::time_point start) const {
    nlohmann::ordered_json data = nlohmann::ordered_json::array();
    bool transparent = false;
    double queue_ms = 0, device_ms = 0;
    int64_t out_w = request.image.width, out_h = request.image.height;
    ImageRequest one = request.image;
    for (int i = 0; i < request.n; ++i) {
        one.seed = request.image.seed + static_cast<uint64_t>(i);
        const ImageCall call = service_.generate(one);
        queue_ms += call.queue_ms;
        device_ms += call.result.timing.total_ms;
        const ImageResult& r = call.result;
        out_w = r.width;
        out_h = r.height;
        if (r.channels == 4 && !request.opaque && !request.jpeg) {
            for (size_t p = 3; p < r.pixels.size() && !transparent; p += 4)
                transparent = r.pixels[p] != 255;
        }
        const std::vector<uint8_t> bytes = encode_image(r, request);
        data.push_back({{"b64_json", base64_encode(bytes)}, {"revised_prompt", nullptr}});
        log::info(req.method, " ", req.path, ": image ", i + 1, " of ", request.n, ", ", r.width, "x", r.height, ", ",
                  r.timing.steps, " steps, ", static_cast<int64_t>(r.timing.total_ms), " ms (text ",
                  static_cast<int64_t>(r.timing.encode_ms), ", prefix ", static_cast<int64_t>(r.timing.prefix_ms),
                  ", steps ", static_cast<int64_t>(r.timing.denoise_ms), ", decoder ",
                  static_cast<int64_t>(r.timing.decode_ms), ")");
    }
    const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    char timing[128];
    std::snprintf(timing, sizeof timing, "queue;dur=%.2f, device;dur=%.2f, total;dur=%.2f", queue_ms, device_ms,
                  total_ms);
    res.set_header("Server-Timing", timing);
    const auto created =
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    nlohmann::ordered_json body{{"created", created},
                                {"data", std::move(data)},
                                {"output_format", request.jpeg ? "jpeg" : "png"},
                                {"size", str_cat(out_w, "x", out_h)},
                                {"background", transparent ? "transparent" : "opaque"}};
    res.set_content(body.dump(), "application/json");
}

void ImageHandlers::generate(const httplib::Request& req, httplib::Response& res) const {
    const auto start = std::chrono::steady_clock::now();
    const uint64_t random_seed =
        std::random_device{}() * 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(start.time_since_epoch().count());
    const ImagesRequest request = parse_images_request(parse_json_body(req.body), service_.spec(), random_seed);
    respond(req, res, request, start);
}

void ImageHandlers::edit(const httplib::Request& req, httplib::Response& res) const {
    const auto start = std::chrono::steady_clock::now();
    const uint64_t random_seed =
        std::random_device{}() * 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(start.time_since_epoch().count());
    const ImagesRequest request =
        req.is_multipart_form_data() ? parse_images_edit_form(req.form, service_.spec(), random_seed)
                                     : parse_images_edit_json(parse_json_body(req.body), service_.spec(), random_seed);
    respond(req, res, request, start);
}

void ImageHandlers::models(const httplib::Request&, httplib::Response& res, int64_t created) const {
    const ImageModelSpec& spec = service_.spec();
    res.set_content(model_list_json(spec.id, spec.max_prompt_tokens, created).dump(), "application/json");
}

}  // namespace xs::server
