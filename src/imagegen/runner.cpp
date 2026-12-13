#include "imagegen/runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>

#include "tokenizer/tokenizer.h"
#include "util/error.h"
#include "util/log.h"

namespace xs {
namespace {

double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// latents += dt * velocity, in float32 as the scheduler's step computes it.
void euler(HostTensor& latents, const HostTensor& velocity, float dt) {
    XS_CHECK(velocity.shape() == latents.shape(), "image: a velocity of ", dims_to_string(velocity.shape()),
             " for latents of ", dims_to_string(latents.shape()));
    float* x = latents.data<float>();
    const float* v = velocity.data<float>();
    for (int64_t i = 0; i < latents.numel(); ++i)
        x[i] += dt * v[i];
}

// Rows [from, from + n) of x into rows [to, to + n) of y: rows are the second-to-last axis, the axes before it one.
void copy_rows(const HostTensor& x, int64_t from, HostTensor& y, int64_t to, int64_t n) {
    const size_t r = x.rank();
    const int64_t xrows = x.dim(r - 2), yrows = y.dim(r - 2), row = x.dim(r - 1) * dtype_size(x.dtype());
    const int64_t outer = x.numel() / (xrows * x.dim(r - 1));
    XS_CHECK(r == y.rank() && x.dtype() == y.dtype() && x.dim(r - 1) == y.dim(r - 1) &&
                 outer * yrows * y.dim(r - 1) == y.numel() && from >= 0 && to >= 0 && from + n <= xrows &&
                 to + n <= yrows,
             "image: rows of ", dims_to_string(x.shape()), " into ", dims_to_string(y.shape()));
    const auto* src = static_cast<const char*>(x.raw());
    auto* dst = static_cast<char*>(y.raw());
    for (int64_t o = 0; o < outer; ++o)
        std::memcpy(dst + (o * yrows + to) * row, src + (o * xrows + from) * row, static_cast<size_t>(n * row));
}

// v_neg + scale (v - v_neg), the pipeline's true CFG.
void guide(HostTensor& velocity, const HostTensor& negative, float scale) {
    float* v = velocity.data<float>();
    const float* n = negative.data<float>();
    for (int64_t i = 0; i < velocity.numel(); ++i)
        v[i] = n[i] + scale * (v[i] - n[i]);
}

}  // namespace

ImageRequest resolve_image_request(const ImageModelSpec& spec, ImageRequest r) {
    XS_CHECK(r.reference_images.empty() || spec.supports_editing, "image editing is not supported by this model");
    if (r.width == 0 && r.height == 0) {
        r.width = spec.default_width;
        r.height = spec.default_height;
    }
    XS_CHECK(r.width > 0 && r.height > 0, "the image size ", r.width, "x", r.height, " is not positive");
    XS_CHECK(r.width % spec.size_multiple == 0 && r.height % spec.size_multiple == 0, "the image size ", r.width, "x",
             r.height, " is not a multiple of ", spec.size_multiple, " on each side");
    XS_CHECK(r.width * r.height <= spec.max_pixels, "the image size ", r.width, "x", r.height, " is past the ",
             spec.max_pixels, " pixels this model makes");
    XS_CHECK(r.width >= spec.min_side && r.height >= spec.min_side, "the image size ", r.width, "x", r.height,
             " is under the ", spec.min_side, " pixels a side this model makes");
    if (spec.max_aspect_ratio > 0.0f) {
        const double ratio =
            std::max(static_cast<double>(r.width) / r.height, static_cast<double>(r.height) / r.width);
        XS_CHECK(ratio <= static_cast<double>(spec.max_aspect_ratio) + 1e-6, "the image aspect ratio ", r.width, ":",
                 r.height, " exceeds the ", spec.max_aspect_ratio, ":1 limit");
    }
    if (r.steps == 0) r.steps = spec.default_steps;
    XS_CHECK(r.steps >= 1 && r.steps <= spec.max_steps, "the steps must be 1 to ", spec.max_steps, ", got ", r.steps);
    if (r.guidance == 0) r.guidance = spec.default_guidance;
    XS_CHECK(r.guidance >= 1.0f && std::isfinite(r.guidance), "the guidance scale must be at least 1, got ",
             r.guidance);
    if (!spec.supports_cfg) {
        XS_CHECK(r.negative_prompt.empty() && r.guidance == 1.0f,
                 "this model does not use classifier-free guidance (negative_prompt / true_cfg_scale > 1)");
    }
    XS_CHECK(r.negative_prompt.empty() || r.guidance > 1.0f,
             "a negative prompt is read only with a guidance scale "
             "above 1 (true CFG)");
    return r;
}

HostTensor run_decoder(Session& session, std::span<const DecoderStage> stages, const HostTensor& latents) {
    XS_CHECK(!stages.empty(), "image: a decoder without stages");
    const auto ints = [](std::vector<int32_t> v) {
        const auto n = static_cast<int64_t>(v.size());
        return HostTensor::from_vector(DType::I32, {n}, std::move(v));
    };
    HostTensor image;
    for (size_t k = 0; k < stages.size(); ++k) {
        const DecoderStage& s = stages[k];
        const bool last = k + 1 == stages.size();
        const int64_t rows = s.rows, window = s.window, own = window < rows ? window - 2 * s.halo : rows;
        XS_CHECK(own > 0 && window <= rows && (k > 0 || window == rows), "image: decoder stage ", k, " of ", window,
                 " of ", rows, " rows (", s.halo, " past each cut)");
        for (int64_t r0 = 0; r0 < rows; r0 += own) {  // each window's rows [r0, r1) from one starting at `start`
            const int64_t r1 = std::min(rows, r0 + own);
            const int64_t start = std::clamp(r0 - s.halo, int64_t{0}, rows - window);
            TensorMap inputs, outputs;
            if (k == 0) {
                inputs["latents"] = latents;
            } else {
                inputs["at"] = ints({static_cast<int32_t>(start)});
            }
            if (!last) {
                inputs["place"] = ints({static_cast<int32_t>((r0 - start) * s.scale),
                                        static_cast<int32_t>((r1 - r0) * s.scale), static_cast<int32_t>(r0 * s.scale)});
                const std::string written[] = {"written"};
                session.run(k, inputs, outputs, written);
                continue;
            }
            session.run(k, inputs, outputs, {});
            const HostTensor& out = outputs.at("image");
            if (r0 == 0) {
                Dims shape = out.shape();
                shape[shape.size() - 2] = rows * s.scale;
                image = HostTensor(out.dtype(), shape);
            }
            copy_rows(out, (r0 - start) * s.scale, image, r0 * s.scale, (r1 - r0) * s.scale);
        }
    }
    return image;
}

HostTensor seeded_noise(const Dims& shape, uint64_t seed) {
    std::mt19937_64 rng(seed);
    const auto uniform = [&rng]() {  // (0, 1]: 53 random bits
        return (static_cast<double>(rng() >> 11) + 1.0) * (1.0 / 9007199254740992.0);
    };
    HostTensor t(DType::F32, shape);
    float* p = t.data<float>();
    const int64_t n = t.numel();
    for (int64_t i = 0; i < n; i += 2) {
        const double r = std::sqrt(-2.0 * std::log(uniform()));
        const double a = 6.283185307179586476925286766559 * uniform();
        p[i] = static_cast<float>(r * std::cos(a));
        if (i + 1 < n) p[i + 1] = static_cast<float>(r * std::sin(a));
    }
    return t;
}

std::unique_ptr<ImageRunner> ImageRunner::create(const std::filesystem::path& dir, const ImageRunnerOptions& options) {
    std::unique_ptr<ImageRunner> r(new ImageRunner());
    r->options_ = options;
    r->model_ = load_image_model(dir);
    r->spec_ = r->model_->spec();
    if (!options.model_id.empty()) r->spec_.id = options.model_id;
    const ImageModelSpec& s = r->spec_;
    r->tokenizer_ = tok::Tokenizer::load(dir / s.tokenizer_dir);
    r->backend_ = make_backend(options.backend);

    SessionOptions text = options.session;
    if (!options.text_encoder_device.empty()) text.device = options.text_encoder_device;
    text.max_context = s.max_prompt_tokens;
    text.sequences = 1;
    auto start = std::chrono::steady_clock::now();
    const graph::Graph encoder = r->model_->text_encoder();
    r->text_ = r->backend_->compile(encoder, r->model_->weights(ImageComponent::TextEncoder), text);
    log::info("image: text encoder compiled in ", static_cast<int64_t>(ms_since(start)), " ms",
              text.device.empty() ? "" : " on ", text.device);

    // The denoiser's KV slots hold one prompt's rows a sequence (for KV-cached denoisers like Qwen-Image);
    // bidirectional single-stream denoisers (e.g., Ideogram 4.6) need no KV cache.
    SessionOptions dit = options.session;
    if (r->model_->bidirectional_denoiser()) {
        // No KV slots are allocated, so max_context is purely the sequence length ceiling (text + refs + image).
        dit.max_context = s.max_prompt_tokens + 65536;
        dit.sequences = 1;
    } else {
        dit.max_context = s.max_prompt_tokens;
        dit.sequences = 2;
    }
    start = std::chrono::steady_clock::now();
    const std::vector<graph::Graph> programs = r->model_->denoiser();
    std::vector<const graph::Graph*> list;
    for (const graph::Graph& g : programs)
        list.push_back(&g);
    r->denoiser_ = r->backend_->compile(list, r->model_->weights(ImageComponent::Denoiser), dit);
    log::info("image: denoiser compiled in ", static_cast<int64_t>(ms_since(start)), " ms");
    return r;
}

ImageRunner::~ImageRunner() = default;

HostTensor ImageRunner::encode(std::string_view prompt, std::vector<int32_t>* ids, bool has_references) {
    const PromptTokens p = model_->prompt_tokens(*tokenizer_, prompt, has_references);
    if (ids != nullptr) *ids = p.ids;
    TensorMap inputs, outputs;
    model_->text_encoder_inputs(p.ids, inputs);
    text_->reset();
    text_->run(inputs, outputs);
    text_->reset();
    text_->release_scratch();
    const HostTensor& hidden = outputs.at("hidden");
    return rows_of(hidden, p.skip, hidden.dim(0) - p.skip);
}

Session& ImageRunner::vae_encoder(int64_t width, int64_t height) {
    const std::pair<int64_t, int64_t> size{width, height};
    for (auto it = encoders_.begin(); it != encoders_.end(); ++it) {
        if (it->first == size) {
            encoders_.splice(encoders_.begin(), encoders_, it);
            return *encoders_.front().second;
        }
    }
    while (!encoders_.empty() && encoders_.size() >= std::max<size_t>(options_.decoders, 1))
        encoders_.pop_back();
    const auto start = std::chrono::steady_clock::now();
    const graph::Graph g = model_->vae_encoder(width, height);
    SessionOptions o = options_.session;
    o.sequences = 1;
    auto session = backend_->compile(g, model_->weights(ImageComponent::Decoder), o);
    encoders_.emplace_front(size, std::move(session));
    log::info("image: VAE encoder for ", width, "x", height, " compiled in ", static_cast<int64_t>(ms_since(start)),
              " ms");
    return *encoders_.front().second;
}

ImageRunner::Decoder& ImageRunner::decoder(int64_t width, int64_t height, double* compile_ms) {
    const std::pair<int64_t, int64_t> size{width, height};
    for (auto it = decoders_.begin(); it != decoders_.end(); ++it) {
        if (it->first == size) {
            decoders_.splice(decoders_.begin(), decoders_, it);
            return decoders_.front().second;
        }
    }
    while (!decoders_.empty() && decoders_.size() >= std::max<size_t>(options_.decoders, 1))
        decoders_.pop_back();
    const auto start = std::chrono::steady_clock::now();
    Decoder d;
    if (options_.decoder_band_elements >= 0) {
        d.stages = model_->decoder(width, height, options_.decoder_band_elements);
    } else {
        // What the device has left once the denoiser's values are gone, less the decoder's weights and scratch (its
        // convolutions' patches, its mid block's attention scores over every pixel: 1.5 GiB) and the buffers its
        // stages hand their outputs over in (f16 at f16 precision), over what a window takes a value of its widest:
        // about 5 values of that size at f32 (its plan reuses memory of values done with, not all of it). The
        // buffers depend on the windows: twice is enough to settle.
        const int64_t free = denoiser_->free_device_bytes();
        const int64_t element = options_.session.precision == DType::F16 ? 2 : 4;
        int64_t buffers = 0;
        for (int pass = 0; pass < 2; ++pass) {
            const int64_t band = free < 0 ? 0 : std::max<int64_t>(1, (free - (int64_t{3} << 29) - buffers) / (5 * 4));
            d.stages = model_->decoder(width, height, band);
            buffers = 0;
            for (const DecoderStage& s : d.stages)
                buffers += s.buffer_elements * element;
        }
    }
    std::vector<const graph::Graph*> programs;
    std::string windows;
    for (const DecoderStage& s : d.stages) {
        programs.push_back(&s.program);
        if (s.window < s.rows)
            windows += str_cat(windows.empty() ? "" : ", ", s.rows, " rows in windows of ", s.window);
    }
    SessionOptions o = options_.session;
    o.sequences = 1;
    d.session = backend_->compile(programs, model_->weights(ImageComponent::Decoder), o);
    decoders_.emplace_front(size, std::move(d));
    *compile_ms = ms_since(start);
    log::info("image: decoder for ", width, "x", height, " compiled in ", static_cast<int64_t>(*compile_ms), " ms",
              windows.empty() ? "" : " (", windows, windows.empty() ? "" : ")");
    return decoders_.front().second;
}

ImageResult ImageRunner::generate(const ImageRequest& request) {
    const auto start = std::chrono::steady_clock::now();
    ImageRequest req_sized = request;
    const bool auto_size = req_sized.width == 0 && req_sized.height == 0 && !req_sized.reference_images.empty();
    if (auto_size) {
        std::tie(req_sized.width, req_sized.height) = model_->default_edit_size(req_sized.reference_images[0]);
    }
    const ImageRequest r = resolve_image_request(spec(), std::move(req_sized));
    const bool guided = r.guidance > 1.0f;
    const bool has_refs = !r.reference_images.empty();
    ImageResult out;
    out.width = r.width;
    out.height = r.height;
    out.channels = spec().channels;
    out.timing.steps = r.steps;

    const HostTensor rows = encode(r.prompt, &out.prompt_ids, has_refs);
    HostTensor negative_rows;
    if (guided) negative_rows = encode(r.negative_prompt, nullptr, has_refs);
    out.timing.encode_ms = ms_since(start);

    auto phase = std::chrono::steady_clock::now();
    HostTensor bidir_cond;
    std::vector<std::pair<int64_t, int64_t>> ref_grids;
    if (model_->bidirectional_denoiser()) {
        TensorMap inputs, outputs;
        model_->prefix_inputs(rows, inputs);
        denoiser_->run(ImageModel::kPrefixProgram, inputs, outputs);
        HostTensor text_cond = outputs.at("cond");
        if (has_refs) {
            const std::vector<std::pair<int64_t, int64_t>> ref_sizes =
                model_->prepare_reference_sizes(r.reference_images);
            XS_CHECK(ref_sizes.size() == r.reference_images.size(), "image: reference size count mismatch");
            std::vector<HostTensor> parts;
            parts.push_back(std::move(text_cond));
            for (size_t k = 0; k < r.reference_images.size(); ++k) {
                const auto [rw, rh] = ref_sizes[k];
                const image::Image resized =
                    (r.reference_images[k].width == rw && r.reference_images[k].height == rh)
                        ? r.reference_images[k]
                        : image::resize_bicubic(r.reference_images[k], rw, rh);
                HostTensor img_t(DType::F32, {1, 3, rh, rw});
                float* p = img_t.data<float>();
                const int64_t hw = rw * rh;
                for (int64_t i = 0; i < hw; ++i) {
                    p[i] = static_cast<float>(resized.rgb[static_cast<size_t>(i * 3 + 0)]) * (2.0f / 255.0f) - 1.0f;
                    p[hw + i] = static_cast<float>(resized.rgb[static_cast<size_t>(i * 3 + 1)]) * (2.0f / 255.0f) - 1.0f;
                    p[2 * hw + i] =
                        static_cast<float>(resized.rgb[static_cast<size_t>(i * 3 + 2)]) * (2.0f / 255.0f) - 1.0f;
                }
                Session& enc = vae_encoder(rw, rh);
                TensorMap enc_in{{"image", std::move(img_t)}}, enc_out;
                enc.run(enc_in, enc_out);
                enc.release_scratch();
                const HostTensor& ref_lat = enc_out.at("latents");
                ref_grids.push_back(model_->reference_latent_grid(rw, rh));
                TensorMap ref_in, ref_out;
                model_->ref_prefix_inputs(ref_lat, ref_in);
                denoiser_->run(ImageModel::kRefPrefixProgram, ref_in, ref_out);
                parts.push_back(ref_out.at("cond"));
            }
            int64_t total_rows = 0;
            const int64_t dim = parts[0].dim(1);
            for (const HostTensor& part : parts) total_rows += part.dim(0);
            bidir_cond = HostTensor(parts[0].dtype(), {total_rows, dim});
            int64_t row_off = 0;
            for (const HostTensor& part : parts) {
                copy_rows(part, 0, bidir_cond, row_off, part.dim(0));
                row_off += part.dim(0);
            }
        } else {
            bidir_cond = std::move(text_cond);
        }
    } else {
        const auto prefix = [&](int64_t sequence, const HostTensor& prompt_rows) {
            TensorMap inputs, outputs;
            model_->prefix_inputs(prompt_rows, inputs);
            denoiser_->use(sequence);
            denoiser_->reset();
            const std::string only[] = {"hidden"};
            denoiser_->run(ImageModel::kPrefixProgram, inputs, outputs, only);
        };
        prefix(0, rows);
        if (guided) prefix(1, negative_rows);
    }
    out.timing.prefix_ms = ms_since(phase);

    phase = std::chrono::steady_clock::now();
    const Dims shape = model_->latent_shape(r.width, r.height);
    HostTensor latents = r.noise != nullptr ? r.noise->clone() : seeded_noise(shape, r.seed);
    XS_CHECK(latents.dtype() == DType::F32 && latents.shape() == shape, "image: the noise must be f32 ",
             dims_to_string(shape), ", got ", dims_to_string(latents.shape()));
    const std::vector<float> sigmas = model_->sigmas(r.width, r.height, r.steps);
    if (model_->bidirectional_denoiser()) {
        const int64_t cond_rows = bidir_cond.dim(0);
        const int64_t img_rows = latents.dim(0);
        const int64_t dim = bidir_cond.dim(1);
        HostTensor step_hidden(bidir_cond.dtype(), {cond_rows + img_rows, dim});
        copy_rows(bidir_cond, 0, step_hidden, 0, cond_rows);
        for (size_t i = 0; i + 1 < sigmas.size(); ++i) {
            TensorMap proj_in, proj_out;
            model_->img_proj_inputs(latents, proj_in);
            denoiser_->run(ImageModel::kImgProjProgram, proj_in, proj_out);
            copy_rows(proj_out.at("hidden"), 0, step_hidden, cond_rows, img_rows);

            TensorMap inputs, outputs;
            model_->bidirectional_step_inputs(r.width, r.height, rows.dim(0), ref_grids, step_hidden, sigmas[i],
                                              inputs);
            denoiser_->run(ImageModel::kStepProgram, inputs, outputs);
            const HostTensor& v_all = outputs.at("velocity");
            HostTensor v = rows_of(v_all, cond_rows, img_rows);
            euler(latents, v, sigmas[i + 1] - sigmas[i]);
        }
        denoiser_->release_scratch();
    } else {
        const auto velocity = [&](int64_t sequence, int64_t prompt_rows, float sigma) {
            TensorMap inputs, outputs;
            model_->step_inputs(r.width, r.height, prompt_rows, sigma, latents, inputs);
            denoiser_->use(sequence);
            denoiser_->run(ImageModel::kStepProgram, inputs, outputs);
            return outputs.at("velocity");
        };
        for (size_t i = 0; i + 1 < sigmas.size(); ++i) {
            HostTensor v = velocity(0, rows.dim(0), sigmas[i]);
            if (guided) guide(v, velocity(1, negative_rows.dim(0), sigmas[i]), r.guidance);
            euler(latents, v, sigmas[i + 1] - sigmas[i]);
        }
        denoiser_->use(0);
        denoiser_->release_scratch();  // the decoder's room
    }
    out.timing.denoise_ms = ms_since(phase);

    phase = std::chrono::steady_clock::now();
    double compile_ms = 0;
    const Decoder& dec = decoder(r.width, r.height, &compile_ms);
    out.decoded = run_decoder(*dec.session, dec.stages, latents);
    dec.session->release_scratch();  // the next image's denoiser's room
    // VaeImageProcessor.postprocess: x / 2 + 0.5 clamped to [0, 1], times 255, rounded half to even (numpy).
    const int64_t c = out.channels, hw = r.width * r.height;
    XS_CHECK(out.decoded.shape() == (Dims{c, r.height, r.width}), "image: the decoder gave ",
             dims_to_string(out.decoded.shape()));
    out.pixels.resize(static_cast<size_t>(hw * c));
    const float* d = out.decoded.data<float>();
    for (int64_t ch = 0; ch < c; ++ch) {
        for (int64_t p = 0; p < hw; ++p) {
            const float v = std::clamp(d[ch * hw + p] * 0.5f + 0.5f, 0.0f, 1.0f);
            out.pixels[static_cast<size_t>(p * c + ch)] = static_cast<uint8_t>(std::nearbyint(v * 255.0f));
        }
    }
    if (has_refs) {
        model_->postprocess_edit(r.reference_images, auto_size, r.snapback, out.width, out.height, out.pixels);
    }
    out.latents = std::move(latents);
    out.timing.decode_ms = ms_since(phase);
    out.timing.total_ms = ms_since(start);
    return out;
}

double ImageRunner::warm_up(int64_t width, int64_t height, int steps) {
    const auto start = std::chrono::steady_clock::now();
    ImageRequest r;
    r.prompt = "warm up";
    r.width = width;
    r.height = height;
    r.steps = steps;
    generate(r);
    return ms_since(start);
}

}  // namespace xs
