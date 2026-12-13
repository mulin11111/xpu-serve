#pragma once

// The image runtime: one text-to-image model on a device (its text encoder on the same device or another). It
// tokenizes the prompt, runs the text encoder, keys the prompt's rows into the denoiser's KV slots (the negative
// prompt's into a second sequence for guidance), runs the flow schedule a step a run with the Euler update and
// classifier-free guidance on the host, and decodes the latents with the decoder's stages for the image's size (the
// last few sizes kept compiled), the later stages over windows of rows. Calls run one at a time.

#include <cstdint>
#include <filesystem>
#include <list>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "backend/backend.h"
#include "models/image_model.h"

namespace xs {
namespace tok {
class Tokenizer;
}

struct ImageRunnerOptions {
    std::string backend = "sycl";
    SessionOptions session;           // the denoiser's and the decoder's device and precision
    std::string text_encoder_device;  // empty: session.device
    size_t decoders = 2;              // decoders (one per image size) kept compiled
    // The decoder's windows: the most elements one of a window's values holds; 0 runs each stage over its whole
    // input; below 0 sizes them to the device memory left beside the weights (each stage whole where that fits).
    int64_t decoder_band_elements = -1;
    std::string model_id;  // what /v1/models calls it; empty: the model directory's name
};

struct ImageRequest {
    std::string prompt;
    std::string negative_prompt;  // read with guidance above 1
    int64_t width = 0;            // 0: the model's default size (or snapped first reference image size for edits)
    int64_t height = 0;
    int steps = 0;       // 0: the model's default
    float guidance = 0;  // the true CFG scale; 0: the model's default
    uint64_t seed = 0;
    const HostTensor* noise = nullptr;  // the initial latents [tokens, latent_channels], for reproducing a reference
    std::vector<image::Image> reference_images;  // 1+ images for image editing (empty: text-to-image)
    bool snapback = true;                        // preserve unedited regions on reference-size edits when supported
};

struct ImageTiming {
    double encode_ms = 0;   // tokenizer and text encoder, both prompts
    double prefix_ms = 0;   // the denoiser's prefix programs
    double denoise_ms = 0;  // the flow steps
    double decode_ms = 0;   // the decoder, and its compile when the size is new
    double total_ms = 0;
    int steps = 0;
};

struct ImageResult {
    int64_t width = 0;
    int64_t height = 0;
    int64_t channels = 0;
    std::vector<uint8_t> pixels;  // row-major, `channels` interleaved values a pixel (RGB or RGBA)
    HostTensor latents;           // the denoised latents [tokens, latent_channels]
    HostTensor decoded;           // the decoder's output [channels, height, width], in [-1, 1]
    std::vector<int32_t> prompt_ids;
    ImageTiming timing;
};

// The request with the model's defaults filled in, checked against the spec: throws xs::Error naming what is out of
// range (the size, the steps, a negative prompt without guidance).
ImageRequest resolve_image_request(const ImageModelSpec& spec, ImageRequest r);

class ImageRunner {
public:
    static std::unique_ptr<ImageRunner> create(const std::filesystem::path& dir, const ImageRunnerOptions& options);
    ~ImageRunner();
    ImageRunner(const ImageRunner&) = delete;
    ImageRunner& operator=(const ImageRunner&) = delete;

    const ImageModelSpec& spec() const { return spec_; }
    // A generation; the request goes through resolve_image_request first.
    ImageResult generate(const ImageRequest& request);
    // The text encoder's rows of a prompt the denoiser reads (past the template's system turn) [N, D], and its ids.
    HostTensor encode(std::string_view prompt, std::vector<int32_t>* ids = nullptr, bool has_references = false);
    // A generation of `steps` steps at this size, run to compile and warm the programs it uses. Returns its ms.
    double warm_up(int64_t width, int64_t height, int steps);

private:
    ImageRunner() = default;
    struct Decoder {
        std::vector<DecoderStage> stages;
        std::unique_ptr<Session> session;  // the stages' programs in order
    };
    Decoder& decoder(int64_t width, int64_t height, double* compile_ms);
    Session& vae_encoder(int64_t width, int64_t height);

    std::unique_ptr<ImageModel> model_;
    ImageModelSpec spec_;  // the model's, under ImageRunnerOptions::model_id
    std::unique_ptr<tok::Tokenizer> tokenizer_;
    std::unique_ptr<Backend> backend_;
    ImageRunnerOptions options_;
    std::unique_ptr<Session> text_;
    std::unique_ptr<Session> denoiser_;
    std::list<std::pair<std::pair<int64_t, int64_t>, Decoder>> decoders_;  // most recent first
    std::list<std::pair<std::pair<int64_t, int64_t>, std::unique_ptr<Session>>> encoders_;
};

// The decoder's stages (ImageModel::decoder) compiled in `session` as its programs in order, run over `latents`: a
// stage with windows runs over windows of `window` rows, each giving the output rows of the input rows it owns (at
// least `halo` rows from each of its edges inside the input). Returns the last stage's "image".
HostTensor run_decoder(Session& session, std::span<const DecoderStage> stages, const HostTensor& latents);

// Initial latents of `shape` from `seed`: standard normal values, the same on every platform (Box-Muller over a
// 64-bit Mersenne Twister).
HostTensor seeded_noise(const Dims& shape, uint64_t seed);

}  // namespace xs
