#include <algorithm>
#include <filesystem>
#include <vector>

#include "models/config_util.h"
#include "models/ideogram4_6/ideogram4_6.h"
#include "tokenizer/tokenizer.h"
#include "util/error.h"
#include "util/log.h"

namespace xs::ideogram4_6 {
namespace {

namespace fs = std::filesystem;

constexpr int kMaxSteps = 100;

class Ideogram46 final : public ImageModel {
public:
    Ideogram46(const fs::path& dir, Config cfg)
        : cfg_(std::move(cfg)),
          text_weights_(SafetensorsWeights::open_dir(dir / "text_encoder")),
          dit_weights_(SafetensorsWeights::open_dir(dir / "transformer")),
          vae_weights_(SafetensorsWeights::open_dir(dir / "vae")) {
        text_weights_->pair_bnb_nf4("language_model.");
        dit_weights_->pair_bnb_nf4();
        text_ = std::make_unique<qwen3::Decoder>(cfg_.text, *text_weights_, "language_model.", "");

        spec_.id = cfg::model_id(dir);
        spec_.arch = "ideogram4_6";
        spec_.default_width = 1024;
        spec_.default_height = 1024;
        spec_.size_multiple = cfg_.vae.scale * kPatchSize;  // 16
        spec_.min_side = kMinImageSide;                     // 256
        spec_.max_pixels = kMaxImagePixels;                 // 4096 * 4096
        spec_.default_steps = cfg_.scheduler.default_steps; // 12
        spec_.max_steps = kMaxSteps;
        spec_.default_guidance = 1.0f;                      // CFG-free
        spec_.channels = cfg_.vae.out_channels;             // 3 (RGB)
        spec_.latent_channels = cfg_.dit.in_channels;       // 128
        spec_.max_prompt_tokens = kMaxTextTokens;           // 2048
        spec_.tokenizer_dir = "tokenizer";
        spec_.supports_editing = true;
        spec_.supports_cfg = false;
        spec_.max_aspect_ratio = kMaxAspectRatio;
    }

    const ImageModelSpec& spec() const override { return spec_; }

    const WeightStore& weights(ImageComponent c) const override {
        switch (c) {
            case ImageComponent::TextEncoder:
                return *text_weights_;
            case ImageComponent::Denoiser:
                return *dit_weights_;
            case ImageComponent::Decoder:
                return *vae_weights_;
        }
        fail("ideogram4_6: no such component");
    }

    // Qwen3-VL 8B text encoder: extract the 13 tapped layers (0, 3, ..., 33, 35) and interleave with tap fastest:
    // stack(13, T, 4096) -> permute(1, 2, 0) -> reshape(T, 53248).
    graph::Graph text_encoder() const override {
        graph::Graph g;
        const qwen3::Decoder::Inputs in = text_->inputs(g);
        std::vector<graph::Value> taps;
        taps.reserve(kTextTapLayers.size());
        size_t next_tap = 0;
        const int64_t hidden_size = cfg_.text.hidden_size;
        text_->layers(g, text_->embed(g, in.ids), in.pos, [&](int64_t layer, graph::Value h) {
            if (next_tap < kTextTapLayers.size() && layer == kTextTapLayers[next_tap]) {
                taps.push_back(g.reshape(h, {graph::kT, hidden_size, 1}));
                ++next_tap;
            }
            return h;
        });
        XS_CHECK(taps.size() == kTextTapLayers.size(), "ideogram4_6: captured ", taps.size(), " text taps, expected ",
                 kTextTapLayers.size());
        const graph::Value stacked = g.concat(taps, 2);  // [kT, 4096, 13]
        g.output("hidden", g.reshape(stacked, {graph::kT, hidden_size * static_cast<int64_t>(kTextTapLayers.size())}));
        g.validate();
        return g;
    }

    PromptTokens prompt_tokens(const tok::Tokenizer& tokenizer, std::string_view prompt) const override {
        return prompt_tokens(tokenizer, prompt, false);
    }

    PromptTokens prompt_tokens(const tok::Tokenizer& tokenizer, std::string_view prompt,
                               bool has_references) const override {
        PromptTokens p;
        p.ids = tokenizer.encode(prompt_template(prompt, has_references));
        p.skip = 0;
        XS_CHECK(!p.ids.empty(), "ideogram4_6: empty prompt tokenization");
        if (static_cast<int64_t>(p.ids.size()) > spec_.max_prompt_tokens) {
            fail("the prompt is ", p.ids.size(), " tokens in the model's template; at most ", spec_.max_prompt_tokens,
                 " are read");
        }
        return p;
    }

    void text_encoder_inputs(std::span<const int32_t> ids, TensorMap& inputs) const override {
        text_->token_inputs(ids, 0, inputs);
    }

    bool bidirectional_denoiser() const override { return true; }

    std::vector<graph::Graph> denoiser() const override { return denoiser_programs(cfg_.dit, *dit_weights_); }

    void prefix_inputs(const HostTensor& rows, TensorMap& inputs) const override { inputs["text"] = rows; }

    void ref_prefix_inputs(const HostTensor& ref_latents, TensorMap& inputs) const override {
        inputs["ref_latents"] = ref_latents;
    }

    void img_proj_inputs(const HostTensor& latents, TensorMap& inputs) const override { inputs["latents"] = latents; }

    void step_inputs(int64_t, int64_t, int64_t, float, const HostTensor&, TensorMap&) const override {
        fail("ideogram4_6: use bidirectional_step_inputs");
    }

    void bidirectional_step_inputs(int64_t width, int64_t height, int64_t text_rows,
                                   std::span<const std::pair<int64_t, int64_t>> ref_grids, const HostTensor& hidden,
                                   float sigma, TensorMap& inputs) const override {
        const int64_t cell = cfg_.vae.scale * kPatchSize;
        const int64_t grid_h = height / cell;
        const int64_t grid_w = width / cell;
        inputs["hidden"] = hidden;
        inputs["positions"] = build_position_ids(text_rows, ref_grids, grid_h, grid_w);
        inputs["t_emb"] = time_embedding(sigma, cfg_.dit.emb_dim);
    }

    std::vector<float> sigmas(int64_t width, int64_t height, int steps) const override {
        return logit_normal_sigmas(width, height, steps, cfg_.scheduler);
    }

    Dims latent_shape(int64_t width, int64_t height) const override {
        XS_CHECK(width % spec_.size_multiple == 0 && height % spec_.size_multiple == 0, "ideogram4_6: ", width, "x",
                 height, " is not a multiple of ", spec_.size_multiple);
        return {(height / spec_.size_multiple) * (width / spec_.size_multiple), cfg_.dit.in_channels};
    }

    std::pair<int64_t, int64_t> default_edit_size(const image::Image& first_ref) const override {
        return snap_reference_size(first_ref.width, first_ref.height);
    }

    std::vector<std::pair<int64_t, int64_t>> prepare_reference_sizes(std::span<const image::Image> refs) const override {
        return check_reference_sizes(refs);
    }

    graph::Graph vae_encoder(int64_t width, int64_t height) const override {
        return vae_encoder_graph(cfg_.vae, *vae_weights_, width, height);
    }

    std::pair<int64_t, int64_t> reference_latent_grid(int64_t width, int64_t height) const override {
        const int64_t step = cfg_.vae.scale * kRefPatchSize;
        return {height / step, width / step};
    }

    void postprocess_edit(const std::vector<image::Image>& refs, bool auto_size, bool snapback, int64_t& width,
                          int64_t& height, std::vector<uint8_t>& pixels) const override {
        if (refs.empty()) return;
        const image::Image& ref0 = refs[0];
        if (auto_size && (width != ref0.width || height != ref0.height)) {
            image::Image cur{width, height, std::move(pixels)};
            image::Image resized = image::resize_bicubic(cur, ref0.width, ref0.height);
            width = resized.width;
            height = resized.height;
            pixels = std::move(resized.rgb);
        }
        if (snapback && width == ref0.width && height == ref0.height) {
            diff_snapback(pixels, ref0, width, height);
        }
    }

    std::vector<DecoderStage> decoder(int64_t width, int64_t height, int64_t band_elements) const override {
        return vae_decoder_stages(cfg_.vae, *vae_weights_, width, height, band_elements);
    }

private:
    Config cfg_;
    std::unique_ptr<SafetensorsWeights> text_weights_, dit_weights_, vae_weights_;
    std::unique_ptr<qwen3::Decoder> text_;
    ImageModelSpec spec_;
};

}  // namespace

std::unique_ptr<ImageModel> load(const fs::path& dir) {
    Config cfg = parse_config(dir);
    XS_CHECK(fs::exists(dir / "tokenizer" / "tokenizer.json") || fs::exists(dir / "tokenizer" / "vocab.json"),
             "ideogram4_6: ", (dir / "tokenizer").string(), " holds no tokenizer");
    auto model = std::make_unique<Ideogram46>(dir, std::move(cfg));
    const ImageModelSpec& s = model->spec();
    log::info("image model ", s.id, " (", s.arch, "): RGB, ", s.default_width, "x", s.default_height, " and ",
              s.default_steps, " steps by default (text-to-image + editing)");
    return model;
}

}  // namespace xs::ideogram4_6
