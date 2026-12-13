#include <doctest/doctest.h>

#include <cmath>
#include <cstring>
#include <vector>

#include "hub/select.h"
#include "image/encode.h"
#include "models/ideogram4_6/ideogram4_6.h"
#include "quant/block_decode.h"
#include "quant/block_tables.h"
#include "server/image_handlers.h"

using namespace xs;
using namespace xs::ideogram4_6;

TEST_SUITE("ideogram4_6") {
    TEST_CASE("NF4 block format decodes exact absmax * kNf4Table[q]") {
        CHECK(block_format_name(BlockFormat::NF4) == "NF4");
        CHECK(block_format_from_name("NF4") == BlockFormat::NF4);
        CHECK(block_layout(BlockFormat::NF4).bytes == 36);
        CHECK(block_layout(BlockFormat::NF4).weights == 64);

        uint8_t blk[36] = {};
        const float absmax = 0.375f;
        std::memcpy(blk, &absmax, sizeof(absmax));
        for (int j = 0; j < 32; ++j) {
            const uint8_t lo = static_cast<uint8_t>((2 * j) & 0xF);
            const uint8_t hi = static_cast<uint8_t>((2 * j + 1) & 0xF);
            blk[4 + j] = static_cast<uint8_t>(lo | (hi << 4));
        }
        float out[64] = {};
        quant::decode_blocks(BlockFormat::NF4, blk, 1, out);
        for (int i = 0; i < 64; ++i) {
            const float want = absmax * quant::kNf4Table[static_cast<size_t>(i & 0xF)];
            CHECK(out[i] == doctest::Approx(want).epsilon(1e-7));
        }
    }

    TEST_CASE("logit_normal_sigmas ascends monotonically from t_min to t_max") {
        SchedulerConfig cfg;
        const std::vector<float> s = logit_normal_sigmas(1024, 1024, 12, cfg);
        REQUIRE(s.size() == 13);
        const float t_min = static_cast<float>(1.0 / (1.0 + std::exp(9.0)));
        const float t_max = static_cast<float>(1.0 / (1.0 + std::exp(-7.5)));
        CHECK(s.front() == doctest::Approx(t_min).epsilon(1e-6));
        CHECK(s.back() == doctest::Approx(t_max).epsilon(1e-6));
        for (size_t i = 0; i + 1 < s.size(); ++i) CHECK(s[i] < s[i + 1]);
        // At midpoint u = 0.5, ndtri(0.5) = 0, mean = 1.25 + 0.25 * ln(4) = 1.59657359.
        const double mean = 1.25 + 0.25 * std::log(4.0);
        const double mid = 1.0 - 1.0 / (1.0 + std::exp(-mean));
        CHECK(s[6] == doctest::Approx(mid).epsilon(1e-5));
    }

    TEST_CASE("MRoPE pair axes interleave H and W over first 60 pairs and T elsewhere") {
        DitConfig c;
        const std::vector<int32_t> axes = mrope_pair_axes(c);
        REQUIRE(axes.size() == 128);
        int cnt[3] = {};
        for (int i = 0; i < 128; ++i) {
            ++cnt[axes[static_cast<size_t>(i)]];
            if (i < 60 && i % 3 == 1) CHECK(axes[static_cast<size_t>(i)] == 1);
            else if (i < 60 && i % 3 == 2) CHECK(axes[static_cast<size_t>(i)] == 2);
            else CHECK(axes[static_cast<size_t>(i)] == 0);
        }
        CHECK(cnt[0] == 88);
        CHECK(cnt[1] == 20);
        CHECK(cnt[2] == 20);
    }

    TEST_CASE("position IDs align text, multi-reference blocks, and 65536-offset output grid") {
        const std::vector<std::pair<int64_t, int64_t>> refs = {{2, 3}, {2, 2}};
        const HostTensor pos = build_position_ids(4, refs, 2, 2);
        REQUIRE(pos.shape() == (Dims{4 + 6 + 4 + 4, 3}));
        const int32_t* p = pos.data<int32_t>();
        // Text rows 0..3: (i, i, i).
        for (int i = 0; i < 4; ++i) {
            CHECK(p[i * 3 + 0] == i);
            CHECK(p[i * 3 + 1] == i);
            CHECK(p[i * 3 + 2] == i);
        }
        // First ref starts at min == 4: (4, 4, 4) .. (4, 5, 6); next_start = 1 + 3 = 4 -> offset = 5 -> shifted +3 = 8.
        CHECK(p[4 * 3 + 0] == 4);
        CHECK(p[4 * 3 + 1] == 4);
        CHECK(p[4 * 3 + 2] == 4);
        CHECK(p[9 * 3 + 0] == 4);
        CHECK(p[9 * 3 + 1] == 5);
        CHECK(p[9 * 3 + 2] == 6);
        CHECK(p[10 * 3 + 0] == 8);
        CHECK(p[10 * 3 + 1] == 8);
        CHECK(p[10 * 3 + 2] == 8);
        // Output image starts at row 14 with offset 65536.
        CHECK(p[14 * 3 + 0] == 65536);
        CHECK(p[14 * 3 + 1] == 65536);
        CHECK(p[14 * 3 + 2] == 65536);
        CHECK(p[17 * 3 + 0] == 65536);
        CHECK(p[17 * 3 + 1] == 65537);
        CHECK(p[17 * 3 + 2] == 65537);
    }

    TEST_CASE("prompt template adds assistant turn only for text-to-image") {
        CHECK(prompt_template("hello", false) == "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n");
        CHECK(prompt_template("hello", true) == "<|im_start|>user\nhello<|im_end|>\n");
    }

    TEST_CASE("snap_reference_size snaps to multiples of 32") {
        CHECK(snap_reference_size(1000, 750) == std::pair<int64_t, int64_t>{992, 736});
        CHECK(snap_reference_size(1024, 1024) == std::pair<int64_t, int64_t>{1024, 1024});
    }

    TEST_CASE("diff_snapback restores untouched regions and keeps edited core") {
        const int64_t w = 64, h = 64;
        image::Image ref{w, h, std::vector<uint8_t>(static_cast<size_t>(w * h * 3), 100)};
        std::vector<uint8_t> out = ref.rgb;
        // Edit a bright 24x24 patch in the center, plus a tiny 2-level drift on the corner.
        out[0] = 102;
        for (int64_t y = 20; y < 44; ++y) {
            for (int64_t x = 20; x < 44; ++x) {
                const size_t i = static_cast<size_t>((y * w + x) * 3);
                out[i + 0] = 240;
                out[i + 1] = 20;
                out[i + 2] = 20;
            }
        }
        diff_snapback(out, ref, w, h, 15.0f, 2.0f, 4.0f, false);
        // Far corner snaps back cleanly to reference (100).
        CHECK(out[0] == 100);
        // Center of edited patch stays edited.
        const size_t mid = static_cast<size_t>((32 * w + 32) * 3);
        CHECK(out[mid + 0] == 240);
        CHECK(out[mid + 1] == 20);
    }

    TEST_CASE("hub spec redirects Ideogram 4.6 dev and fp8 to nf4 and strips HF URLs") {
        CHECK(hub::parse_hub_spec("ideogram-ai/Ideogram-4.6-dev").repo == "ideogram-ai/Ideogram-4.6-dev-nf4");
        CHECK(hub::parse_hub_spec("ideogram-ai/Ideogram-4.6-dev-fp8").repo == "ideogram-ai/Ideogram-4.6-dev-nf4");
        CHECK(hub::parse_hub_spec("ideogram-ai/Ideogram-4.6-dev-nf4").repo == "ideogram-ai/Ideogram-4.6-dev-nf4");
        CHECK(hub::parse_hub_spec("https://huggingface.co/ideogram-ai/Ideogram-4.6-dev").repo ==
              "ideogram-ai/Ideogram-4.6-dev-nf4");
        CHECK(hub::parse_hub_spec("https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8/").repo ==
              "ideogram-ai/Ideogram-4.6-dev-nf4");

        // magic_prompt_lora/ is skipped during file selection.
        hub::RepoListing listing;
        listing.repo = "ideogram-ai/Ideogram-4.6-dev-nf4";
        listing.files = {{"model_index.json", 512},
                         {"transformer/diffusion_pytorch_model-00001-of-00002.safetensors", 1000},
                         {"magic_prompt_lora/adapter_model.safetensors", 2900000000LL}};
        const hub::Selection sel = hub::select_files(listing, hub::parse_hub_spec(listing.repo), hub::FileRole::Model);
        REQUIRE(sel.paths.size() == 2);
        CHECK(sel.paths[0] == "model_index.json");
        CHECK(sel.paths[1] == "transformer/diffusion_pytorch_model-00001-of-00002.safetensors");
    }

    TEST_CASE("POST /v1/images/edits JSON parser decodes base64 images and enforces editing capability") {
        ImageModelSpec spec;
        spec.id = "ideogram-4.6-dev-nf4";
        spec.arch = "ideogram4_6";
        spec.default_width = 1024;
        spec.default_height = 1024;
        spec.size_multiple = 16;
        spec.min_side = 256;
        spec.max_pixels = kMaxImagePixels;
        spec.default_steps = 12;
        spec.max_steps = 100;
        spec.default_guidance = 1.0f;
        spec.channels = 3;
        spec.supports_editing = true;
        spec.supports_cfg = false;

        std::vector<uint8_t> rgb(16 * 16 * 3, 200);
        const std::vector<uint8_t> png = image::encode_png(rgb, 16, 16, 3);
        // Base64 encode via data URL.
        static constexpr char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string b64;
        for (size_t i = 0; i < png.size(); i += 3) {
            const uint32_t v = (static_cast<uint32_t>(png[i]) << 16) |
                               (i + 1 < png.size() ? static_cast<uint32_t>(png[i + 1]) << 8 : 0) |
                               (i + 2 < png.size() ? static_cast<uint32_t>(png[i + 2]) : 0);
            b64.push_back(kB64[(v >> 18) & 63]);
            b64.push_back(kB64[(v >> 12) & 63]);
            b64.push_back(i + 1 < png.size() ? kB64[(v >> 6) & 63] : '=');
            b64.push_back(i + 2 < png.size() ? kB64[v & 63] : '=');
        }

        const server::RequestJson body = {{"prompt", "turn background blue"},
                                          {"images", {"data:image/png;base64," + b64}},
                                          {"num_inference_steps", 8},
                                          {"snapback", false}};
        const server::ImagesRequest parsed = server::parse_images_edit_json(body, spec, 42);
        CHECK(parsed.image.prompt == "turn background blue");
        CHECK(parsed.image.steps == 8);
        CHECK(parsed.image.seed == 42);
        CHECK(parsed.image.snapback == false);
        REQUIRE(parsed.image.reference_images.size() == 1);
        CHECK(parsed.image.reference_images[0].width == 16);
        CHECK(parsed.image.reference_images[0].height == 16);

        // Editing rejected on text-only models.
        spec.supports_editing = false;
        CHECK_THROWS_AS(server::parse_images_edit_json(body, spec, 42), server::InvalidRequest);
    }
}
