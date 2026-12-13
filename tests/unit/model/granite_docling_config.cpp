#include <cmath>
#include <string>

#include <doctest/doctest.h>
#include <nlohmann/json.hpp>

#include "models/granite_docling/granite_docling.h"
#include "server/ocr_handlers.h"
#include "server/openai_request.h"
#include "util/base64.h"

namespace xs::granite_docling {
namespace {

nlohmann::json sample_config() {
    return nlohmann::json::parse(R"({
        "architectures": ["GraniteDoclingForConditionalGeneration"],
        "image_token_id": 100337,
        "model_type": "granite_docling",
        "tie_word_embeddings": true,
        "text_config": {
            "attention_bias": false,
            "attention_multiplier": 0.0078125,
            "bos_token_id": 100257,
            "embedding_multiplier": 12,
            "eos_token_id": 100257,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "intermediate_size": 8192,
            "logits_scaling": 8,
            "max_position_embeddings": 131072,
            "mlp_bias": false,
            "num_attention_heads": 16,
            "num_hidden_layers": 24,
            "num_key_value_heads": 4,
            "pad_token_id": 100256,
            "residual_multiplier": 0.22,
            "rms_norm_eps": 1e-05,
            "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
            "tie_word_embeddings": true,
            "vocab_size": 133800
        },
        "vision_config": {
            "deepstack_visual_indexes": [8, 16, 24],
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 1152,
            "image_size": 512,
            "intermediate_size": 4304,
            "layer_norm_eps": 1e-06,
            "num_attention_heads": 16,
            "num_channels": 3,
            "num_hidden_layers": 27,
            "out_hidden_size": 2048,
            "patch_size": 16,
            "scale_factor": 2,
            "use_fine_route": false
        }
    })");
}

TEST_CASE("granite_docling: config parsing") {
    const Config cfg = parse_config(sample_config());
    CHECK(cfg.image_token_id == 100337);
    CHECK(cfg.text.hidden_size == 2048);
    CHECK(cfg.text.num_hidden_layers == 24);
    CHECK(cfg.text.num_attention_heads == 16);
    CHECK(cfg.text.num_key_value_heads == 4);
    CHECK(cfg.text.head_dim() == 128);
    CHECK(cfg.text.embedding_multiplier == doctest::Approx(12.0));
    CHECK(cfg.text.attention_multiplier == doctest::Approx(0.0078125));
    CHECK(cfg.text.residual_multiplier == doctest::Approx(0.22));
    CHECK(cfg.text.logits_scaling == doctest::Approx(8.0));
    CHECK(cfg.text.rope_theta == doctest::Approx(10000000.0));

    CHECK(cfg.vision.hidden_size == 1152);
    CHECK(cfg.vision.num_hidden_layers == 27);
    CHECK(cfg.vision.head_dim() == 72);
    CHECK(cfg.vision.patches_per_tile() == 1024);
    CHECK(cfg.vision.tokens_per_tile() == 256);
    REQUIRE(cfg.vision.deepstack_visual_indexes.size() == 3);
    CHECK(cfg.vision.deepstack_visual_indexes[0] == 8);
    CHECK(cfg.vision.deepstack_visual_indexes[1] == 16);
    CHECK(cfg.vision.deepstack_visual_indexes[2] == 24);
}

TEST_CASE("granite_docling: tile grid and spread rule") {
    ProcessorConfig p;
    // Small square image -> 1x1 (area 512x512 <= 0.5 * 512*512 * 4)
    CHECK(page_tile_grid(512, 512, p) == std::pair<int64_t, int64_t>{1, 1});
    // Larger square image (1024x1024): area = 4*tile_area > 0.5*4*tile_area -> 2x2
    CHECK(page_tile_grid(1024, 1024, p) == std::pair<int64_t, int64_t>{2, 2});
    // Standard portrait letter page (~1700x2200, aspect ~0.7727 -> 3 cols x 4 rows = 0.75, or 7/9 etc.)
    const auto [rows, cols] = page_tile_grid(2200, 1700, p);
    CHECK(rows >= 1);
    CHECK(cols >= 1);
    CHECK(rows * cols <= p.max_patches);
    // Spread rule: large 2-page landscape spread (4000x6000, aspect=1.5 <= 2.5, shrunk below 0.75 at max_patches=32)
    const auto [sr, sc] = page_tile_grid(4000, 6000, p);
    CHECK(sr * sc > 32);
    CHECK(sr * sc <= 54);
}

TEST_CASE("granite_docling: 2D sinusoidal position embedding layout [columns | rows]") {
    const HostTensor pe = sinusoidal_2d_pos_embed(16, 2048);
    REQUIRE(pe.shape() == Dims{256, 2048});
    const float* d = pe.data<float>();
    // At (h=0, w=0): sin_w=0, cos_w=1, sin_h=0, cos_h=1
    CHECK(d[0] == doctest::Approx(0.0f));
    CHECK(d[512] == doctest::Approx(1.0f));
    CHECK(d[1024] == doctest::Approx(0.0f));
    CHECK(d[1536] == doctest::Approx(1.0f));
    // At (h=0, w=1): row 1 -> sin_w[0] = sin(1), cos_w[0] = cos(1), sin_h[0] = 0, cos_h[0] = 1
    const float* r01 = d + 1 * 2048;
    CHECK(r01[0] == doctest::Approx(std::sin(1.0f)));
    CHECK(r01[512] == doctest::Approx(std::cos(1.0f)));
    CHECK(r01[1024] == doctest::Approx(0.0f));
    CHECK(r01[1536] == doctest::Approx(1.0f));
    // At (h=1, w=0): row 16 -> sin_w[0] = 0, cos_w[0] = 1, sin_h[0] = sin(1), cos_h[0] = cos(1)
    const float* r10 = d + 16 * 2048;
    CHECK(r10[0] == doctest::Approx(0.0f));
    CHECK(r10[512] == doctest::Approx(1.0f));
    CHECK(r10[1024] == doctest::Approx(std::sin(1.0f)));
    CHECK(r10[1536] == doctest::Approx(std::cos(1.0f)));
}

TEST_CASE("granite_docling: doclang_to_markdown conversion") {
    const std::string doclang =
        R"(<doclang><heading level="1"><location value="10"/><location value="20"/><location value="300"/><location value="40"/>Docling Report</heading>)"
        R"(<text><location value="10"/><location value="50"/><location value="500"/><location value="90"/>Hello <bold>world</bold> and <inline class="formula">x &lt; y</inline>.</text>)"
        R"(<otsl><ched/>Model<ched/>Score<nl/><fcel/>Granite<fcel/>95.8<nl/></otsl>)"
        R"(<formula>E = mc^2</formula></doclang>)";
    const std::string md = doclang_to_markdown(doclang);
    CHECK(md.find("# Docling Report") != std::string::npos);
    CHECK(md.find("Hello **world**") != std::string::npos);
    CHECK(md.find("| Model | Score |") != std::string::npos);
    CHECK(md.find("| --- | --- |") != std::string::npos);
    CHECK(md.find("| Granite | 95.8 |") != std::string::npos);
    CHECK(md.find("$$\nE = mc^2\n$$") != std::string::npos);
    CHECK(md.find("<location") == std::string::npos);
}

TEST_CASE("server: parse_ocr_json and ocr_response_json") {
    const uint8_t png_stub[4] = {0x89, 'P', 'N', 'G'};
    const std::string data_url = "data:image/png;base64," + base64_encode(png_stub);
    const nlohmann::json body = {
        {"model", "granite-docling-v2-2b"},
        {"document", {{"type", "image_url"}, {"image_url", data_url}}},
        {"prompt", "<doclang> [<table>]"},
        {"max_tokens", 2048},
        {"temperature", 0.0},
    };
    const server::OcrRequest req = server::parse_ocr_json(body);
    CHECK(req.image_bytes.size() == 4);
    CHECK(req.prompt == "<doclang> [<table>]");
    REQUIRE(req.max_tokens.has_value());
    CHECK(*req.max_tokens == 2048);
    CHECK(req.temperature == doctest::Approx(0.0f));

    GenerateStats stats;
    stats.prompt_tokens = 1800;
    stats.generated_tokens = 320;
    const auto resp = server::ocr_response_json("granite-docling-v2-2b", "# Hello", "<doclang># Hello</doclang>",
                                                1700, 2200, 12345, stats);
    CHECK(resp["model"] == "granite-docling-v2-2b");
    REQUIRE(resp["pages"].size() == 1);
    CHECK(resp["pages"][0]["index"] == 0);
    CHECK(resp["pages"][0]["markdown"] == "# Hello");
    CHECK(resp["pages"][0]["doctags"] == "<doclang># Hello</doclang>");
    CHECK(resp["pages"][0]["dimensions"]["width"] == 1700);
    CHECK(resp["pages"][0]["dimensions"]["height"] == 2200);
    CHECK(resp["usage_info"]["pages_processed"] == 1);
    CHECK(resp["usage_info"]["doc_size_bytes"] == 12345);
}

}  // namespace
}  // namespace xs::granite_docling
