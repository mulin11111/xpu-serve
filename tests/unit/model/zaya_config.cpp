// ZAYA config parsing (zaya): the ZAYA1.5-8B-Diffusion layout, and what it refuses by name.

#include <doctest/doctest.h>
#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <vector>

#include "backend/backend.h"
#include "engine/engine.h"
#include "models/model.h"
#include "models/zaya/zaya.h"
#include "util/error.h"

namespace {

using nlohmann::json;
using xs::zaya::LayerType;

json zaya15_config() {
    json layers = json::array();
    for (int i = 0; i < 40; ++i) layers.push_back("hybrid");
    return {{"model_type", "zaya"},
            {"vocab_size", 262272},
            {"hidden_size", 2048},
            {"num_hidden_layers", 40},
            {"num_attention_heads", 8},
            {"num_key_value_heads", 2},
            {"head_dim", 128},
            {"moe_intermediate_size", 2048},
            {"num_experts", 16},
            {"num_experts_per_tok", 1},
            {"router_hidden_size", 256},
            {"max_position_embeddings", 131072},
            {"rms_norm_eps", 1e-5},
            {"tie_word_embeddings", true},
            {"hidden_act", "silu"},
            {"attention_bias", false},
            {"lm_head_bias", false},
            {"cca_time0", 2},
            {"cca_time1", 2},
            {"partial_rotary_factor", 0.5},
            {"layer_types", layers},
            {"rope_parameters", {{"hybrid", {{"rope_type", "default"}, {"rope_theta", 5000000.0}, {"partial_rotary_factor", 0.5}}}}},
            {"single_forward", {{"block_size", 16}, {"draft_head_type", "dspark_markov"}, {"markov_rank", 256}, {"mask_token_id", 4}}}};
}

}  // namespace

TEST_CASE("zaya config: ZAYA1.5-8B-Diffusion layout") {
    const xs::zaya::Config c = xs::zaya::parse_config(zaya15_config());
    CHECK(c.vocab_size == 262272);
    CHECK(c.hidden_size == 2048);
    CHECK(c.num_layers == 40);
    CHECK(c.num_heads == 8);
    CHECK(c.num_kv_heads == 2);
    CHECK(c.head_dim == 128);
    CHECK(c.moe_intermediate_size == 2048);
    CHECK(c.num_experts == 16);
    CHECK(c.num_experts_per_tok == 1);
    CHECK(c.router_hidden_size == 256);
    CHECK(c.max_position == 131072);
    CHECK(c.rms_norm_eps == doctest::Approx(1e-5));
    CHECK(c.tie_word_embeddings);
    CHECK(c.hybrid_rope.theta == doctest::Approx(5000000.0));
    CHECK(c.hybrid_rope.partial_rotary_factor == doctest::Approx(0.5));
    REQUIRE(c.layer_types.size() == 40);
    CHECK(c.layer_types[0] == LayerType::Hybrid);
    REQUIRE(c.single_forward.has_value());
    CHECK(c.single_forward->block_size == 16);
    CHECK(c.single_forward->markov_rank == 256);
    CHECK(c.single_forward->mask_token_id == 4);
    CHECK(c.single_forward->draft_temperature_scale == doctest::Approx(0.6));
}

TEST_CASE("zaya config: refuses unsupported variants by name") {
    {
        json c = zaya15_config();
        c["attention_bias"] = true;
        CHECK_THROWS_WITH_AS(xs::zaya::parse_config(c), doctest::Contains("attention_bias"), xs::Error);
    }
    {
        json c = zaya15_config();
        c["lm_head_bias"] = true;
        CHECK_THROWS_WITH_AS(xs::zaya::parse_config(c), doctest::Contains("lm_head_bias"), xs::Error);
    }
    {
        json c = zaya15_config();
        c["hidden_act"] = "gelu";
        CHECK_THROWS_WITH_AS(xs::zaya::parse_config(c), doctest::Contains("gelu"), xs::Error);
    }
    {
        json c = zaya15_config();
        c["cca_time0"] = 3;
        CHECK_THROWS_WITH_AS(xs::zaya::parse_config(c), doctest::Contains("cca_time0"), xs::Error);
    }
    {
        json c = zaya15_config();
        c["layer_types"][0] = "linear_attention";
        CHECK_THROWS_WITH_AS(xs::zaya::parse_config(c), doctest::Contains("linear_attention"), xs::Error);
    }
    {
        json c = zaya15_config();
        c["rope_parameters"]["hybrid"]["rope_type"] = "yarn";
        CHECK_THROWS_WITH_AS(xs::zaya::parse_config(c), doctest::Contains("yarn"), xs::Error);
    }
    {
        json c = zaya15_config();
        c["single_forward"]["draft_head_type"] = "unknown_head";
        CHECK_THROWS_WITH_AS(xs::zaya::parse_config(c), doctest::Contains("unknown_head"), xs::Error);
    }
}

TEST_CASE("zaya single-forward diffusion matches AR greedy token-for-token") {
    const char* dir_env = std::getenv("XS_ZAYA_SF_DIR");
    if (dir_env == nullptr || !std::filesystem::is_directory(dir_env)) return;
    const std::string backend_name =
        std::getenv("XS_PARITY_BACKEND") ? std::string(std::getenv("XS_PARITY_BACKEND")) : "cpu-ref";
    const xs::DType prec =
        (std::getenv("XS_PARITY_PRECISION") && std::string(std::getenv("XS_PARITY_PRECISION")) == "f16")
            ? xs::DType::F16
            : xs::DType::F32;

    auto ar_model = xs::load_model(dir_env, xs::LoadOptions{.max_context = 256});
    xs::SessionOptions ar_so;
    ar_so.precision = prec;
    ar_so.max_context = 256;
    auto ar_sess = xs::make_backend(backend_name)->compile(ar_model->graph(), ar_model->weights(), ar_so);
    xs::Engine ar_engine(std::move(ar_model), std::move(ar_sess), xs::EncoderSessions{},
                         xs::EngineOptions{.max_context = 256});

    auto sf_model = xs::load_model(dir_env, xs::LoadOptions{.speculation = true, .max_context = 256});
    REQUIRE(sf_model->speculation() != nullptr);
    REQUIRE(sf_model->speculation()->block() != nullptr);
    CHECK(sf_model->speculation()->block()->single_forward());
    const int k = static_cast<int>(sf_model->speculation()->block()->block_drafts());
    CHECK(k >= 1);

    const xs::Speculation* spec = sf_model->speculation();
    const xs::graph::Graph* progs[] = {&sf_model->graph(), &spec->prefill_graph(), &spec->verify_graph(),
                                       &spec->draft_graph()};
    xs::SessionOptions sf_so;
    sf_so.precision = prec;
    sf_so.max_context = 256;
    sf_so.rewind_tokens = k + 1;
    auto sf_sess = xs::make_backend(backend_name)->compile(progs, sf_model->weights(), sf_so);
    xs::EngineOptions sf_eo;
    sf_eo.max_context = 256;
    sf_eo.spec_k = k;
    xs::Engine sf_engine(std::move(sf_model), std::move(sf_sess), xs::EncoderSessions{}, sf_eo);

    const std::vector<std::vector<int32_t>> prompts = {
        {2},
        {2, 10, 23, 5, 41},
        {2, 7, 19, 3, 55, 12, 8, 60, 14, 29, 33, 9},
    };
    for (const auto& prompt : prompts) {
        xs::GenerateRequest req;
        req.prompt = prompt;
        req.sampling.temperature = 0.0f;
        req.max_new_tokens = 24;
        const xs::GenerateResult ar = ar_engine.generate(req, {});
        const xs::GenerateResult sf = sf_engine.generate(req, {});
        REQUIRE_MESSAGE(ar.finish != xs::FinishReason::Error, ar.error);
        REQUIRE_MESSAGE(sf.finish != xs::FinishReason::Error, sf.error);
        CHECK(sf.stats.spec_rounds > 0);
        CHECK(sf.stats.spec_drafted > 0);
        CHECK(sf.tokens == ar.tokens);
    }

    // Verify exact canvas_hidden & Markov draft parity on short_prompt against PyTorch single-forward reference.
    if (prec == xs::DType::F32) {
        auto m = xs::load_model(dir_env, xs::LoadOptions{.speculation = true, .max_context = 256});
        const xs::Speculation* sp = m->speculation();
        const xs::graph::Graph* p2[] = {&m->graph(), &sp->prefill_graph(), &sp->verify_graph(), &sp->draft_graph()};
        xs::SessionOptions so;
        so.precision = xs::DType::F32;
        so.max_context = 256;
        so.rewind_tokens = k + 1;
        auto sess = xs::make_backend(backend_name)->compile(p2, m->weights(), so);
        xs::TensorMap in, out;
        const std::vector<int32_t> short_p = {2, 10, 23, 5, 41};
        m->prepare_inputs(short_p, 0, {}, in);
        sp->block()->prepare_target(0, static_cast<int64_t>(short_p.size()), /*prefill=*/true, in);
        sess->run(1, in, out);  // kPrefill
        const xs::HostTensor& ch = out.at("canvas_hidden");
        REQUIRE(ch.dim(0) == 8);
        CHECK(ch.data<float>()[0] == doctest::Approx(0.04011431f).epsilon(1e-4));
        CHECK(ch.data<float>()[1] == doctest::Approx(-0.54077733f).epsilon(1e-4));
        CHECK(ch.data<float>()[2] == doctest::Approx(-0.13586858f).epsilon(1e-4));
        CHECK(ch.data<float>()[3] == doctest::Approx(1.80277622f).epsilon(1e-4));
        const int32_t t0 = out.at("argmax").data<int32_t>()[0];
        CHECK(t0 == 41);
        xs::HostTensor picked(xs::DType::F32, {k, ch.dim(1)});
        std::copy_n(ch.data<float>() + ch.dim(1), static_cast<size_t>(k * ch.dim(1)), picked.data<float>());
        xs::TensorMap din, dout;
        sp->block()->prepare_block(t0, static_cast<int64_t>(short_p.size()), din);
        din["canvas_hidden"] = std::move(picked);
        sess->run(3, din, dout);  // kDraft
        const xs::HostTensor& dr = dout.at("drafts");
        REQUIRE(dr.numel() == 3);
        CHECK(dr.data<int32_t>()[0] == 61);
        CHECK(dr.data<int32_t>()[1] == 61);
        CHECK(dr.data<int32_t>()[2] == 61);
    }
}
