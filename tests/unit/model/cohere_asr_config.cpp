#include <doctest/doctest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "backend/backend.h"
#include "graph/graph.h"
#include "io/safetensors.h"
#include "models/cohere_asr/cohere_asr.h"
#include "server/transcription_handlers.h"

namespace {

class EmptyWeights final : public xs::WeightStore {
public:
    const xs::TensorView* find(const std::string&) const override { return nullptr; }
    std::vector<std::string> names() const override { return {}; }
};

}  // namespace

TEST_SUITE("cohere_asr") {

TEST_CASE("config parsing: Nano and 2.0") {
    const nlohmann::json nano_cfg = {
        {"model_type", "cohere_asr_v2"},
        {"vocab_size", 16384},
        {"decoder_start_token_id", 13764},
        {"eos_token_id", 3},
        {"encoder_config",
         {{"hidden_size", 768},
          {"num_hidden_layers", 24},
          {"num_attention_heads", 8},
          {"intermediate_size", 2304},
          {"rms_norm_eps", 2.44140625e-10},
          {"rope_parameters", {{"rope_theta", 10000.0}}},
          {"conv_kernel_size", 9},
          {"subsampling_factor", 8},
          {"subsampling_conv_channels", 256},
          {"subsampling_conv_kernel_size", 3},
          {"subsampling_conv_stride", 2},
          {"num_mel_bins", 128},
          {"feed_forward_residual_scale", 0.5}}},
        {"decoder_config",
         {{"vocab_size", 16384},
          {"hidden_size", 1024},
          {"num_hidden_layers", 4},
          {"num_attention_heads", 8},
          {"num_key_value_heads", 4},
          {"head_dim", 128},
          {"intermediate_size", 3072},
          {"rms_norm_eps", 2.44140625e-10}}},
        {"alignment_head_config",
         {{"word_timestamp_layer", 8},
          {"vocab_size", 14965},
          {"word_boundary_layer", 18},
          {"hidden_size", 256},
          {"kernel_size", 5},
          {"word_boundary_dilations", {1, 2, 4, 8}}}},
    };
    const auto c = xs::cohere_asr::parse_config(nano_cfg, nlohmann::json::object(), {{"max_length", 512}});
    CHECK(c.encoder.hidden_size == 768);
    CHECK(c.encoder.head_dim == 96);
    CHECK(c.encoder.num_hidden_layers == 24);
    CHECK(c.decoder.num_hidden_layers == 4);
    CHECK(c.decoder.num_key_value_heads == 4);
    CHECK(c.alignment.present);
    CHECK(c.alignment.word_timestamp_layer == 8);
    CHECK(c.alignment.word_boundary_layer == 18);
    CHECK(c.max_length == 512);

    CHECK(xs::cohere_asr::normalize_language("English", c.supported_languages) == "en");
    CHECK(xs::cohere_asr::normalize_language("en-US", c.supported_languages) == "en");
    CHECK(xs::cohere_asr::normalize_language("", c.supported_languages).empty());
    CHECK_THROWS(xs::cohere_asr::normalize_language("klingon", c.supported_languages));
    CHECK(xs::cohere_asr::normalize_transcript_mode("") == "verbatim");
    CHECK(xs::cohere_asr::normalize_transcript_mode("CLEAN") == "clean");
    CHECK_THROWS(xs::cohere_asr::normalize_transcript_mode("literal"));
}

TEST_CASE("subsampling length and audio feature extraction") {
    CHECK(xs::cohere_asr::subsampled_length(512, 3) == 64);
    CHECK(xs::cohere_asr::subsampled_length(100, 3) == 13);
    CHECK(xs::cohere_asr::subsampled_length(3500, 3) == 438);

    // 2.0 s sine wave at 16 kHz -> 200 mel frames -> 25 encoder frames
    xs::audio::Audio clip;
    clip.sample_rate = 16000;
    clip.samples.resize(32000);
    for (size_t i = 0; i < clip.samples.size(); ++i) {
        clip.samples[i] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 16000.0f);
    }
    xs::cohere_asr::FeatureConfig fcfg;
    fcfg.dither = 0.0f;
    const auto chunks = xs::cohere_asr::extract_features(clip, fcfg);
    REQUIRE(chunks.size() == 1);
    CHECK(chunks[0].num_frames == 200);
    CHECK(chunks[0].enc_frames == 25);
    CHECK(chunks[0].mel.size() == 200u * 128u);
    // Every mel bin should have near-zero mean across time after per-bin normalization
    for (int m = 0; m < 128; ++m) {
        double mean = 0.0;
        for (int64_t f = 0; f < chunks[0].num_frames; ++f) mean += chunks[0].mel[static_cast<size_t>(f * 128 + m)];
        mean /= static_cast<double>(chunks[0].num_frames);
        CHECK(std::abs(mean) < 1e-4);
    }

    // 40 s audio -> split into 2 chunks at quiet boundary
    xs::audio::Audio long_clip;
    long_clip.sample_rate = 16000;
    long_clip.samples.assign(16000 * 40, 0.1f);
    // Quiet region around 32.0 s
    for (int i = 16000 * 32; i < 16000 * 33; ++i) long_clip.samples[static_cast<size_t>(i)] = 0.0f;
    const auto long_chunks = xs::cohere_asr::extract_features(long_clip, fcfg);
    CHECK(long_chunks.size() == 2);
    CHECK(long_chunks[0].offset_s == doctest::Approx(0.0));
    CHECK(long_chunks[1].offset_s >= 30.0);
    CHECK(long_chunks[1].offset_s <= 35.0);
}

TEST_CASE("CTC forced alignment and word boundary DP") {
    // 6 frames, vocab=4 (blank=3), targets=[1, 2]
    const int64_t T = 6, V = 4;
    const int32_t blank = 3;
    std::vector<float> lp(static_cast<size_t>(T * V), -10.0f);
    auto set = [&](int64_t t, int32_t tok) { lp[static_cast<size_t>(t * V + tok)] = -0.01f; };
    set(0, blank);
    set(1, 1);
    set(2, 1);
    set(3, blank);
    set(4, 2);
    set(5, blank);
    const std::vector<int32_t> targets = {1, 2};
    const auto spans = xs::cohere_asr::ctc_forced_align(lp.data(), T, V, targets, blank);
    REQUIRE(spans.size() == 2);
    CHECK(spans[0].label == 1);
    CHECK(spans[0].start == 1);
    CHECK(spans[0].end == 3);
    CHECK(spans[1].label == 2);
    CHECK(spans[1].start == 4);
    CHECK(spans[1].end == 5);

    // Word boundary DP: 2 words over 40 frames
    std::vector<double> start_sc(41, -5.0), end_sc(41, -5.0);
    start_sc[5] = -0.01;
    end_sc[15] = -0.01;
    start_sc[18] = -0.01;
    end_sc[32] = -0.01;
    const std::vector<std::pair<double, double>> anchors = {{8.0, 16.0}, {16.0, 30.0}};
    const auto placed = xs::cohere_asr::place_word_boundaries(start_sc, end_sc, anchors, 10.0, 0.05, 6);
    REQUIRE(placed.size() == 2);
    CHECK(placed[0].first == 5);
    CHECK(placed[0].second == 15);
    CHECK(placed[1].first == 18);
    CHECK(placed[1].second == 32);

    // Segments + SRT + VTT formatting
    const std::vector<xs::TimedWord> words = {
        {"Hello", 0.05, 0.45}, {"world.", 0.50, 0.95}, {"Testing", 1.80, 2.25}, {"audio.", 2.30, 2.80},
    };
    const auto segs = xs::cohere_asr::build_segments(words, false, "Hello world. Testing audio.", 3.0);
    REQUIRE(segs.size() == 2);
    CHECK(segs[0].text == "Hello world.");
    CHECK(segs[1].text == "Testing audio.");
    const std::string srt = xs::cohere_asr::format_srt(segs);
    CHECK(srt.find("00:00:00,050 --> 00:00:00,950") != std::string::npos);
    const std::string vtt = xs::cohere_asr::format_vtt(segs);
    CHECK(vtt.rfind("WEBVTT\n\n", 0) == 0);
    CHECK(vtt.find("00:00:01.800 --> 00:00:02.800") != std::string::npos);
}

TEST_CASE("GroupNorm and mixed KvCache+KvRead cpu-ref vs sycl parity") {
    using namespace xs::graph;
    Graph g;
    Value x = g.input("x", xs::DType::F32, {1, 8, 1, kT});
    xs::HostTensor wt(xs::DType::F32, {8});
    xs::HostTensor bt(xs::DType::F32, {8});
    for (int i = 0; i < 8; ++i) {
        wt.data<float>()[i] = 0.8f + 0.1f * i;
        bt.data<float>()[i] = -0.2f + 0.05f * i;
    }
    Value y = g.group_norm(x, g.constant(wt), g.constant(bt), 1, 1e-5f);
    g.output("y", y);

    xs::HostTensor xin(xs::DType::F32, {1, 8, 1, 16});
    for (int64_t i = 0; i < xin.numel(); ++i) {
        xin.data<float>()[i] = std::sin(static_cast<float>(i) * 0.37f) * 2.0f;
    }

    EmptyWeights w;
    xs::SessionOptions opts;
    opts.precision = xs::DType::F32;
    auto cpu_be = xs::make_backend("cpu-ref");
    auto cpu_sess = cpu_be->compile(g, w, opts);
    xs::TensorMap cpu_out;
    cpu_sess->run(0, {{"x", xin}}, cpu_out);

    // Mixed KvCache + KvRead across two programs (encoder writes cross_0, decoder writes self_0 & reads cross_0)
    Graph enc;
    Value ek = enc.input("k", xs::DType::F32, {kT, 2, 16});
    Value ev = enc.input("v", xs::DType::F32, {kT, 2, 16});
    const int cslot = enc.add_kv_slot(2, 16, 0, "cross_0");
    (void)enc.kv_cache(cslot, ek, ev);
    enc.output("done", enc.slice(enc.slice(enc.slice(ek, 0, 0, 1), 1, 0, 1), 2, 0, 1));

    Graph dec;
    Value dq = dec.input("q", xs::DType::F32, {kT, 2, 16});
    Value dk = dec.input("k", xs::DType::F32, {kT, 2, 16});
    Value dv = dec.input("v", xs::DType::F32, {kT, 2, 16});
    const int sslot = dec.add_kv_slot(2, 16, 0, "self_0");
    const int rslot = dec.add_kv_slot(2, 16, 0, "cross_0");
    auto [sk_all, sv_all] = dec.kv_cache(sslot, dk, dv);
    auto [rk_all, rv_all] = dec.kv_read(rslot);
    AttentionAttrs self_a;
    self_a.causal = true;
    self_a.scale = 0.25f;
    AttentionAttrs cross_a;
    cross_a.causal = false;
    cross_a.scale = 0.25f;
    Value s_out = dec.attention(dq, sk_all, sv_all, self_a);
    Value c_out = dec.attention(s_out, rk_all, rv_all, cross_a);
    dec.output("out", c_out);

    std::vector<Graph> progs = {std::move(enc), std::move(dec)};
    xs::HostTensor enc_k(xs::DType::F32, {5, 2, 16}), enc_v(xs::DType::F32, {5, 2, 16});
    for (int64_t i = 0; i < enc_k.numel(); ++i) {
        enc_k.data<float>()[i] = std::cos(static_cast<float>(i) * 0.13f);
        enc_v.data<float>()[i] = std::sin(static_cast<float>(i) * 0.17f);
    }
    xs::HostTensor dec_q1(xs::DType::F32, {2, 2, 16}), dec_k1(xs::DType::F32, {2, 2, 16}), dec_v1(xs::DType::F32, {2, 2, 16});
    for (int64_t i = 0; i < dec_q1.numel(); ++i) {
        dec_q1.data<float>()[i] = std::sin(static_cast<float>(i) * 0.21f);
        dec_k1.data<float>()[i] = std::cos(static_cast<float>(i) * 0.23f);
        dec_v1.data<float>()[i] = std::sin(static_cast<float>(i) * 0.29f);
    }
    xs::HostTensor dec_q2(xs::DType::F32, {1, 2, 16}), dec_k2(xs::DType::F32, {1, 2, 16}), dec_v2(xs::DType::F32, {1, 2, 16});
    for (int64_t i = 0; i < dec_q2.numel(); ++i) {
        dec_q2.data<float>()[i] = std::cos(static_cast<float>(i) * 0.31f);
        dec_k2.data<float>()[i] = std::sin(static_cast<float>(i) * 0.37f);
        dec_v2.data<float>()[i] = std::cos(static_cast<float>(i) * 0.41f);
    }

    auto run_pair = [&](const std::string& backend_name) {
        auto be = xs::make_backend(backend_name);
        const Graph* ptrs[] = {&progs[0], &progs[1]};
        auto sess = be->compile(ptrs, w, opts);
        xs::TensorMap o0, o1, o2;
        sess->run(0, {{"k", enc_k}, {"v", enc_v}}, o0);
        sess->run(1, {{"q", dec_q1}, {"k", dec_k1}, {"v", dec_v1}}, o1);
        sess->run(1, {{"q", dec_q2}, {"k", dec_k2}, {"v", dec_v2}}, o2);
        return o2.at("out");
    };
    const xs::HostTensor cpu_dec = run_pair("cpu-ref");

#ifdef XS_HAVE_SYCL
    auto sycl_be = xs::make_backend("sycl");
    auto sycl_sess = sycl_be->compile(g, w, opts);
    xs::TensorMap sycl_out;
    sycl_sess->run(0, {{"x", xin}}, sycl_out);
    const auto& cy = cpu_out.at("y");
    const auto& sy = sycl_out.at("y");
    REQUIRE(cy.numel() == sy.numel());
    for (int64_t i = 0; i < cy.numel(); ++i) {
        CHECK(std::abs(cy.data<float>()[i] - sy.data<float>()[i]) < 1e-4f);
    }

    const xs::HostTensor sycl_dec = run_pair("sycl");
    REQUIRE(cpu_dec.numel() == sycl_dec.numel());
    for (int64_t i = 0; i < cpu_dec.numel(); ++i) {
        CHECK(std::abs(cpu_dec.data<float>()[i] - sycl_dec.data<float>()[i]) < 1e-4f);
    }
#endif
}

}  // namespace
