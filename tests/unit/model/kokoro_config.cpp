// Kokoro-82M config, Misaki G2P (US/GB lexicons, numbers, IPA passthrough, chunking), and BiLSTM / LayerNorm /
// LeakyRelu / dynamic-1D Conv2d op parity between cpu-ref and SYCL.
#include <doctest/doctest.h>

#include <cmath>
#include <vector>

#include <nlohmann/json.hpp>

#include "backend/cpu_ref/cpu_backend.h"
#include "backend/device_test_support.h"
#include "graph/graph.h"
#include "io/host_weights.h"
#include "models/kokoro/kokoro.h"
#include "models/kokoro/kokoro_g2p.h"

namespace {

using namespace xs;
using nlohmann::json;
namespace dev = xs::test::device;

json kokoro_config_json() {
    return json::parse(R"({
        "istftnet": {
            "upsample_kernel_sizes": [20, 12],
            "upsample_rates": [10, 6],
            "gen_istft_hop_size": 5,
            "gen_istft_n_fft": 20,
            "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            "resblock_kernel_sizes": [3, 7, 11],
            "upsample_initial_channel": 512
        },
        "dim_in": 64, "hidden_dim": 512, "max_dur": 50, "n_layer": 3, "n_mels": 80, "n_token": 178,
        "style_dim": 128, "text_encoder_kernel_size": 5,
        "plbert": {
            "hidden_size": 768, "num_attention_heads": 12, "intermediate_size": 2048,
            "max_position_embeddings": 512, "num_hidden_layers": 12
        },
        "vocab": {
            ";": 1, ":": 2, ",": 3, ".": 4, "!": 5, "?": 6, " ": 16,
            "A": 24, "I": 25, "O": 31, "W": 39, "Y": 41, "a": 43, "b": 44, "d": 46, "e": 47, "f": 48,
            "h": 50, "i": 51, "j": 52, "k": 53, "l": 54, "m": 55, "n": 56, "o": 57, "p": 58, "r": 60,
            "s": 61, "t": 62, "u": 63, "v": 64, "w": 65, "z": 68, "ɑ": 69, "æ": 72, "ɔ": 76, "ð": 81,
            "ə": 83, "ɛ": 86, "ɜ": 87, "ɡ": 92, "ɪ": 102, "ŋ": 112, "ɹ": 123, "ɾ": 125, "ʃ": 131,
            "ʊ": 135, "ʌ": 138, "ˈ": 156, "ˌ": 157, "ː": 158, "ᵻ": 177
        }
    })");
}

}  // namespace

TEST_SUITE("kokoro") {
    TEST_CASE("config parsing and Misaki G2P") {
        const kokoro::Config cfg = kokoro::parse_config(kokoro_config_json());
        CHECK(cfg.hidden_dim == 512);
        CHECK(cfg.plbert.num_hidden_layers == 12);
        CHECK(cfg.istftnet.upsample_rates == std::vector<int64_t>{10, 6});
        CHECK(cfg.istftnet.gen_istft_n_fft == 20);

        const auto us = kokoro::text_to_phoneme_chunks("Hello world! It is $2.50 in 2026.", false, cfg.vocab);
        REQUIRE(us.size() == 1);
        CHECK(us[0].find("həlˈO") != std::string::npos);
        CHECK(us[0].find("wˈɜɹld") != std::string::npos);

        const auto ids = kokoro::phonemes_to_ids(us[0], cfg.vocab);
        REQUIRE(ids.size() > 4);
        CHECK(ids.front() == 0);
        CHECK(ids.back() == 0);

        const auto raw = kokoro::text_to_phoneme_chunks("/həlˈO wˈɜɹld/", false, cfg.vocab);
        REQUIRE(raw.size() == 1);
        CHECK(raw[0] == "həlˈO wˈɜɹld");
    }

    TEST_CASE("BiLstm, 1-input LayerNorm, LeakyRelu, and dynamic-1D Conv2d parity (cpu-ref vs SYCL)") {
        HostWeights weights;
        const int64_t I = 16, H = 8, C = 8;
        auto fill = [](Dims shape, float scale, int seed) {
            HostTensor t(DType::F32, std::move(shape));
            uint32_t s = static_cast<uint32_t>(seed);
            for (int64_t i = 0; i < t.numel(); ++i) {
                s = s * 1664525u + 1013904223u;
                t.data<float>()[i] = (static_cast<float>(s >> 8) / 8388608.0f - 1.0f) * scale;
            }
            return t;
        };
        weights.add("w_ih", fill({4 * H, I}, 0.25f, 1));
        weights.add("w_hh", fill({4 * H, H}, 0.25f, 2));
        weights.add("b_ih", fill({4 * H}, 0.1f, 3));
        weights.add("b_hh", fill({4 * H}, 0.1f, 4));
        weights.add("w_ih_r", fill({4 * H, I}, 0.25f, 5));
        weights.add("w_hh_r", fill({4 * H, H}, 0.25f, 6));
        weights.add("b_ih_r", fill({4 * H}, 0.1f, 7));
        weights.add("b_hh_r", fill({4 * H}, 0.1f, 8));
        weights.add("cw", fill({C, 2 * H, 1, 3}, 0.2f, 9));
        weights.add("cb", fill({C}, 0.1f, 10));
        weights.add("dw", fill({2 * C, 1, 1, 2}, 0.2f, 11));
        weights.add("db", fill({2 * C}, 0.1f, 12));

        graph::Graph g;
        const auto x = g.input("x", DType::F32, {graph::kT, I});
        auto y = g.bilstm(x, g.weight(weights, "w_ih"), g.weight(weights, "w_hh"), g.weight(weights, "b_ih"),
                          g.weight(weights, "b_hh"), g.weight(weights, "w_ih_r"), g.weight(weights, "w_hh_r"),
                          g.weight(weights, "b_ih_r"), g.weight(weights, "b_hh_r"));
        y = g.reshape(g.transpose(y, {1, 0}), {1, 2 * H, 1, graph::kT});
        graph::Conv2dAttrs ca;
        ca.pad_left = 1;
        ca.pad_right = 1;
        y = g.conv2d(y, g.weight(weights, "cw"), g.weight(weights, "cb"), ca);
        y = g.layer_norm(y, 1e-5f);
        y = g.leaky_relu(y, 0.2f);
        graph::Conv2dAttrs da;
        da.groups = C;
        da.pad_left = 0;
        da.pad_right = 1;
        y = g.conv2d(y, g.weight(weights, "dw"), g.weight(weights, "db"), da);
        g.output("y", y);
        g.validate();

        const auto cpu = make_cpu_ref_backend();
        SessionOptions co;
        co.precision = DType::F32;
        const auto cs = cpu->compile(g, weights, co);

        const int64_t T = 11;
        TensorMap in, out_cpu;
        in["x"] = fill({T, I}, 1.0f, 42);
        cs->run(0, in, out_cpu);
        const HostTensor& yc = out_cpu.at("y");
        CHECK(yc.shape() == (Dims{1, 2 * C, 1, T}));

        if (dev::enabled()) {
            const auto gs = dev::backend().compile(g, weights, dev::options());
            TensorMap out_gpu;
            gs->run(0, in, out_gpu);
            const HostTensor& yg = out_gpu.at("y");
            REQUIRE(yg.shape() == yc.shape());
            double max_err = 0.0;
            for (int64_t i = 0; i < yc.numel(); ++i) {
                max_err = std::max(max_err, std::abs(static_cast<double>(yc.data<float>()[i]) -
                                                     static_cast<double>(yg.data<float>()[i])));
            }
            MESSAGE("kokoro ops GPU vs cpu-ref max_err = ", max_err);
            CHECK(max_err < (dev::is_f16() ? 2e-2 : 2e-4));
        }
    }
}
