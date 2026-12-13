// Fused DFlash 2 candidate selector (plan_dflash_selector -> sycl_be::dflash_selector) and DSpine pairwise dot product
// (plan_pair_dot -> sycl_be::pair_dot) on the GPU backend under test against cpu-ref.
#include <doctest/doctest.h>

#include <algorithm>
#include <vector>

#include "backend/cpu_ref/cpu_backend.h"
#include "device_test_support.h"
#include "engine/engine.h"
#include "engine/spec/block_drafter.h"
#include "model/tiny_checkpoints.h"
#include "models/model.h"
#include "quant/quant.h"
#include "util/half.h"

namespace dev = xs::test::device;

namespace xs {
namespace {

using graph::Graph;
using graph::Value;

enum class CbKind : uint8_t { F32, F16, Q8, Q4, Q4G64 };

void add_cb(test::MemoryWeights& w, const std::string& name, const HostTensor& f32, CbKind kind) {
    switch (kind) {
        case CbKind::F32: w.add(name, f32.clone()); break;
        case CbKind::F16: {
            HostTensor h(DType::F16, f32.shape());
            convert_f32_to_f16(f32.data<float>(), h.data<uint16_t>(), static_cast<size_t>(f32.numel()));
            w.add(name, std::move(h));
            break;
        }
        case CbKind::Q8: w.add_quantized(name, quant::quantize(f32.view(), DType::Q8, 32)); break;
        case CbKind::Q4: w.add_quantized(name, quant::quantize(f32.view(), DType::Q4, 32)); break;
        case CbKind::Q4G64: w.add_quantized(name, quant::quantize(f32.view(), DType::Q4, 64)); break;
    }
}

Graph selector_graph(const WeightStore& w, int64_t n, int64_t k, int64_t r) {
    Graph g;
    const Value unary = g.input("unary", DType::F32, {n, k});
    const Value cand = g.input("cand", DType::I32, {n, k});
    const Value anchor = g.input("anchor", DType::I32, {1, k});
    const Value hidden = g.input("hidden", DType::F32, {n, r});
    const Value senders = n > 1 ? g.concat({anchor, g.slice(cand, 0, 0, n - 1)}, 0) : anchor;
    const Value succ = g.mul(g.gather(g.weight(w, "succ"), cand), g.reshape(hidden, {n, 1, r}));
    const Value pred = g.gather(g.weight(w, "pred"), senders);
    const Value pair = g.reduce_sum(g.mul(g.reshape(pred, {n, k, 1, r}), g.reshape(succ, {n, 1, k, r})), 3);
    g.output("candidates", cand);
    g.output("scores", g.add(pair, g.reshape(unary, {n, 1, k})));
    return g;
}

Graph pair_dot_graph(int64_t n, int64_t k, int64_t r) {
    Graph g;
    const Value a = g.input("a", DType::F32, {n, k, r});
    const Value b = g.input("b", DType::F32, {n, k, r});
    const Value pair = g.reduce_sum(g.mul(g.reshape(a, {n, k, 1, r}), g.reshape(b, {n, 1, k, r})), 3);
    g.output("pair", pair);
    return g;
}

}  // namespace
}  // namespace xs

TEST_SUITE("device selector" * doctest::skip(!dev::enabled())) {
    TEST_CASE("DFlash 2 selector matches cpu-ref across shapes and codebook formats") {
        using namespace xs;
        const dev::Tolerance tol = dev::tolerance({1e-4, 1e-4}, {2e-3, 2e-3});
        struct Case {
            int64_t n, k, r;
            CbKind kind;
            uint32_t seed;
        };
        const Case cases[] = {
            {1, 4, 64, CbKind::F32, 101},   {7, 16, 256, CbKind::F16, 102},  {7, 16, 256, CbKind::Q8, 103},
            {15, 16, 256, CbKind::Q8, 104}, {7, 16, 256, CbKind::Q4, 105},   {7, 16, 128, CbKind::Q4G64, 106},
            {5, 3, 48, CbKind::F16, 107},   {4, 8, 32, CbKind::F16, 108},    {3, 9, 50, CbKind::F16, 109},
            {16, 16, 512, CbKind::F16, 110}, {48, 16, 256, CbKind::F16, 111}, {16, 32, 256, CbKind::F16, 112},
            {4, 16, 640, CbKind::F16, 113},
        };
        const auto cpu = make_cpu_ref_backend();
        for (const Case& c : cases) {
            CAPTURE(c.n);
            CAPTURE(c.k);
            CAPTURE(c.r);
            CAPTURE(static_cast<int>(c.kind));
            test::TensorRng rng(c.seed);
            constexpr int64_t kVocab = 512;
            test::MemoryWeights w;
            add_cb(w, "pred", rng.uniform(DType::F32, {kVocab, c.r}, 0.5f), c.kind);
            add_cb(w, "succ", rng.uniform(DType::F32, {kVocab, c.r}, 0.5f), c.kind);
            const Graph g = selector_graph(w, c.n, c.k, c.r);
            const auto dev_s = dev::backend().compile(g, w, dev::options());
            SessionOptions cpu_opts;
            cpu_opts.precision = DType::F32;
            const auto cpu_s = cpu->compile(g, w, cpu_opts);

            TensorMap in;
            in["unary"] = rng.uniform(DType::F32, {c.n, c.k}, 4.0f);
            in["hidden"] = rng.uniform(DType::F32, {c.n, c.r}, 0.5f);
            HostTensor cand(DType::I32, {c.n, c.k});
            for (int64_t i = 0; i < cand.numel(); ++i)
                cand.data<int32_t>()[i] = static_cast<int32_t>((i * 37 + c.seed) % kVocab);
            HostTensor anchor(DType::I32, {1, c.k});
            for (int64_t i = 0; i < c.k; ++i)
                anchor.data<int32_t>()[i] = static_cast<int32_t>((c.seed * 7 + i) % kVocab);
            in["cand"] = std::move(cand);
            in["anchor"] = std::move(anchor);

            TensorMap got, ref;
            dev_s->run(in, got);
            cpu_s->run(in, ref);
            CHECK(dev::close("dflash_selector", got.at("scores"), test::to_f64(ref.at("scores")), tol));
        }
    }

    TEST_CASE("pairwise dot product matches cpu-ref") {
        using namespace xs;
        const dev::Tolerance tol = dev::tolerance({1e-4, 1e-4}, {1e-4, 1e-4});
        const auto cpu = make_cpu_ref_backend();
        struct Case {
            int64_t n, k, r;
            uint32_t seed;
        };
        for (const Case& c : {Case{1, 4, 32, 201}, Case{7, 16, 256, 202}, Case{15, 16, 256, 203}}) {
            CAPTURE(c.n);
            CAPTURE(c.k);
            CAPTURE(c.r);
            const Graph g = pair_dot_graph(c.n, c.k, c.r);
            const auto dev_s = dev::backend().compile(g, test::MemoryWeights{}, dev::options());
            SessionOptions cpu_opts;
            cpu_opts.precision = DType::F32;
            const auto cpu_s = cpu->compile(g, test::MemoryWeights{}, cpu_opts);

            test::TensorRng rng(c.seed);
            TensorMap in;
            in["a"] = rng.uniform(DType::F32, {c.n, c.k, c.r}, 0.5f);
            in["b"] = rng.uniform(DType::F32, {c.n, c.k, c.r}, 0.5f);
            TensorMap got, ref;
            dev_s->run(in, got);
            cpu_s->run(in, ref);
            CHECK(dev::close("pair_dot", got.at("pair"), test::to_f64(ref.at("pair")), tol));
        }
    }

    TEST_CASE("tiny DFlash, DFlash 2 and DSpine block drafters match cpu-ref on GPU (full head and shortlist)") {
        using namespace xs;
        const test::TempDir work("xs_dev_block_drafters");
        const auto target = work.path / "target";
        const test::TinyQwen qwen;
        test::write_tiny_qwen(target, qwen, 17);
        const std::vector<int32_t> prompt{3, 17, 42, 99, 5, 250, 7, 8, 64, 128, 31, 77, 200, 12, 90};
        const auto cpu = make_cpu_ref_backend();
        const dev::Tolerance tol = dev::tolerance({1e-4, 1e-4}, {2e-2, 2e-2});

        for (const std::string kind : {"dflash", "dflash2", "dspine"}) {
            CAPTURE(kind);
            test::TinyDrafter d;
            d.kind = kind;
            d.head_dim = 128;  // exercises 8-row flash_attention at head_dim 128
            d.block = 8;
            d.window = 12;
            d.top_k = 4;
            d.selector = 64;
            const auto drafter = work.path / kind;
            test::write_tiny_drafter(drafter, d, qwen, 29);

            for (const int64_t shortlist : {int64_t{0}, int64_t{64}}) {
                CAPTURE(shortlist);
                auto model = load_model(target, {.vision = false,
                                                 .speculation = true,
                                                 .drafter = drafter,
                                                 .draft_shortlist = shortlist});
                const Speculation* spec = model->speculation();
                REQUIRE(spec != nullptr);
                REQUIRE(spec->block() != nullptr);
                const graph::Graph* programs[] = {&model->graph(), &spec->prefill_graph(), &spec->verify_graph(),
                                                  &spec->draft_graph()};
                SessionOptions dev_opts = dev::options(256);
                dev_opts.rewind_tokens = 16;
                SessionOptions cpu_opts;
                cpu_opts.precision = DType::F32;
                cpu_opts.max_context = 256;
                cpu_opts.rewind_tokens = 16;
                const auto dev_s = dev::backend().compile(programs, model->weights(), dev_opts);
                const auto cpu_s = cpu->compile(programs, model->weights(), cpu_opts);

                TensorMap pre_in, pre_dev, pre_cpu;
                model->prepare_inputs(prompt, 0, {}, pre_in);
                dev_s->run(spec::kPrefill, pre_in, pre_dev);
                cpu_s->run(spec::kPrefill, pre_in, pre_cpu);

                TensorMap blk_in, out_dev, out_cpu;
                spec->block()->prepare_block(9, static_cast<int64_t>(prompt.size()), blk_in);
                dev_s->run(spec::kDraft, blk_in, out_dev);
                cpu_s->run(spec::kDraft, blk_in, out_cpu);
                if (kind == "dflash") {
                    REQUIRE(out_dev.at("drafts").shape() == Dims{7});
                    if (dev::options().precision == DType::F32) {
                        CHECK(std::equal(out_dev.at("drafts").data<int32_t>(),
                                         out_dev.at("drafts").data<int32_t>() + 7,
                                         out_cpu.at("drafts").data<int32_t>()));
                    }
                } else {
                    REQUIRE(out_dev.at("candidates").shape() == Dims{7, 4});
                    REQUIRE(out_dev.at("scores").shape() == Dims{7, 4, 4});
                    if (shortlist == 0) {
                        if (dev::options().precision == DType::F32) {
                            CHECK(std::equal(out_dev.at("candidates").data<int32_t>(),
                                             out_dev.at("candidates").data<int32_t>() + 28,
                                             out_cpu.at("candidates").data<int32_t>()));
                            CHECK(dev::close(kind + " scores", out_dev.at("scores"),
                                             test::to_f64(out_cpu.at("scores")), tol));
                        } else {
                            // At f16, compare scores for every shared candidate (sender 0) so near-tied top-k order
                            // swaps on random weights do not mask real numeric errors.
                            const int32_t* cd = out_dev.at("candidates").data<int32_t>();
                            const int32_t* cc = out_cpu.at("candidates").data<int32_t>();
                            const float* sd = out_dev.at("scores").data<float>();
                            const float* sc = out_cpu.at("scores").data<float>();
                            int shared = 0;
                            for (int64_t i = 0; i < 7; ++i) {
                                for (int64_t a = 0; a < 4; ++a) {
                                    for (int64_t b = 0; b < 4; ++b) {
                                        if (cd[i * 4 + a] == cc[i * 4 + b]) {
                                            ++shared;
                                            CHECK(std::abs(sd[i * 16 + a] - sc[i * 16 + b]) <=
                                                  tol.atol + tol.rtol * std::abs(sc[i * 16 + b]));
                                        }
                                    }
                                }
                            }
                            CHECK(shared >= 20);
                        }
                    }
                }
            }
            // Greedy decode through Engine on GPU: speculative (shortlist 64) matches plain decode at f32 precision.
            if (dev::options().precision == DType::F32) {
                auto plain_m = load_model(target, {.vision = false, .speculation = false});
                auto spec_m = load_model(target, {.vision = false,
                                                  .speculation = true,
                                                  .drafter = drafter,
                                                  .draft_shortlist = 64});
                SessionOptions plain_o = dev::options(256);
                auto plain_s = dev::backend().compile(plain_m->graph(), plain_m->weights(), plain_o);
                const Speculation* sp = spec_m->speculation();
                const graph::Graph* progs[] = {&spec_m->graph(), &sp->prefill_graph(), &sp->verify_graph(),
                                               &sp->draft_graph()};
                SessionOptions spec_o = dev::options(256);
                spec_o.rewind_tokens = 16;
                auto spec_s = dev::backend().compile(progs, spec_m->weights(), spec_o);
                Engine plain_e(std::move(plain_m), std::move(plain_s), {}, EngineOptions{.spec_k = 0});
                Engine spec_e(std::move(spec_m), std::move(spec_s), {}, EngineOptions{.spec_k = 7});
                GenerateRequest req;
                req.prompt = prompt;
                req.max_new_tokens = 16;
                req.sampling.temperature = 0.0f;
                const GenerateResult r_plain = plain_e.generate(req, {});
                const GenerateResult r_spec = spec_e.generate(req, {});
                CHECK(r_spec.tokens == r_plain.tokens);
                CHECK(r_spec.stats.spec_rounds > 0);
            }
        }
    }
}
