#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "io/torch_checkpoint.h"
#include "models/kokoro/kokoro.h"
#include "util/error.h"
#include "util/log.h"

namespace xs::kokoro {
namespace {

namespace fs = std::filesystem;

class KokoroWeights final : public WeightStore {
public:
    const TensorView* find(const std::string& name) const override {
        const auto it = views_.find(name);
        return it == views_.end() ? nullptr : &it->second;
    }
    std::vector<std::string> names() const override {
        std::vector<std::string> out;
        out.reserve(views_.size());
        for (const auto& [name, _] : views_) out.push_back(name);
        return out;
    }

    void show(const std::string& name, const TensorView& v) { views_[name] = v; }
    void own(const std::string& name, HostTensor t) {
        owned_[name] = std::move(t);
        views_[name] = owned_[name].view();
    }

    std::unique_ptr<TorchCheckpoint> ckpt;

private:
    std::map<std::string, TensorView> views_;
    std::map<std::string, HostTensor> owned_;
};

// Strips the DataParallel "module." prefix after the top-level section name ("bert.module.foo" -> "bert.foo").
std::string clean_key(const std::string& raw) {
    const size_t dot = raw.find('.');
    if (dot == std::string::npos) return raw;
    const std::string_view rest(raw.data() + dot + 1, raw.size() - (dot + 1));
    if (rest.starts_with("module.")) {
        return raw.substr(0, dot + 1) + std::string(rest.substr(7));
    }
    return raw;
}

class Reader {
public:
    explicit Reader(const TorchCheckpoint& ckpt) : where_(ckpt.path().string()) {
        for (const auto& [raw, view] : ckpt.tensors()) {
            t_[clean_key(raw)] = view;
        }
    }

    bool has(const std::string& name) const { return t_.contains(name); }

    const TensorView& get(const std::string& name) const {
        const auto it = t_.find(name);
        if (it == t_.end()) fail(where_, ": missing tensor '", name, "'");
        XS_CHECK(it->second.dtype == DType::F32, where_, ": ", name, " is ", dtype_name(it->second.dtype),
                 ", float32 expected");
        return it->second;
    }

    std::vector<float> values(const std::string& name) const {
        const TensorView& v = get(name);
        const auto* p = static_cast<const float*>(v.data);
        return {p, p + v.numel()};
    }

    HostTensor copy(const std::string& name) const {
        const TensorView& v = get(name);
        HostTensor out(DType::F32, v.shape);
        std::copy_n(static_cast<const float*>(v.data), v.numel(), out.data<float>());
        return out;
    }

    // Folds PyTorch weight_norm (weight_g [outer, 1, 1] * weight_v / ||weight_v|| over dim 0) or reads plain weight.
    HostTensor weight_norm(const std::string& prefix) const {
        if (has(prefix + ".weight")) return copy(prefix + ".weight");
        const TensorView& vv = get(prefix + ".weight_v");
        const std::vector<float> gs = values(prefix + ".weight_g");
        const std::vector<float> vs = values(prefix + ".weight_v");
        const int64_t outer = vv.shape[0];
        const int64_t inner = vv.numel() / outer;
        XS_CHECK(static_cast<int64_t>(gs.size()) == outer, where_, ": ", prefix, ".weight_g mismatch");
        HostTensor w(DType::F32, vv.shape);
        for (int64_t o = 0; o < outer; ++o) {
            double norm = 0.0;
            for (int64_t i = 0; i < inner; ++i) {
                const double val = vs[static_cast<size_t>(o * inner + i)];
                norm += val * val;
            }
            const double scale = norm > 0.0 ? gs[static_cast<size_t>(o)] / std::sqrt(norm) : 0.0;
            for (int64_t i = 0; i < inner; ++i) {
                w.data<float>()[o * inner + i] = static_cast<float>(vs[static_cast<size_t>(o * inner + i)] * scale);
            }
        }
        return w;
    }

private:
    std::map<std::string, TensorView> t_;
    std::string where_;
};

HostTensor as_conv2d(HostTensor w) {
    const Dims s = w.shape();
    XS_CHECK(s.size() == 3, "kokoro: expected 3-D conv1d weight, got ", dims_to_string(s));
    return w.reshaped({s[0], s[1], 1, s[2]});
}

// Phase-shuffles depthwise ConvTranspose1d(C, C, k=3, stride=2, groups=C, pad=1, output_padding=1)
// weight [C, 1, 3] -> depthwise Conv2d weight [2*C, 1, 1, 2] (pad_left=0, pad_right=1).
HostTensor phase_shuffle_pool(const HostTensor& w) {
    const int64_t c = w.dim(0);
    XS_CHECK(w.shape() == (Dims{c, 1, 3}), "kokoro: bad pool weight ", dims_to_string(w.shape()));
    HostTensor out(DType::F32, {2 * c, 1, 1, 2});
    const float* src = w.data<float>();
    float* dst = out.data<float>();
    for (int64_t i = 0; i < c; ++i) {
        // Phase 0 (even 2t): tap 0 = w[i, 1], tap 1 = 0
        dst[(2 * i + 0) * 2 + 0] = src[i * 3 + 1];
        dst[(2 * i + 0) * 2 + 1] = 0.0f;
        // Phase 1 (odd 2t+1): tap 0 = w[i, 2], tap 1 = w[i, 0]
        dst[(2 * i + 1) * 2 + 0] = src[i * 3 + 2];
        dst[(2 * i + 1) * 2 + 1] = src[i * 3 + 0];
    }
    return out;
}

HostTensor repeat_bias(const std::vector<float>& b, int64_t repeats) {
    const int64_t n = static_cast<int64_t>(b.size());
    HostTensor out(DType::F32, {n * repeats});
    float* dst = out.data<float>();
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t r = 0; r < repeats; ++r) dst[i * repeats + r] = b[static_cast<size_t>(i)];
    }
    return out;
}

// Phase-shuffles ConvTranspose1d(I, O, k=2s, stride=s, pad=s/2) weight [I, O, 2s]
// -> Conv2d weight [O*s, I, 1, 3] (pad_left=1, pad_right=1).
HostTensor phase_shuffle_upsample(const HostTensor& w, int64_t s) {
    const int64_t in_c = w.dim(0), out_c = w.dim(1), k = w.dim(2);
    XS_CHECK(k == 2 * s && s % 2 == 0, "kokoro: bad upsample weight ", dims_to_string(w.shape()), " for stride ", s);
    const int64_t half = s / 2;
    HostTensor out(DType::F32, {out_c * s, in_c, 1, 3});
    const float* src = w.data<float>();
    float* dst = out.data<float>();
    for (int64_t o = 0; o < out_c; ++o) {
        for (int64_t r = 0; r < s; ++r) {
            const int64_t oc = o * s + r;
            for (int64_t ic = 0; ic < in_c; ++ic) {
                const float* row = src + (ic * out_c + o) * k;
                float* d = dst + (oc * in_c + ic) * 3;
                d[0] = (r < half) ? row[r + s + half] : 0.0f;  // tap t-1
                d[1] = row[r + half];                          // tap t
                d[2] = (r >= half) ? row[r - half] : 0.0f;     // tap t+1
            }
        }
    }
    return out;
}

}  // namespace

CheckpointData load_checkpoint(const fs::path& dir, const Config& cfg) {
    fs::path pth = dir / "kokoro-v1_0.pth";
    if (!fs::exists(pth)) pth = dir / "kokoro-v1_1-zh.pth";
    XS_CHECK(fs::exists(pth), "kokoro: no kokoro-v1_0.pth in ", dir.string());

    auto store = std::make_unique<KokoroWeights>();
    store->ckpt = std::make_unique<TorchCheckpoint>(pth);
    Reader r(*store->ckpt);

    CheckpointData data;
    const auto show = [&](const std::string& name) { store->show(name, r.get(name)); };
    const auto own = [&](const std::string& name, HostTensor t) { store->own(name, std::move(t)); };

    // 1. PL-BERT (CustomAlbert) + bert_encoder
    show("bert.embeddings.word_embeddings.weight");
    show("bert.embeddings.position_embeddings.weight");
    {
        const auto tt = r.values("bert.embeddings.token_type_embeddings.weight");
        const int64_t ed = cfg.plbert.embedding_size;
        HostTensor tt0(DType::F32, {ed});
        std::copy_n(tt.data(), ed, tt0.data<float>());
        own("bert.embeddings.token_type_0", std::move(tt0));
    }
    show("bert.embeddings.LayerNorm.weight");
    show("bert.embeddings.LayerNorm.bias");
    show("bert.encoder.embedding_hidden_mapping_in.weight");
    show("bert.encoder.embedding_hidden_mapping_in.bias");
    const std::string al = "bert.encoder.albert_layer_groups.0.albert_layers.0.";
    for (const char* sub : {"attention.query", "attention.key", "attention.value", "attention.dense",
                            "attention.LayerNorm", "ffn", "ffn_output", "full_layer_layer_norm"}) {
        show(al + sub + ".weight");
        show(al + sub + ".bias");
    }
    show("bert_encoder.weight");
    show("bert_encoder.bias");

    // Helper for BiLSTM weights
    const auto add_bilstm = [&](const std::string& p) {
        for (const char* s : {"weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0", "weight_ih_l0_reverse",
                              "weight_hh_l0_reverse", "bias_ih_l0_reverse", "bias_hh_l0_reverse"}) {
            show(p + "." + s);
        }
    };

    // Helper for AdainResBlk1d
    const auto add_adain_resblk = [&](const std::string& p, bool learned_sc, bool upsample) {
        own(p + ".conv1.weight", as_conv2d(r.weight_norm(p + ".conv1")));
        show(p + ".conv1.bias");
        own(p + ".conv2.weight", as_conv2d(r.weight_norm(p + ".conv2")));
        show(p + ".conv2.bias");
        show(p + ".norm1.fc.weight");
        show(p + ".norm1.fc.bias");
        show(p + ".norm2.fc.weight");
        show(p + ".norm2.fc.bias");
        if (learned_sc) own(p + ".conv1x1.weight", as_conv2d(r.weight_norm(p + ".conv1x1")));
        if (upsample) {
            own(p + ".pool.weight", phase_shuffle_pool(r.weight_norm(p + ".pool")));
            own(p + ".pool.bias", repeat_bias(r.values(p + ".pool.bias"), 2));
        }
    };

    // Helper for AdaINResBlock1 (3 dilated conv pairs + AdaIN + Snake1D)
    const auto add_adain_resblock1 = [&](const std::string& p) {
        for (int j = 0; j < 3; ++j) {
            const std::string js = std::to_string(j);
            own(p + ".convs1." + js + ".weight", as_conv2d(r.weight_norm(p + ".convs1." + js)));
            show(p + ".convs1." + js + ".bias");
            own(p + ".convs2." + js + ".weight", as_conv2d(r.weight_norm(p + ".convs2." + js)));
            show(p + ".convs2." + js + ".bias");
            show(p + ".adain1." + js + ".fc.weight");
            show(p + ".adain1." + js + ".fc.bias");
            show(p + ".adain2." + js + ".fc.weight");
            show(p + ".adain2." + js + ".fc.bias");
            for (const char* ak : {"alpha1", "alpha2"}) {
                const auto a = r.values(p + "." + ak + "." + js);
                const int64_t ch = static_cast<int64_t>(a.size());
                HostTensor alpha(DType::F32, {ch}), beta(DType::F32, {ch});
                for (int64_t c = 0; c < ch; ++c) {
                    const float av = a[static_cast<size_t>(c)];
                    alpha.data<float>()[c] = av;
                    beta.data<float>()[c] = 1.0f / av;  // Kokoro Snake: x + (1 / alpha) * sin(alpha * x)^2
                }
                own(p + "." + ak + "." + js + ".alpha", std::move(alpha));
                own(p + "." + ak + "." + js + ".beta", std::move(beta));
            }
        }
    };

    // 2. TextEncoder
    show("text_encoder.embedding.weight");
    for (int64_t i = 0; i < cfg.n_layer; ++i) {
        const std::string p = "text_encoder.cnn." + std::to_string(i);
        own(p + ".0.weight", as_conv2d(r.weight_norm(p + ".0")));
        show(p + ".0.bias");
        show(p + ".1.gamma");
        show(p + ".1.beta");
    }
    add_bilstm("text_encoder.lstm");

    // 3. ProsodyPredictor
    for (int64_t i = 0; i < cfg.n_layer; ++i) {
        add_bilstm("predictor.text_encoder.lstms." + std::to_string(2 * i));
        show("predictor.text_encoder.lstms." + std::to_string(2 * i + 1) + ".fc.weight");
        show("predictor.text_encoder.lstms." + std::to_string(2 * i + 1) + ".fc.bias");
    }
    add_bilstm("predictor.lstm");
    show("predictor.duration_proj.linear_layer.weight");
    show("predictor.duration_proj.linear_layer.bias");
    add_bilstm("predictor.shared");
    for (const char* br : {"predictor.F0", "predictor.N"}) {
        add_adain_resblk(std::string(br) + ".0", /*learned_sc=*/false, /*upsample=*/false);
        add_adain_resblk(std::string(br) + ".1", /*learned_sc=*/true, /*upsample=*/true);
        add_adain_resblk(std::string(br) + ".2", /*learned_sc=*/false, /*upsample=*/false);
    }
    own("predictor.F0_proj.weight", as_conv2d(r.copy("predictor.F0_proj.weight")));
    show("predictor.F0_proj.bias");
    own("predictor.N_proj.weight", as_conv2d(r.copy("predictor.N_proj.weight")));
    show("predictor.N_proj.bias");

    // 4. Decoder + Generator
    {
        const HostTensor f0w = r.weight_norm("decoder.F0_conv");
        const auto f0b = r.values("decoder.F0_conv.bias");
        std::copy_n(f0w.data<float>(), 3, data.f0_conv_w);
        data.f0_conv_b = f0b[0];
        const HostTensor nw = r.weight_norm("decoder.N_conv");
        const auto nb = r.values("decoder.N_conv.bias");
        std::copy_n(nw.data<float>(), 3, data.n_conv_w);
        data.n_conv_b = nb[0];
        const auto sw = r.values("decoder.generator.m_source.l_linear.weight");
        const auto sb = r.values("decoder.generator.m_source.l_linear.bias");
        std::copy_n(sw.data(), 9, data.source_linear_w);
        data.source_linear_b = sb[0];
    }
    own("decoder.asr_res.0.weight", as_conv2d(r.weight_norm("decoder.asr_res.0")));
    show("decoder.asr_res.0.bias");
    add_adain_resblk("decoder.encode", /*learned_sc=*/true, /*upsample=*/false);
    add_adain_resblk("decoder.decode.0", /*learned_sc=*/true, /*upsample=*/false);
    add_adain_resblk("decoder.decode.1", /*learned_sc=*/true, /*upsample=*/false);
    add_adain_resblk("decoder.decode.2", /*learned_sc=*/true, /*upsample=*/false);
    add_adain_resblk("decoder.decode.3", /*learned_sc=*/true, /*upsample=*/true);

    for (size_t i = 0; i < cfg.istftnet.upsample_rates.size(); ++i) {
        const int64_t rate = cfg.istftnet.upsample_rates[i];
        const std::string up = "decoder.generator.ups." + std::to_string(i);
        own(up + ".weight", phase_shuffle_upsample(r.weight_norm(up), rate));
        own(up + ".bias", repeat_bias(r.values(up + ".bias"), rate));
    }
    {
        // noise_convs.0: [256, 22, 12] -> MatMul weight [256, 272] (264 zero-padded to 16-multiple for XMX GEMM).
        const HostTensor nc0 = r.copy("decoder.generator.noise_convs.0.weight");
        const int64_t out_c = nc0.dim(0), raw_k = nc0.dim(1) * nc0.dim(2), pad_k = (raw_k + 15) & ~int64_t{15};
        HostTensor nc0_pad(DType::F32, {out_c, pad_k});
        std::fill_n(nc0_pad.data<float>(), nc0_pad.numel(), 0.0f);
        for (int64_t o = 0; o < out_c; ++o) {
            std::copy_n(nc0.data<float>() + o * raw_k, raw_k, nc0_pad.data<float>() + o * pad_k);
        }
        own("decoder.generator.noise_convs.0.weight", std::move(nc0_pad));
        show("decoder.generator.noise_convs.0.bias");
        own("decoder.generator.noise_convs.1.weight", as_conv2d(r.copy("decoder.generator.noise_convs.1.weight")));
        show("decoder.generator.noise_convs.1.bias");
    }
    add_adain_resblock1("decoder.generator.noise_res.0");
    add_adain_resblock1("decoder.generator.noise_res.1");
    for (int i = 0; i < 6; ++i) {
        add_adain_resblock1("decoder.generator.resblocks." + std::to_string(i));
    }
    own("decoder.generator.conv_post.weight", as_conv2d(r.weight_norm("decoder.generator.conv_post")));
    show("decoder.generator.conv_post.bias");

    // 5. Load all voices/*.pt packs ([510, 1, 256] float32)
    const fs::path voices_dir = dir / "voices";
    XS_CHECK(fs::is_directory(voices_dir), "kokoro: missing voices/ directory in ", dir.string());
    std::vector<fs::path> vfiles;
    for (const auto& entry : fs::directory_iterator(voices_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".pt") vfiles.push_back(entry.path());
    }
    std::sort(vfiles.begin(), vfiles.end());
    XS_CHECK(!vfiles.empty(), "kokoro: no *.pt voice files in ", voices_dir.string());
    data.voice_names.push_back("default");
    for (const fs::path& vf : vfiles) {
        TorchCheckpoint vc(vf);
        XS_CHECK(vc.tensors().size() == 1, vf.string(), ": expected 1 voice tensor");
        const TensorView& tv = vc.tensors().begin()->second;
        XS_CHECK(tv.dtype == DType::F32 && tv.numel() % 256 == 0, vf.string(), ": expected float32 [N, 1, 256]");
        VoicePack vp;
        vp.name = vf.stem().string();
        vp.max_len = tv.numel() / 256;
        const auto* ptr = static_cast<const float*>(tv.data);
        vp.data.assign(ptr, ptr + tv.numel());
        data.voice_names.push_back(vp.name);
        data.voices[vp.name] = std::move(vp);
    }
    data.default_voice = data.voices.contains("af_heart") ? "af_heart" : data.voice_names[1];
    log::info("kokoro: loaded ", store->names().size(), " tensors and ", data.voices.size(),
              " voices (default: ", data.default_voice, ")");
    data.weights = std::move(store);
    return data;
}

}  // namespace xs::kokoro
