#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "models/config_util.h"
#include "models/kokoro/kokoro.h"
#include "models/kokoro/kokoro_dsp.h"
#include "models/kokoro/kokoro_g2p.h"
#include "util/error.h"
#include "util/log.h"
#include "util/parallel.h"
#include "util/timer.h"

namespace xs::kokoro {
namespace {

using graph::Graph;
using graph::kT;
using graph::Value;

constexpr size_t kTextDur = 0;
constexpr size_t kProsodyPre = 1;
constexpr size_t kProsodyPost = 2;
constexpr size_t kDecPre = 3;
constexpr size_t kGenUp0 = 4;
constexpr size_t kGenMid = 5;
constexpr size_t kGenPost = 6;

class Builder {
public:
    Builder(Graph& g, const WeightStore& w) : g_(g), w_(w) {}

    Value w(const std::string& name) { return g_.weight(w_, name); }

    Value linear(Value x, const std::string& prefix) {
        return g_.add(g_.matmul(x, w(prefix + ".weight")), w(prefix + ".bias"));
    }

    Value bilstm(Value x, const std::string& p) {
        return g_.bilstm(x, w(p + ".weight_ih_l0"), w(p + ".weight_hh_l0"), w(p + ".bias_ih_l0"), w(p + ".bias_hh_l0"),
                         w(p + ".weight_ih_l0_reverse"), w(p + ".weight_hh_l0_reverse"), w(p + ".bias_ih_l0_reverse"),
                         w(p + ".bias_hh_l0_reverse"));
    }

    // Conv1d over [1, C, 1, kT] (same-length: stride=1, pad_left + pad_right == dilation * (k - 1)).
    Value conv1d(Value x, const std::string& prefix, int64_t k, int64_t dilation = 1, bool has_bias = true,
                 int64_t pad_left = -1, int64_t pad_right = -1, int64_t groups = 1) {
        graph::Conv2dAttrs a;
        a.dilation_w = dilation;
        a.groups = groups;
        const int64_t total_pad = dilation * (k - 1);
        a.pad_left = pad_left >= 0 ? pad_left : total_pad / 2;
        a.pad_right = pad_right >= 0 ? pad_right : total_pad - a.pad_left;
        return g_.conv2d(x, w(prefix + ".weight"), has_bias ? w(prefix + ".bias") : Value{}, a);
    }

    // [kT, C] <-> [1, C, 1, kT]
    Value to_cf(Value x) {
        const int64_t c = g_.type(x).shape[1];
        return g_.reshape(g_.transpose(x, {1, 0}), {1, c, 1, kT});
    }
    Value to_cl(Value x) {
        const int64_t c = g_.type(x).shape[1];
        return g_.transpose(g_.reshape(x, {c, kT}), {1, 0});
    }

    // AdaLayerNorm over [kT, C]: LayerNorm(x, eps=1e-5) * (1 + gamma) + beta from style s [1, 128].
    Value ada_layer_norm(Value x, Value s, const std::string& prefix, int64_t ch) {
        const Value h = linear(s, prefix + ".fc");  // [1, 2*ch]
        const Value gamma = g_.slice(h, 1, 0, ch);  // [1, ch]
        const Value beta = g_.slice(h, 1, ch, 2 * ch);
        const Value normed = g_.layer_norm(x, 1e-5f);
        const Value one = g_.constant(HostTensor::from_vector<float>(DType::F32, {1, 1}, {1.0f}));
        return g_.add(g_.mul(g_.add(one, gamma), normed), beta);
    }

    // AdaIN1d over [1, C, 1, kT]: InstanceNorm1d (LayerNorm over last axis kT, eps=1e-5) * (1 + gamma) + beta.
    Value adain1d(Value x, Value s, const std::string& prefix, int64_t ch) {
        const Value h = linear(s, prefix + ".fc");  // [1, 2*ch]
        const Value gamma = g_.reshape(g_.slice(h, 1, 0, ch), {1, ch, 1, 1});
        const Value beta = g_.reshape(g_.slice(h, 1, ch, 2 * ch), {1, ch, 1, 1});
        const Value normed = g_.layer_norm(x, 1e-5f);
        const Value one = g_.constant(HostTensor::from_vector<float>(DType::F32, {1, 1, 1, 1}, {1.0f}));
        return g_.add(g_.mul(g_.add(one, gamma), normed), beta);
    }

    // Non-upsampling AdainResBlk1d over [1, dim_in, 1, kT] -> [1, dim_out, 1, kT].
    Value adain_resblk(Value x, Value s, const std::string& p, int64_t dim_in, int64_t dim_out, bool learned_sc) {
        Value h = adain1d(x, s, p + ".norm1", dim_in);
        h = g_.leaky_relu(h, 0.2f);
        h = conv1d(h, p + ".conv1", 3);
        h = adain1d(h, s, p + ".norm2", dim_out);
        h = g_.leaky_relu(h, 0.2f);
        h = conv1d(h, p + ".conv2", 3);
        Value sc = learned_sc ? conv1d(x, p + ".conv1x1", 1, 1, /*has_bias=*/false) : x;
        return g_.scale(g_.add(h, sc), static_cast<float>(1.0 / std::numbers::sqrt2));
    }

    // Upsampling AdainResBlk1d split at the 2x boundary:
    //   Pre (at kT = F): returns (pooled [dim_in, kT, 2], shortcut [dim_out, kT, 2]).
    std::pair<Value, Value> adain_resblk_up_pre(Value x, Value s, const std::string& p, int64_t dim_in,
                                                int64_t dim_out) {
        Value h = adain1d(x, s, p + ".norm1", dim_in);
        h = g_.leaky_relu(h, 0.2f);
        // Depthwise phase-shuffled pool: [1, 2*dim_in, 1, F] -> [dim_in, F, 2]
        Value pooled = conv1d(h, p + ".pool", 2, 1, /*has_bias=*/true, /*pad_left=*/0, /*pad_right=*/1,
                              /*groups=*/dim_in);
        pooled = g_.transpose(g_.reshape(pooled, {dim_in, 2, kT}), {0, 2, 1});
        // Shortcut: conv1x1 BEFORE 2x nearest repeat (mathematically identical, half the work!)
        Value sc = conv1d(x, p + ".conv1x1", 1, 1, /*has_bias=*/false);  // [1, dim_out, 1, F]
        Value sc1 = g_.reshape(sc, {dim_out, kT, 1});
        Value sc2 = g_.concat({sc1, sc1}, 2);  // [dim_out, F, 2]
        return {pooled, sc2};
    }

    //   Post (at kT = 2F): takes pooled [1, dim_in, 1, 2F] and shortcut [1, dim_out, 1, 2F].
    Value adain_resblk_up_post(Value pooled, Value sc, Value s, const std::string& p, int64_t dim_out) {
        Value h = conv1d(pooled, p + ".conv1", 3);
        h = adain1d(h, s, p + ".norm2", dim_out);
        h = g_.leaky_relu(h, 0.2f);
        h = conv1d(h, p + ".conv2", 3);
        return g_.scale(g_.add(h, sc), static_cast<float>(1.0 / std::numbers::sqrt2));
    }

    // AdaINResBlock1 (3 dilated Snake+Conv pairs) over [1, C, 1, kT].
    Value adain_resblock1(Value x, Value s, const std::string& p, int64_t ch, int64_t k,
                          const std::vector<int64_t>& dils) {
        for (size_t j = 0; j < dils.size(); ++j) {
            const std::string js = std::to_string(j);
            Value xt = adain1d(x, s, p + ".adain1." + js, ch);
            xt = g_.snake(xt, w(p + ".alpha1." + js + ".alpha"), w(p + ".alpha1." + js + ".beta"), 1);
            xt = conv1d(xt, p + ".convs1." + js, k, dils[j]);
            xt = adain1d(xt, s, p + ".adain2." + js, ch);
            xt = g_.snake(xt, w(p + ".alpha2." + js + ".alpha"), w(p + ".alpha2." + js + ".beta"), 1);
            xt = conv1d(xt, p + ".convs2." + js, k, 1);
            x = g_.add(xt, x);
        }
        return x;
    }

    // Phase-shuffled ConvTranspose1d(I -> O, stride=s): [1, I, 1, kT] -> [O, kT, s] (flatten to [1, O, 1, s*kT]).
    Value upsample_conv(Value x, const std::string& p, int64_t out_c, int64_t rate) {
        Value y = conv1d(x, p, 3, 1, /*has_bias=*/true, /*pad_left=*/1, /*pad_right=*/1);  // [1, out_c*rate, 1, kT]
        return g_.transpose(g_.reshape(y, {out_c, rate, kT}), {0, 2, 1});                  // [out_c, kT, rate]
    }

private:
    Graph& g_;
    const WeightStore& w_;
};

class KokoroModel final : public SpeechModel {
public:
    KokoroModel(Config cfg, SpeechModelSpec spec, CheckpointData data)
        : cfg_(std::move(cfg)), spec_(std::move(spec)), data_(std::move(data)) {}

    const SpeechModelSpec& spec() const override { return spec_; }
    const WeightStore& weights() const override { return *data_.weights; }

    std::vector<Graph> programs() const override {
        return {build_text_dur(), build_prosody_pre(), build_prosody_post(), build_dec_pre(),
                build_gen_up0(),  build_gen_mid(),     build_gen_post()};
    }

    // Unused dual-autoregressive hooks (Kokoro uses synthesize()).
    Graph codec_audio(int64_t) const override { fail("kokoro: non-autoregressive model"); }
    std::vector<Graph> reference_encoder() const override { return {}; }
    SpeechRows prompt(const tok::Tokenizer&, std::string_view, std::span<const SpeechVoice>) const override {
        fail("kokoro: non-autoregressive model");
    }
    void append_frame(SpeechRows&, std::span<const int32_t>) const override {
        fail("kokoro: non-autoregressive model");
    }
    void backbone_inputs(const SpeechRows&, int64_t, int64_t, TensorMap&) const override {
        fail("kokoro: non-autoregressive model");
    }
    void predictor_first_inputs(const HostTensor&, int32_t, TensorMap&) const override {
        fail("kokoro: non-autoregressive model");
    }
    void predictor_next_inputs(int64_t, int32_t, TensorMap&) const override {
        fail("kokoro: non-autoregressive model");
    }
    void predictor_frame_inputs(const HostTensor&, int32_t, HostTensor, TensorMap&) const override {
        fail("kokoro: non-autoregressive model");
    }
    void codec_latent_inputs(std::span<const int32_t>, int64_t, int64_t, TensorMap&) const override {
        fail("kokoro: non-autoregressive model");
    }
    void codec_audio_inputs(const HostTensor&, TensorMap&) const override {
        fail("kokoro: non-autoregressive model");
    }
    void reference_inputs(size_t, std::span<const float>, const HostTensor*, int64_t, TensorMap&) const override {
        fail("kokoro: non-autoregressive model");
    }

    SynthesisResult synthesize(Session& session, std::string_view text, std::string_view voice, double speed,
                               uint64_t seed, const std::function<bool(std::span<const float>)>& sink) const override {
        Timer total_clock;
        SynthesisResult res;
        const double spd = speed > 0.0 ? speed : 1.0;

        // Resolve voice (supports single voice, "default", or comma-separated blend like "af_heart,af_bella")
        std::string vname = voice.empty() || voice == "default" ? data_.default_voice : std::string(voice);
        std::vector<const VoicePack*> packs;
        for (size_t pos = 0; pos < vname.size();) {
            size_t comma = vname.find(',', pos);
            if (comma == std::string::npos) comma = vname.size();
            std::string part = vname.substr(pos, comma - pos);
            std::transform(part.begin(), part.end(), part.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (part == "default") part = data_.default_voice;
            const auto it = data_.voices.find(part);
            if (it == data_.voices.end()) {
                throw SpeechRefused("kokoro: unknown voice '" + part + "'");
            }
            packs.push_back(&it->second);
            pos = comma + 1;
        }
        const bool british = !packs.empty() && packs[0]->name.size() >= 2 && packs[0]->name[0] == 'b';

        // G2P + chunking (<= 510 phonemes per chunk)
        Timer t0;
        const std::vector<std::string> chunks = text_to_phoneme_chunks(text, british, cfg_.vocab, 510);
        if (chunks.empty()) throw SpeechRefused("kokoro: input text produced no phonemes");
        res.text_ms += t0.elapsed_ms();

        const int64_t n_fft = cfg_.istftnet.gen_istft_n_fft;
        const int64_t hop = cfg_.istftnet.gen_istft_hop_size;
        const int64_t n_bins2 = n_fft + 2;
        const int64_t upsample_scale = cfg_.istftnet.upsample_rates[0] * cfg_.istftnet.upsample_rates[1] * hop;

        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            const std::vector<int32_t> ids = phonemes_to_ids(chunks[ci], cfg_.vocab);
            const int64_t T = static_cast<int64_t>(ids.size());
            const int64_t ps_len = T - 2;
            if (ps_len <= 0) continue;
            res.text_tokens += ps_len;

            // Style vector ref_s [256] at pack[ps_len - 1] (averaged if voice blend)
            HostTensor style_d(DType::F32, {1, 128});
            HostTensor style_p(DType::F32, {1, 128});
            std::fill_n(style_d.data<float>(), 128, 0.0f);
            std::fill_n(style_p.data<float>(), 128, 0.0f);
            const float inv_n = 1.0f / static_cast<float>(packs.size());
            for (const VoicePack* vp : packs) {
                const int64_t idx = std::clamp<int64_t>(ps_len - 1, 0, vp->max_len - 1);
                const float* row = vp->data.data() + idx * 256;
                for (int i = 0; i < 128; ++i) {
                    style_d.data<float>()[i] += row[i] * inv_n;
                    style_p.data<float>()[i] += row[128 + i] * inv_n;
                }
            }

            // ---- Stage 0: PL-BERT + DurationEncoder + TextEncoder (kT = T) ----
            Timer ts;
            HostTensor ids_t = HostTensor::from_vector(DType::I32, {T}, ids);
            HostTensor pos_t(DType::I32, {T});
            for (int64_t i = 0; i < T; ++i) pos_t.data<int32_t>()[i] = static_cast<int32_t>(i);
            TensorMap in0, out0;
            in0["input_ids"] = std::move(ids_t);
            in0["positions"] = std::move(pos_t);
            in0["style_p"] = style_p;
            session.run(kTextDur, in0, out0);
            res.text_ms += ts.elapsed_ms();

            // Compute pred_dur and expand d [T, 640] -> en [F, 640] and t_en [T, 512] -> asr [1, 512, 1, F]
            ts.reset();
            const HostTensor& dur_t = out0.at("durations");
            const HostTensor& d_t = out0.at("d");
            const HostTensor& ten_t = out0.at("t_en");
            std::vector<int64_t> pred_dur(static_cast<size_t>(T));
            int64_t F = 0;
            for (int64_t i = 0; i < T; ++i) {
                const auto v = static_cast<int64_t>(std::llround(static_cast<double>(dur_t.data<float>()[i]) / spd));
                pred_dur[static_cast<size_t>(i)] = std::max<int64_t>(1, v);
                F += pred_dur[static_cast<size_t>(i)];
            }
            res.frames += F;

            const int64_t d_w = cfg_.hidden_dim + cfg_.style_dim;  // 640
            const int64_t h_w = cfg_.hidden_dim;                   // 512
            HostTensor en(DType::F32, {F, d_w});
            HostTensor asr(DType::F32, {1, h_w, 1, F});
            int64_t fpos = 0;
            for (int64_t i = 0; i < T; ++i) {
                const float* d_src = d_t.data<float>() + i * d_w;
                const float* t_src = ten_t.data<float>() + i * h_w;
                for (int64_t r = 0; r < pred_dur[static_cast<size_t>(i)]; ++r, ++fpos) {
                    std::copy_n(d_src, d_w, en.data<float>() + fpos * d_w);
                    for (int64_t c = 0; c < h_w; ++c) asr.data<float>()[c * F + fpos] = t_src[c];
                }
            }

            // ---- Stage 1 & 2: ProsodyPredictor (F0 & N) ----
            TensorMap in1, out1;
            in1["en"] = std::move(en);
            in1["style_p"] = style_p;
            session.run(kProsodyPre, in1, out1);

            TensorMap in2, out2;
            in2["f0_pool"] = out1.at("f0_pool").reshaped({1, h_w, 1, 2 * F});
            in2["f0_sc"] = out1.at("f0_sc").reshaped({1, h_w / 2, 1, 2 * F});
            in2["n_pool"] = out1.at("n_pool").reshaped({1, h_w, 1, 2 * F});
            in2["n_sc"] = out1.at("n_sc").reshaped({1, h_w / 2, 1, 2 * F});
            in2["style_p"] = style_p;
            session.run(kProsodyPost, in2, out2);

            const HostTensor& f0_t = out2.at("f0");
            const HostTensor& n_t = out2.at("n");
            const std::span<const float> f0_span(f0_t.data<float>(), static_cast<size_t>(2 * F));
            const std::span<const float> n_span(n_t.data<float>(), static_cast<size_t>(2 * F));

            // F0_conv & N_conv (stride-2 1-ch conv: 2F -> F) + SourceModuleHnNSF + STFT (20, 5)
            const std::vector<float> f0_down = conv1d_s2_1ch(f0_span, data_.f0_conv_w, data_.f0_conv_b);
            const std::vector<float> n_down = conv1d_s2_1ch(n_span, data_.n_conv_w, data_.n_conv_b);
            const char* zn_env = std::getenv("XS_KOKORO_ZERO_NOISE");
            const bool zero_noise = zn_env != nullptr && zn_env[0] == '1';
            const std::vector<float> har =
                harmonic_stft(f0_span, data_.source_linear_w, data_.source_linear_b, seed + ci, n_fft, hop,
                              upsample_scale, cfg_.sample_rate, zero_noise);
            const std::vector<float> har_nc0 = unfold_noise_conv0(har, F, n_bins2);
            res.prosody_ms += ts.elapsed_ms();

            // ---- Stage 3..6: StyleTTS 2 Decoder + iSTFTNet Generator ----
            ts.reset();
            TensorMap in3, out3;
            in3["asr"] = std::move(asr);
            in3["f0_down"] = HostTensor::from_vector(DType::F32, {1, 1, 1, F}, f0_down);
            in3["n_down"] = HostTensor::from_vector(DType::F32, {1, 1, 1, F}, n_down);
            in3["style_d"] = style_d;
            session.run(kDecPre, in3, out3);

            TensorMap in4, out4;
            in4["d3_pool"] = out3.at("d3_pool").reshaped({1, 1090, 1, 2 * F});
            in4["d3_sc"] = out3.at("d3_sc").reshaped({1, 512, 1, 2 * F});
            in4["style_d"] = style_d;
            session.run(kGenUp0, in4, out4);

            const int64_t L_mid = 20 * F;
            const int64_t nc0_k = (n_bins2 * 12 + 15) & ~int64_t{15};
            TensorMap in5, out5;
            in5["x"] = out4.at("x").reshaped({1, 256, 1, L_mid});
            in5["har_nc0"] = HostTensor::from_vector(DType::F32, {L_mid, nc0_k}, har_nc0);
            in5["style_d"] = style_d;
            session.run(kGenMid, in5, out5);

            // ReflectionPad1d((1, 0)) on x [128, 120*F] -> [1, 128, 1, 120*F + 1]
            const int64_t L_raw = 120 * F;
            const int64_t L_post = L_raw + 1;
            const HostTensor& mid_out = out5.at("x");  // [128, 20F, 6] == [128, 120F]
            HostTensor x_ref(DType::F32, {1, 128, 1, L_post});
            const float* mp = mid_out.data<float>();
            float* xp = x_ref.data<float>();
            parallel_ranges(128, [&](int64_t cb, int64_t ce) {
                for (int64_t c = cb; c < ce; ++c) {
                    const float* src = mp + c * L_raw;
                    float* dst = xp + c * L_post;
                    dst[0] = src[1];  // ReflectionPad1d((1, 0)) reflects index 1 to index 0
                    std::copy_n(src, L_raw, dst + 1);
                }
            });

            TensorMap in6, out6;
            in6["x"] = std::move(x_ref);
            in6["har"] = HostTensor::from_vector(DType::F32, {1, n_bins2, 1, L_post}, har);
            in6["style_d"] = style_d;
            session.run(kGenPost, in6, out6);

            const HostTensor& post_t = out6.at("post");  // [1, 22, 1, L_post]
            std::vector<float> piece =
                istft_audio({post_t.data<float>(), static_cast<size_t>(post_t.numel())}, L_post, n_fft, hop);
            res.decoder_ms += ts.elapsed_ms();

            if (res.first_audio_ms == 0) res.first_audio_ms = total_clock.elapsed_ms();
            res.audio.insert(res.audio.end(), piece.begin(), piece.end());
            if (sink && !sink(piece)) break;
        }
        return res;
    }

private:
    // Program 0 (kT = T <= 512): PL-BERT + DurationEncoder + predictor.lstm + duration_proj + TextEncoder.
    Graph build_text_dur() const {
        Graph g;
        Builder b(g, *data_.weights);
        const Value ids = g.input("input_ids", DType::I32, {kT});
        const Value pos = g.input("positions", DType::I32, {kT});
        const Value style_p = g.input("style_p", DType::F32, {1, cfg_.style_dim});

        // 1. PL-BERT (CustomAlbert)
        Value e = g.add(g.gather(b.w("bert.embeddings.word_embeddings.weight"), ids),
                        g.gather(b.w("bert.embeddings.position_embeddings.weight"), pos));
        e = g.add(e, b.w("bert.embeddings.token_type_0"));
        e = g.layer_norm(e, b.w("bert.embeddings.LayerNorm.weight"), b.w("bert.embeddings.LayerNorm.bias"),
                         cfg_.plbert.layer_norm_eps);
        Value h = b.linear(e, "bert.encoder.embedding_hidden_mapping_in");

        const std::string al = "bert.encoder.albert_layer_groups.0.albert_layers.0.";
        const int64_t nh = cfg_.plbert.num_attention_heads;
        const int64_t hd = cfg_.plbert.hidden_size / nh;
        graph::AttentionAttrs attn_a;
        attn_a.causal = false;
        attn_a.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
        for (int64_t layer = 0; layer < cfg_.plbert.num_hidden_layers; ++layer) {
            Graph::Scope sc(g, "bert.layer." + std::to_string(layer));
            const Value q = g.reshape(b.linear(h, al + "attention.query"), {kT, nh, hd});
            const Value k = g.reshape(b.linear(h, al + "attention.key"), {kT, nh, hd});
            const Value v = g.reshape(b.linear(h, al + "attention.value"), {kT, nh, hd});
            Value ctx = g.reshape(g.attention(q, k, v, attn_a), {kT, cfg_.plbert.hidden_size});
            ctx = b.linear(ctx, al + "attention.dense");
            h = g.layer_norm(g.add(ctx, h), b.w(al + "attention.LayerNorm.weight"),
                             b.w(al + "attention.LayerNorm.bias"), cfg_.plbert.layer_norm_eps);
            Value ffn = b.linear(g.gelu_tanh(b.linear(h, al + "ffn")), al + "ffn_output");
            h = g.layer_norm(g.add(ffn, h), b.w(al + "full_layer_layer_norm.weight"),
                             b.w(al + "full_layer_layer_norm.bias"), cfg_.plbert.layer_norm_eps);
        }
        const Value d_en = b.linear(h, "bert_encoder");  // [T, 512]

        // 2. DurationEncoder (3x BiLSTM + AdaLayerNorm, concatenating style_p [T, 128] each step)
        // Broadcast style_p [1, 128] to [T, 128] by adding to zero-scaled slice of d_en:
        const Value zeros_s = g.scale(g.slice(d_en, 1, 0, cfg_.style_dim), 0.0f);
        const Value s_rep = g.add(zeros_s, style_p);  // [T, 128]
        Value d = g.concat({d_en, s_rep}, 1);         // [T, 640]
        for (int64_t i = 0; i < cfg_.n_layer; ++i) {
            d = b.bilstm(d, "predictor.text_encoder.lstms." + std::to_string(2 * i));
            d = b.ada_layer_norm(d, style_p, "predictor.text_encoder.lstms." + std::to_string(2 * i + 1),
                                 cfg_.hidden_dim);
            d = g.concat({d, s_rep}, 1);  // [T, 640]
        }

        // 3. predictor.lstm + duration_proj -> durations [T]
        Value dur = b.bilstm(d, "predictor.lstm");
        dur = b.linear(dur, "predictor.duration_proj.linear_layer");
        dur = g.reduce_sum(g.sigmoid(dur), 1);  // [T]

        // 4. TextEncoder (embedding -> 3x Conv1d + LayerNorm + LeakyReLU(0.2) -> BiLSTM)
        Value te = g.gather(b.w("text_encoder.embedding.weight"), ids);  // [T, 512]
        for (int64_t i = 0; i < cfg_.n_layer; ++i) {
            const std::string p = "text_encoder.cnn." + std::to_string(i);
            te = b.to_cl(b.conv1d(b.to_cf(te), p + ".0", cfg_.text_encoder_kernel_size));
            te = g.layer_norm(te, b.w(p + ".1.gamma"), b.w(p + ".1.beta"), 1e-5f);
            te = g.leaky_relu(te, 0.2f);
        }
        te = b.bilstm(te, "text_encoder.lstm");  // [T, 512]

        g.output("durations", dur);
        g.output("d", d);
        g.output("t_en", te);
        g.validate();
        return g;
    }

    // Program 1 (kT = F): predictor.shared + F0[0] + F0[1]_pre + N[0] + N[1]_pre.
    Graph build_prosody_pre() const {
        Graph g;
        Builder b(g, *data_.weights);
        const Value en = g.input("en", DType::F32, {kT, cfg_.hidden_dim + cfg_.style_dim});
        const Value style_p = g.input("style_p", DType::F32, {1, cfg_.style_dim});
        const Value shared = b.to_cf(b.bilstm(en, "predictor.shared"));  // [1, 512, 1, F]

        Value f0 = b.adain_resblk(shared, style_p, "predictor.F0.0", 512, 512, false);
        auto [f0_pool, f0_sc] = b.adain_resblk_up_pre(f0, style_p, "predictor.F0.1", 512, 256);

        Value nv = b.adain_resblk(shared, style_p, "predictor.N.0", 512, 512, false);
        auto [n_pool, n_sc] = b.adain_resblk_up_pre(nv, style_p, "predictor.N.1", 512, 256);

        g.output("f0_pool", f0_pool);
        g.output("f0_sc", f0_sc);
        g.output("n_pool", n_pool);
        g.output("n_sc", n_sc);
        g.validate();
        return g;
    }

    // Program 2 (kT = 2F): F0[1]_post + F0[2] + F0_proj + N[1]_post + N[2] + N_proj.
    Graph build_prosody_post() const {
        Graph g;
        Builder b(g, *data_.weights);
        const Value f0_pool = g.input("f0_pool", DType::F32, {1, 512, 1, kT});
        const Value f0_sc = g.input("f0_sc", DType::F32, {1, 256, 1, kT});
        const Value n_pool = g.input("n_pool", DType::F32, {1, 512, 1, kT});
        const Value n_sc = g.input("n_sc", DType::F32, {1, 256, 1, kT});
        const Value style_p = g.input("style_p", DType::F32, {1, cfg_.style_dim});

        Value f0 = b.adain_resblk_up_post(f0_pool, f0_sc, style_p, "predictor.F0.1", 256);
        f0 = b.adain_resblk(f0, style_p, "predictor.F0.2", 256, 256, false);
        f0 = g.reshape(b.conv1d(f0, "predictor.F0_proj", 1), {kT});

        Value nv = b.adain_resblk_up_post(n_pool, n_sc, style_p, "predictor.N.1", 256);
        nv = b.adain_resblk(nv, style_p, "predictor.N.2", 256, 256, false);
        nv = g.reshape(b.conv1d(nv, "predictor.N_proj", 1), {kT});

        g.output("f0", f0);
        g.output("n", nv);
        g.validate();
        return g;
    }

    // Program 3 (kT = F): decoder.encode + asr_res + decode[0..2] + decode[3]_pre.
    Graph build_dec_pre() const {
        Graph g;
        Builder b(g, *data_.weights);
        const Value asr = g.input("asr", DType::F32, {1, 512, 1, kT});
        const Value f0 = g.input("f0_down", DType::F32, {1, 1, 1, kT});
        const Value nv = g.input("n_down", DType::F32, {1, 1, 1, kT});
        const Value style_d = g.input("style_d", DType::F32, {1, cfg_.style_dim});

        Value x = g.concat({asr, f0, nv}, 1);  // [1, 514, 1, F]
        x = b.adain_resblk(x, style_d, "decoder.encode", 514, 1024, true);
        const Value asr_res = b.conv1d(asr, "decoder.asr_res.0", 1);  // [1, 64, 1, F]
        for (int i = 0; i < 3; ++i) {
            x = g.concat({x, asr_res, f0, nv}, 1);  // [1, 1090, 1, F]
            x = b.adain_resblk(x, style_d, "decoder.decode." + std::to_string(i), 1090, 1024, true);
        }
        x = g.concat({x, asr_res, f0, nv}, 1);  // [1, 1090, 1, F]
        auto [d3_pool, d3_sc] = b.adain_resblk_up_pre(x, style_d, "decoder.decode.3", 1090, 512);
        g.output("d3_pool", d3_pool);
        g.output("d3_sc", d3_sc);
        g.validate();
        return g;
    }

    // Program 4 (kT = 2F): decode[3]_post + leaky_relu(0.1) + generator.ups[0] (stride 10 -> [256, 2F, 10]).
    Graph build_gen_up0() const {
        Graph g;
        Builder b(g, *data_.weights);
        const Value d3_pool = g.input("d3_pool", DType::F32, {1, 1090, 1, kT});
        const Value d3_sc = g.input("d3_sc", DType::F32, {1, 512, 1, kT});
        const Value style_d = g.input("style_d", DType::F32, {1, cfg_.style_dim});

        Value x = b.adain_resblk_up_post(d3_pool, d3_sc, style_d, "decoder.decode.3", 512);
        x = g.leaky_relu(x, 0.1f);
        x = b.upsample_conv(x, "decoder.generator.ups.0", 256, cfg_.istftnet.upsample_rates[0]);
        g.output("x", x);
        g.validate();
        return g;
    }

    // Program 5 (kT = 20F): noise_convs[0] + noise_res[0] + resblocks[0..2]/3 + leaky_relu(0.1) + ups[1] (stride 6).
    Graph build_gen_mid() const {
        Graph g;
        Builder b(g, *data_.weights);
        const int64_t n_bins2 = cfg_.istftnet.gen_istft_n_fft + 2;
        const int64_t nc0_k = (n_bins2 * 12 + 15) & ~int64_t{15};
        const Value x_in = g.input("x", DType::F32, {1, 256, 1, kT});
        const Value har_nc0 = g.input("har_nc0", DType::F32, {kT, nc0_k});
        const Value style_d = g.input("style_d", DType::F32, {1, cfg_.style_dim});

        Value xs = b.to_cf(b.linear(har_nc0, "decoder.generator.noise_convs.0"));  // [1, 256, 1, 20F]
        xs = b.adain_resblock1(xs, style_d, "decoder.generator.noise_res.0", 256, 7, {1, 3, 5});
        Value x = g.add(x_in, xs);

        Value sum;
        for (size_t j = 0; j < cfg_.istftnet.resblock_kernel_sizes.size(); ++j) {
            Value rb = b.adain_resblock1(x, style_d, "decoder.generator.resblocks." + std::to_string(j), 256,
                                         cfg_.istftnet.resblock_kernel_sizes[j],
                                         cfg_.istftnet.resblock_dilation_sizes[j]);
            sum = j == 0 ? rb : g.add(sum, rb);
        }
        x = g.scale(sum, 1.0f / static_cast<float>(cfg_.istftnet.resblock_kernel_sizes.size()));
        x = g.leaky_relu(x, 0.1f);
        x = b.upsample_conv(x, "decoder.generator.ups.1", 128, cfg_.istftnet.upsample_rates[1]);
        g.output("x", x);
        g.validate();
        return g;
    }

    // Program 6 (kT = 120F + 1): noise_convs[1] + noise_res[1] + resblocks[3..5]/3 + leaky_relu(0.01) + conv_post.
    Graph build_gen_post() const {
        Graph g;
        Builder b(g, *data_.weights);
        const int64_t n_bins2 = cfg_.istftnet.gen_istft_n_fft + 2;
        const Value x_in = g.input("x", DType::F32, {1, 128, 1, kT});
        const Value har = g.input("har", DType::F32, {1, n_bins2, 1, kT});
        const Value style_d = g.input("style_d", DType::F32, {1, cfg_.style_dim});

        Value xs = b.conv1d(har, "decoder.generator.noise_convs.1", 1);
        xs = b.adain_resblock1(xs, style_d, "decoder.generator.noise_res.1", 128, 11, {1, 3, 5});
        Value x = g.add(x_in, xs);

        Value sum;
        const size_t nk = cfg_.istftnet.resblock_kernel_sizes.size();
        for (size_t j = 0; j < nk; ++j) {
            Value rb = b.adain_resblock1(x, style_d, "decoder.generator.resblocks." + std::to_string(nk + j), 128,
                                         cfg_.istftnet.resblock_kernel_sizes[j],
                                         cfg_.istftnet.resblock_dilation_sizes[j]);
            sum = j == 0 ? rb : g.add(sum, rb);
        }
        x = g.scale(sum, 1.0f / static_cast<float>(nk));
        x = g.leaky_relu(x, 0.01f);  // PyTorch F.leaky_relu(x) default negative_slope = 0.01!
        x = b.conv1d(x, "decoder.generator.conv_post", 7);
        g.output("post", x);
        g.validate();
        return g;
    }

    Config cfg_;
    SpeechModelSpec spec_;
    CheckpointData data_;
};

}  // namespace

std::unique_ptr<SpeechModel> load(const std::filesystem::path& dir, const nlohmann::json& config_json) {
    Config cfg = parse_config(config_json);
    CheckpointData data = load_checkpoint(dir, cfg);

    SpeechModelSpec spec;
    spec.id = cfg::model_id(dir);
    spec.arch = "kokoro";
    spec.sample_rate = cfg.sample_rate;
    spec.samples_per_frame =
        cfg.istftnet.upsample_rates[0] * cfg.istftnet.upsample_rates[1] * cfg.istftnet.gen_istft_hop_size * 2;  // 600
    // Kokoro has no KV cache; kGenPost runs with kT = 120 * F + 1 (up to ~150k for a 510-phoneme chunk at 0.5x speed).
    spec.max_context = 262144;
    spec.default_max_frames = 2000;
    spec.sampling.seed = 42;
    spec.voices = data.voice_names;
    spec.max_reference_seconds = 0;  // built-in voices, no zero-shot cloning
    spec.max_speakers = 1;
    spec.non_autoregressive = true;
    spec.native_speed = true;
    return std::make_unique<KokoroModel>(std::move(cfg), std::move(spec), std::move(data));
}

}  // namespace xs::kokoro
