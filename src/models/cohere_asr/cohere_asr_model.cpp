#include "models/cohere_asr/cohere_asr.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "backend/backend.h"
#include "engine/sampler.h"
#include "graph/graph.h"
#include "io/safetensors.h"
#include "models/config_util.h"
#include "tokenizer/tokenizer.h"
#include "util/error.h"
#include "util/log.h"

namespace xs::cohere_asr {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

constexpr std::array<int64_t, 4> kSubBuckets = {512, 1024, 2048, 3504};

// Program indices inside the Session:
//   0..3 : subsampler buckets (kSubBuckets)
//   4    : encoder + cross-KV write (+ h_ts, h_wb)
//   5    : decoder (self-KV append + cross-KV read + tied lm_head)
//   6    : alignment CTC + wb_enc_proj (when alignment head is present)
//   7    : alignment word-boundary Conv1d head (when alignment head is present)
constexpr size_t kEncoderProg = kSubBuckets.size();
constexpr size_t kDecoderProg = kEncoderProg + 1;
constexpr size_t kAlignCtcProg = kDecoderProg + 1;
constexpr size_t kAlignBoundaryProg = kAlignCtcProg + 1;

HostTensor rope_inv_freq(int64_t head_dim, float theta) {
    HostTensor out(DType::F32, {head_dim / 2});
    float* p = out.data<float>();
    for (int64_t i = 0; i < head_dim / 2; ++i) {
        p[i] = static_cast<float>(1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * i) / head_dim));
    }
    return out;
}

std::string trim_whitespace(std::string_view s) {
    size_t lo = 0, hi = s.size();
    while (lo < hi && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\n' || s[lo] == '\r')) ++lo;
    while (hi > lo && (s[hi - 1] == ' ' || s[hi - 1] == '\t' || s[hi - 1] == '\n' || s[hi - 1] == '\r')) --hi;
    return std::string(s.substr(lo, hi - lo));
}

// Wraps SafetensorsWeights with:
//   - Folded BatchNorm1d -> depthwise Conv1d weights/biases (encoder.layers.i.conv.depthwise_conv_bn.{weight,bias})
//   - 2D views for pointwise Conv1d [O, I, 1] -> [O, I]
//   - 4D views for 1D Conv weights [O, I, K] -> [O, I, 1, K]
class CohereWeightStore final : public WeightStore {
public:
    CohereWeightStore(std::unique_ptr<SafetensorsWeights> base, const Config& cfg) : base_(std::move(base)) {
        // Expose 2D views for encoder pointwise convs and fold BatchNorm into depthwise conv.
        for (int64_t i = 0; i < cfg.encoder.num_hidden_layers; ++i) {
            const std::string p = "encoder.layers." + std::to_string(i) + ".conv.";
            add_reshaped(p + "pointwise_conv1.weight", p + "pointwise_conv1_2d.weight",
                         {2 * cfg.encoder.hidden_size, cfg.encoder.hidden_size});
            add_reshaped(p + "pointwise_conv2.weight", p + "pointwise_conv2_2d.weight",
                         {cfg.encoder.hidden_size, cfg.encoder.hidden_size});
            fold_depthwise_bn(p, cfg.encoder.hidden_size, cfg.encoder.conv_kernel_size);
        }

        if (cfg.alignment.present) {
            const std::string ctc_key = "aux_ctc.heads." + std::to_string(cfg.alignment.word_timestamp_layer) + ".net.1";
            add_reshaped(ctc_key + ".weight", ctc_key + "_2d.weight",
                         {cfg.alignment.vocab_size, cfg.encoder.hidden_size});

            add_reshaped("aux_ctc.boundary_head.mel_proj.weight", "aux_ctc.boundary_head.mel_proj_4d.weight",
                         {cfg.alignment.hidden_size, cfg.encoder.num_mel_bins, 1, 5});
            for (size_t b = 0; b < cfg.alignment.dilations.size(); ++b) {
                const std::string bp = "aux_ctc.boundary_head.blocks." + std::to_string(b) + ".";
                add_reshaped(bp + "conv.weight", bp + "conv_4d.weight",
                             {cfg.alignment.hidden_size, cfg.alignment.hidden_size, 1, cfg.alignment.kernel_size});
                add_reshaped(bp + "pw.weight", bp + "pw_4d.weight",
                             {cfg.alignment.hidden_size, cfg.alignment.hidden_size, 1, 1});
            }
            add_reshaped("aux_ctc.boundary_head.out.weight", "aux_ctc.boundary_head.out_4d.weight",
                         {2, cfg.alignment.hidden_size, 1, 1});
        }
    }

    const TensorView* find(const std::string& name) const override {
        if (const auto it = extra_.find(name); it != extra_.end()) return &it->second;
        return base_->find(name);
    }

    std::vector<std::string> names() const override {
        std::vector<std::string> out = base_->names();
        for (const auto& [k, _] : extra_) out.push_back(k);
        return out;
    }

    std::vector<float> read_f32_if_present(const std::string& name) const {
        const TensorView* v = base_->find(name);
        if (v == nullptr) return {};
        return HostTensor::borrow(v->dtype, v->shape, const_cast<void*>(v->data)).to_f32();
    }

private:
    void add_reshaped(const std::string& src_name, const std::string& dst_name, Dims shape) {
        const TensorView& src = base_->get(src_name);
        TensorView dst = src;
        dst.shape = std::move(shape);
        XS_CHECK(dst.numel() == src.numel(), "cohere_asr: reshape mismatch for '", src_name, "'");
        extra_.emplace(dst_name, std::move(dst));
    }

    void fold_depthwise_bn(const std::string& prefix, int64_t channels, int64_t kernel) {
        const auto to_f32 = [&](const std::string& name) {
            const TensorView& v = base_->get(name);
            return HostTensor::borrow(v.dtype, v.shape, const_cast<void*>(v.data)).to_f32();
        };
        const std::vector<float> w = to_f32(prefix + "depthwise_conv.weight");
        const std::vector<float> b = to_f32(prefix + "depthwise_conv.bias");
        const std::vector<float> gamma = to_f32(prefix + "batch_norm.weight");
        const std::vector<float> beta = to_f32(prefix + "batch_norm.bias");
        const std::vector<float> mean = to_f32(prefix + "batch_norm.running_mean");
        const std::vector<float> var = to_f32(prefix + "batch_norm.running_var");

        constexpr double kBnEps = 1e-5;  // PyTorch nn.BatchNorm1d default eps
        HostTensor folded_w(DType::F32, {channels, 1, 1, kernel});
        HostTensor folded_b(DType::F32, {channels});
        float* fw = folded_w.data<float>();
        float* fb = folded_b.data<float>();
        for (int64_t c = 0; c < channels; ++c) {
            const double scale = static_cast<double>(gamma[static_cast<size_t>(c)]) /
                                 std::sqrt(static_cast<double>(var[static_cast<size_t>(c)]) + kBnEps);
            fb[c] = static_cast<float>((static_cast<double>(b[static_cast<size_t>(c)]) -
                                        static_cast<double>(mean[static_cast<size_t>(c)])) *
                                           scale +
                                       static_cast<double>(beta[static_cast<size_t>(c)]));
            for (int64_t k = 0; k < kernel; ++k) {
                const size_t idx = static_cast<size_t>(c * kernel + k);
                fw[idx] = static_cast<float>(static_cast<double>(w[idx]) * scale);
            }
        }
        add_owned(prefix + "depthwise_conv_bn.weight", std::move(folded_w));
        add_owned(prefix + "depthwise_conv_bn.bias", std::move(folded_b));
    }

    void add_owned(const std::string& name, HostTensor tensor) {
        owned_.push_back(std::move(tensor));
        const HostTensor& t = owned_.back();
        TensorView v;
        v.dtype = t.dtype();
        v.shape = t.shape();
        v.data = t.raw();
        extra_.emplace(name, std::move(v));
    }

    std::unique_ptr<SafetensorsWeights> base_;
    std::vector<HostTensor> owned_;
    std::unordered_map<std::string, TensorView> extra_;
};

// Builds static subsampler graph for bucket length B_M (divisible by 8).
graph::Graph build_subsampler_graph(const Config& cfg, const WeightStore& weights, int64_t bucket_m) {
    using namespace graph;
    Graph g;
    const int64_t c = cfg.encoder.subsampling_conv_channels;
    const int64_t m1 = bucket_m / 2;
    const int64_t m2 = bucket_m / 4;
    const int64_t m3 = bucket_m / 8;

    Value x = g.input("mel", DType::F32, {1, 1, bucket_m, cfg.encoder.num_mel_bins});
    Value mask1 = g.input("mask1", DType::F32, {1, 1, m1, 1});
    Value mask2 = g.input("mask2", DType::F32, {1, 1, m2, 1});
    Value mask3 = g.input("mask3", DType::F32, {1, 1, m3, 1});

    Conv2dAttrs s2;
    s2.stride_h = s2.stride_w = 2;
    s2.pad_top = s2.pad_bottom = s2.pad_left = s2.pad_right = 1;

    Conv2dAttrs dw_s2 = s2;
    dw_s2.groups = c;

    Conv2dAttrs pw;

    x = g.conv2d(x, g.weight(weights, "encoder.pre_encode.conv.0.weight"),
                 g.weight(weights, "encoder.pre_encode.conv.0.bias"), s2);
    x = g.mul(x, mask1);
    x = g.silu(x);

    x = g.conv2d(x, g.weight(weights, "encoder.pre_encode.conv.2.weight"),
                 g.weight(weights, "encoder.pre_encode.conv.2.bias"), dw_s2);
    x = g.mul(x, mask2);
    x = g.conv2d(x, g.weight(weights, "encoder.pre_encode.conv.3.weight"),
                 g.weight(weights, "encoder.pre_encode.conv.3.bias"), pw);
    x = g.mul(x, mask2);
    x = g.silu(x);

    x = g.conv2d(x, g.weight(weights, "encoder.pre_encode.conv.5.weight"),
                 g.weight(weights, "encoder.pre_encode.conv.5.bias"), dw_s2);
    x = g.mul(x, mask3);
    x = g.conv2d(x, g.weight(weights, "encoder.pre_encode.conv.6.weight"),
                 g.weight(weights, "encoder.pre_encode.conv.6.bias"), pw);
    x = g.mul(x, mask3);
    x = g.silu(x);

    // [1, 256, m3, 16] -> [1, m3, 256, 16] -> [m3, 4096] -> Linear -> [m3, D_enc]
    x = g.transpose(x, {0, 2, 1, 3});
    x = g.reshape(x, {m3, c * (cfg.encoder.num_mel_bins / cfg.encoder.subsampling_factor)});
    x = g.add(g.matmul(x, g.weight(weights, "encoder.pre_encode.out.weight")),
              g.weight(weights, "encoder.pre_encode.out.bias"));
    g.output("out", x);
    return g;
}

// Builds dynamic-kT Conformer encoder + cross-KV population graph.
graph::Graph build_encoder_graph(const Config& cfg, const WeightStore& weights) {
    using namespace graph;
    Graph g;
    const auto& ec = cfg.encoder;
    const auto& dc = cfg.decoder;

    Value x = g.input("x", DType::F32, {kT, ec.hidden_size});
    Value positions = g.input("positions", DType::I32, {kT});
    Value inv_freq = g.constant(rope_inv_freq(ec.head_dim, ec.rope_theta));

    const auto swiglu_ffn = [&](Value in, const std::string& stem) {
        Value gate = g.add(g.matmul(in, g.weight(weights, stem + ".gate_proj.weight")),
                           g.weight(weights, stem + ".gate_proj.bias"));
        Value up = g.add(g.matmul(in, g.weight(weights, stem + ".up_proj.weight")),
                         g.weight(weights, stem + ".up_proj.bias"));
        Value mid = g.mul(g.silu(gate), up);
        return g.add(g.matmul(mid, g.weight(weights, stem + ".down_proj.weight")),
                     g.weight(weights, stem + ".down_proj.bias"));
    };

    Value h_ts;
    Value h_wb;

    AttentionAttrs enc_attn;
    enc_attn.causal = false;
    enc_attn.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(ec.head_dim)));

    Conv2dAttrs dw_conv;
    dw_conv.groups = ec.hidden_size;
    dw_conv.pad_left = dw_conv.pad_right = (ec.conv_kernel_size - 1) / 2;

    for (int64_t i = 0; i < ec.num_hidden_layers; ++i) {
        const std::string p = "encoder.layers." + std::to_string(i) + ".";
        Graph::Scope sc(g, "enc_" + std::to_string(i));

        // 1. First half-step Macaron FFN
        {
            Value h = g.rms_norm(x, g.weight(weights, p + "norm_feed_forward1.weight"), ec.rms_norm_eps);
            Value ff = swiglu_ffn(h, p + "feed_forward1");
            x = g.add(x, g.scale(ff, ec.feed_forward_residual_scale));
        }

        // 2. Bidirectional self-attention with per-head QK RMSNorm + RoPE
        {
            Value h = g.rms_norm(x, g.weight(weights, p + "norm_self_att.weight"), ec.rms_norm_eps);
            Value q = g.reshape(g.matmul(h, g.weight(weights, p + "self_attn.linear_q.weight")),
                                {kT, ec.num_attention_heads, ec.head_dim});
            Value k = g.reshape(g.matmul(h, g.weight(weights, p + "self_attn.linear_k.weight")),
                                {kT, ec.num_key_value_heads, ec.head_dim});
            Value v = g.reshape(g.matmul(h, g.weight(weights, p + "self_attn.linear_v.weight")),
                                {kT, ec.num_key_value_heads, ec.head_dim});
            q = g.rms_norm(q, g.weight(weights, p + "self_attn.q_norm.weight"), ec.rms_norm_eps);
            k = g.rms_norm(k, g.weight(weights, p + "self_attn.k_norm.weight"), ec.rms_norm_eps);
            q = g.rope(q, positions, inv_freq);
            k = g.rope(k, positions, inv_freq);
            Value attn = g.reshape(g.attention(q, k, v, enc_attn), {kT, ec.num_attention_heads * ec.head_dim});
            Value o = g.add(g.matmul(attn, g.weight(weights, p + "self_attn.linear_out.weight")),
                            g.weight(weights, p + "self_attn.linear_out.bias"));
            x = g.add(x, o);
        }

        // 3. Conformer convolution module: PW1 -> GLU -> DWConv(BN folded) -> SiLU -> PW2
        {
            Value h = g.rms_norm(x, g.weight(weights, p + "norm_conv.weight"), ec.rms_norm_eps);
            Value pw1 = g.add(g.matmul(h, g.weight(weights, p + "conv.pointwise_conv1_2d.weight")),
                              g.weight(weights, p + "conv.pointwise_conv1.bias"));
            Value a = g.slice(pw1, 1, 0, ec.hidden_size);
            Value b = g.slice(pw1, 1, ec.hidden_size, 2 * ec.hidden_size);
            Value glu = g.mul(a, g.sigmoid(b));
            // [kT, D] -> [D, kT] -> [1, D, 1, kT] -> DWConv1d -> SiLU -> [D, kT] -> [kT, D]
            Value c_in = g.reshape(g.transpose(glu, {1, 0}), {1, ec.hidden_size, 1, kT});
            Value c_out = g.conv2d(c_in, g.weight(weights, p + "conv.depthwise_conv_bn.weight"),
                                   g.weight(weights, p + "conv.depthwise_conv_bn.bias"), dw_conv);
            c_out = g.silu(c_out);
            Value c_t = g.transpose(g.reshape(c_out, {ec.hidden_size, kT}), {1, 0});
            Value pw2 = g.add(g.matmul(c_t, g.weight(weights, p + "conv.pointwise_conv2_2d.weight")),
                              g.weight(weights, p + "conv.pointwise_conv2.bias"));
            x = g.add(x, pw2);
        }

        // 4. Second half-step Macaron FFN
        {
            Value h = g.rms_norm(x, g.weight(weights, p + "norm_feed_forward2.weight"), ec.rms_norm_eps);
            Value ff = swiglu_ffn(h, p + "feed_forward2");
            x = g.add(x, g.scale(ff, ec.feed_forward_residual_scale));
        }

        if (cfg.alignment.present) {
            if (i == cfg.alignment.word_timestamp_layer) h_ts = x;
            if (i == cfg.alignment.word_boundary_layer) h_wb = x;
        }
    }

    Value enc = g.rms_norm(x, g.weight(weights, "encoder.final_norm.weight"), ec.rms_norm_eps);
    Value bridge = g.matmul(enc, g.weight(weights, "transf_decoder._decoder.encoder_bridge.weight"));

    // Populate cross-attention KV cache slots for all decoder layers once per audio chunk.
    for (int64_t l = 0; l < dc.num_hidden_layers; ++l) {
        const std::string p = "transf_decoder._decoder.layers." + std::to_string(l) + ".cross_attention.";
        const int slot = g.add_kv_slot(dc.num_attention_heads, dc.head_dim, 0, "cross_" + std::to_string(l));
        Value ck = g.reshape(g.matmul(bridge, g.weight(weights, p + "k_proj.weight")),
                             {kT, dc.num_attention_heads, dc.head_dim});
        ck = g.rms_norm(ck, g.weight(weights, p + "k_norm.weight"), dc.rms_norm_eps);
        Value cv = g.reshape(g.matmul(bridge, g.weight(weights, p + "v_proj.weight")),
                             {kT, dc.num_attention_heads, dc.head_dim});
        g.kv_cache(slot, ck, cv);
    }

    // Tiny scalar output so non-timestamp runs skip copying h_ts / h_wb to host.
    g.output("done", g.slice(g.slice(enc, 0, 0, 1), 1, 0, 1));
    if (cfg.alignment.present) {
        g.output("h_ts", h_ts);
        g.output("h_wb", h_wb);
    }
    return g;
}

// Builds dynamic-kT autoregressive decoder graph (writes self-KV, reads cross-KV populated by encoder).
graph::Graph build_decoder_graph(const Config& cfg, const WeightStore& weights) {
    using namespace graph;
    Graph g;
    const auto& dc = cfg.decoder;

    Value tokens = g.input("tokens", DType::I32, {kT});
    Value positions = g.input("positions", DType::I32, {kT});
    Value inv_freq = g.constant(rope_inv_freq(dc.head_dim, dc.rope_theta));
    Value embed = g.weight(weights, "transf_decoder._decoder.embedding.token_embedding.weight");

    Value x = g.gather(embed, tokens);

    AttentionAttrs self_attn;
    self_attn.causal = true;
    self_attn.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(dc.head_dim)));

    AttentionAttrs cross_attn;
    cross_attn.causal = false;
    cross_attn.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(dc.head_dim)));

    for (int64_t l = 0; l < dc.num_hidden_layers; ++l) {
        const std::string p = "transf_decoder._decoder.layers." + std::to_string(l) + ".";
        Graph::Scope sc(g, "dec_" + std::to_string(l));

        // 1. Causal GQA self-attention with per-head QK RMSNorm + RoPE
        {
            const int self_slot = g.add_kv_slot(dc.num_key_value_heads, dc.head_dim, 0, "self_" + std::to_string(l));
            Value h = g.rms_norm(x, g.weight(weights, p + "self_norm.weight"), dc.rms_norm_eps);
            Value q = g.reshape(g.matmul(h, g.weight(weights, p + "self_attention.q_proj.weight")),
                                {kT, dc.num_attention_heads, dc.head_dim});
            Value k = g.reshape(g.matmul(h, g.weight(weights, p + "self_attention.k_proj.weight")),
                                {kT, dc.num_key_value_heads, dc.head_dim});
            Value v = g.reshape(g.matmul(h, g.weight(weights, p + "self_attention.v_proj.weight")),
                                {kT, dc.num_key_value_heads, dc.head_dim});
            q = g.rms_norm(q, g.weight(weights, p + "self_attention.q_norm.weight"), dc.rms_norm_eps);
            k = g.rms_norm(k, g.weight(weights, p + "self_attention.k_norm.weight"), dc.rms_norm_eps);
            q = g.rope(q, positions, inv_freq);
            k = g.rope(k, positions, inv_freq);
            auto [k_all, v_all] = g.kv_cache(self_slot, k, v);
            Value attn = g.reshape(g.attention(q, k_all, v_all, self_attn), {kT, dc.num_attention_heads * dc.head_dim});
            x = g.add(x, g.matmul(attn, g.weight(weights, p + "self_attention.o_proj.weight")));
        }

        // 2. Non-causal MHA cross-attention over pre-cached encoder KV (QK RMSNorm, NO RoPE)
        {
            const int cross_slot = g.add_kv_slot(dc.num_attention_heads, dc.head_dim, 0, "cross_" + std::to_string(l));
            Value h = g.rms_norm(x, g.weight(weights, p + "cross_norm.weight"), dc.rms_norm_eps);
            Value q = g.reshape(g.matmul(h, g.weight(weights, p + "cross_attention.q_proj.weight")),
                                {kT, dc.num_attention_heads, dc.head_dim});
            q = g.rms_norm(q, g.weight(weights, p + "cross_attention.q_norm.weight"), dc.rms_norm_eps);
            auto [ck, cv] = g.kv_read(cross_slot);
            Value attn = g.reshape(g.attention(q, ck, cv, cross_attn), {kT, dc.num_attention_heads * dc.head_dim});
            x = g.add(x, g.matmul(attn, g.weight(weights, p + "cross_attention.o_proj.weight")));
        }

        // 3. SwiGLU FFN (no bias)
        {
            Value h = g.rms_norm(x, g.weight(weights, p + "ffn_norm.weight"), dc.rms_norm_eps);
            Value gate = g.matmul(h, g.weight(weights, p + "ffn.gate_proj.weight"));
            Value up = g.matmul(h, g.weight(weights, p + "ffn.up_proj.weight"));
            Value down = g.matmul(g.mul(g.silu(gate), up), g.weight(weights, p + "ffn.down_proj.weight"));
            x = g.add(x, down);
        }
    }

    x = g.rms_norm(x, g.weight(weights, "transf_decoder._decoder.final_norm.weight"), dc.rms_norm_eps);
    Value last = g.slice(x, 0, -1, kSliceEnd);
    Value logits = g.matmul(last, embed);
    g.output("logits", logits);
    return g;
}

// Builds CTC logits + word-boundary encoder projection graph (`kT = T_enc`).
graph::Graph build_align_ctc_graph(const Config& cfg, const WeightStore& weights) {
    using namespace graph;
    Graph g;
    Value h_ts = g.input("h_ts", DType::F32, {kT, cfg.encoder.hidden_size});
    Value h_wb = g.input("h_wb", DType::F32, {kT, cfg.encoder.hidden_size});

    const std::string ctc_key = "aux_ctc.heads." + std::to_string(cfg.alignment.word_timestamp_layer) + ".net.1";
    Value ctc = g.add(g.matmul(h_ts, g.weight(weights, ctc_key + "_2d.weight")),
                      g.weight(weights, ctc_key + ".bias"));
    Value enc_proj = g.add(g.matmul(h_wb, g.weight(weights, "aux_ctc.boundary_head.enc_proj.weight")),
                           g.weight(weights, "aux_ctc.boundary_head.enc_proj.bias"));

    g.output("ctc_logits", ctc);
    g.output("enc_proj", enc_proj);
    return g;
}

// Builds word-boundary dilated Conv1d + GroupNorm(1) head graph (`kT = M` valid mel frames).
graph::Graph build_align_boundary_graph(const Config& cfg, const WeightStore& weights) {
    using namespace graph;
    Graph g;
    const auto& ac = cfg.alignment;
    Value enc_up = g.input("enc_up", DType::F32, {1, ac.hidden_size, 1, kT});
    Value mel = g.input("mel", DType::F32, {1, cfg.encoder.num_mel_bins, 1, kT});

    Conv2dAttrs mel_conv;
    mel_conv.pad_left = mel_conv.pad_right = 2;
    Value h = g.add(enc_up, g.conv2d(mel, g.weight(weights, "aux_ctc.boundary_head.mel_proj_4d.weight"),
                                     g.weight(weights, "aux_ctc.boundary_head.mel_proj.bias"), mel_conv));

    Conv2dAttrs pw_conv;
    for (size_t b = 0; b < ac.dilations.size(); ++b) {
        const std::string bp = "aux_ctc.boundary_head.blocks." + std::to_string(b) + ".";
        Graph::Scope sc(g, "wb_" + std::to_string(b));
        Value res = h;
        h = g.group_norm(h, g.weight(weights, bp + "norm.weight"), g.weight(weights, bp + "norm.bias"), 1, 1e-5f);
        Conv2dAttrs dconv;
        dconv.dilation_w = ac.dilations[b];
        dconv.pad_left = dconv.pad_right = ac.dilations[b] * (ac.kernel_size / 2);
        h = g.conv2d(h, g.weight(weights, bp + "conv_4d.weight"), g.weight(weights, bp + "conv.bias"), dconv);
        h = g.silu(h);
        h = g.conv2d(h, g.weight(weights, bp + "pw_4d.weight"), g.weight(weights, bp + "pw.bias"), pw_conv);
        h = g.add(res, h);
    }

    Value out = g.conv2d(h, g.weight(weights, "aux_ctc.boundary_head.out_4d.weight"),
                         g.weight(weights, "aux_ctc.boundary_head.out.bias"), pw_conv);
    // [1, 2, 1, kT] -> [2, kT] -> [kT, 2]
    out = g.transpose(g.reshape(out, {2, kT}), {1, 0});
    g.output("wb_logits", out);
    return g;
}

class CohereAsrModel final : public TranscriberModel {
public:
    CohereAsrModel(const std::filesystem::path& dir, Config cfg, std::unique_ptr<CohereWeightStore> weights)
        : cfg_(std::move(cfg)), weights_(std::move(weights)) {
        spec_.id = dir.filename().empty() ? dir.parent_path().filename().string() : dir.filename().string();
        spec_.arch = "cohere_asr_v2";
        spec_.max_context = std::max<int64_t>(1024, cfg_.max_length + 64);
        spec_.default_sampling.temperature = 0.0f;
        spec_.stop_token_ids = {cfg_.decoder.eos_token_id};
        const std::filesystem::path align_path = dir / "alignment_tokenizer" / "tokenizer.json";
        if (cfg_.alignment.present && std::filesystem::exists(align_path)) {
            spec_.supports_timestamps = true;
            spec_.alignment_tokenizer_path = align_path;
        }
        spec_.supported_languages = cfg_.supported_languages;

        // Read checkpoint mel filterbank & Hann window when embedded in model.safetensors
        mel_fb_ = weights_->read_f32_if_present("preprocessor.featurizer.fb");
        hann_window_ = weights_->read_f32_if_present("preprocessor.featurizer.window");
        if (cfg_.alignment.present) {
            subframe_emb_ = weights_->read_f32_if_present("aux_ctc.boundary_head.sub");
        }
    }

    const TranscriberModelSpec& spec() const override { return spec_; }
    const WeightStore& weights() const override { return *weights_; }

    std::vector<graph::Graph> programs() const override {
        std::vector<graph::Graph> progs;
        for (int64_t b : kSubBuckets) {
            progs.push_back(build_subsampler_graph(cfg_, *weights_, b));
        }
        progs.push_back(build_encoder_graph(cfg_, *weights_));
        progs.push_back(build_decoder_graph(cfg_, *weights_));
        if (cfg_.alignment.present) {
            progs.push_back(build_align_ctc_graph(cfg_, *weights_));
            progs.push_back(build_align_boundary_graph(cfg_, *weights_));
        }
        return progs;
    }

    TranscriptionResult transcribe(Session& session, const tok::Tokenizer& tokenizer, const AlignEncoder* align_encoder,
                                   const TranscriptionRequest& request, const TextCallback& on_text) const override {
        TranscriptionResult result;
        if (request.clip.samples.empty()) {
            result.finish = FinishReason::Stop;
            return result;
        }
        const std::string lang = normalize_language(request.language, cfg_.supported_languages);
        const std::string mode = normalize_transcript_mode(request.transcript_mode);
        const bool want_ts =
            (request.want_word_timestamps || request.want_segment_timestamps) && cfg_.alignment.present &&
            align_encoder != nullptr;
        const int max_tokens = request.max_tokens.value_or(cfg_.max_length);

        const auto require_tok = [&](std::string_view piece) -> int32_t {
            const auto id = tokenizer.token_id(piece);
            XS_CHECK(id.has_value(), "cohere_asr: required token '", piece, "' missing from tokenizer");
            return *id;
        };

        result.language = lang;
        result.seconds = static_cast<double>(request.clip.samples.size()) / request.clip.sample_rate;

        const auto feat_t0 = Clock::now();
        const std::vector<ChunkFeatures> chunks =
            extract_features(request.clip, cfg_.features, mel_fb_, hann_window_);
        result.stats.encode_ms += elapsed_ms(feat_t0);
        result.pieces = static_cast<int>(chunks.size());

        const std::vector<int32_t> prompt = {
            cfg_.decoder.decoder_start_token_id,
            require_tok("<|startofcontext|>"),
            require_tok("<|startoftranscript|>"),
            require_tok("<|pnc|>"),
            require_tok(mode == "clean" ? "<|clean|>" : "<|verbatim|>"),
            require_tok(lang.empty() ? "<|unklang|>" : "<|" + lang + "|>"),
        };

        std::vector<std::string> chunk_texts;
        chunk_texts.reserve(chunks.size());
        bool cancelled = false;
        bool hit_length = false;

        for (size_t ci = 0; ci < chunks.size() && !cancelled; ++ci) {
            const ChunkFeatures& cf = chunks[ci];
            session.reset();

            // 1. Subsampler (select smallest bucket >= num_frames)
            const auto enc_t0 = Clock::now();
            size_t sub_idx = kSubBuckets.size() - 1;
            for (size_t bi = 0; bi < kSubBuckets.size(); ++bi) {
                if (cf.num_frames <= kSubBuckets[bi]) {
                    sub_idx = bi;
                    break;
                }
            }
            const int64_t bm = kSubBuckets[sub_idx];
            const int64_t clamped_m = std::min(cf.num_frames, bm);
            const int64_t l1 = subsampled_length(clamped_m, 1);
            const int64_t l2 = subsampled_length(clamped_m, 2);
            const int64_t l3 = subsampled_length(clamped_m, 3);

            HostTensor mel_t(DType::F32, {1, 1, bm, cfg_.encoder.num_mel_bins});
            std::memset(mel_t.raw(), 0, mel_t.nbytes());
            std::memcpy(mel_t.data<float>(), cf.mel.data(),
                        static_cast<size_t>(clamped_m * cfg_.encoder.num_mel_bins) * sizeof(float));

            const auto make_mask = [](int64_t total, int64_t valid) {
                HostTensor m(DType::F32, {1, 1, total, 1});
                float* p = m.data<float>();
                for (int64_t i = 0; i < total; ++i) p[i] = i < valid ? 1.0f : 0.0f;
                return m;
            };
            TensorMap sub_in{
                {"mel", std::move(mel_t)},
                {"mask1", make_mask(bm / 2, l1)},
                {"mask2", make_mask(bm / 4, l2)},
                {"mask3", make_mask(bm / 8, l3)},
            };
            TensorMap sub_out;
            session.run(sub_idx, sub_in, sub_out);

            // Slice valid encoder frames [0, l3) from subsampler output [bm/8, D_enc]
            const HostTensor& sub_full = sub_out.at("out");
            HostTensor enc_in_x(DType::F32, {l3, cfg_.encoder.hidden_size});
            std::memcpy(enc_in_x.data<float>(), sub_full.data<float>(),
                        static_cast<size_t>(l3 * cfg_.encoder.hidden_size) * sizeof(float));
            HostTensor enc_pos(DType::I32, {l3});
            for (int64_t i = 0; i < l3; ++i) enc_pos.data<int32_t>()[i] = static_cast<int32_t>(i);

            // 2. Conformer encoder + populate cross-KV cache
            TensorMap enc_in{{"x", std::move(enc_in_x)}, {"positions", std::move(enc_pos)}};
            TensorMap enc_out;
            if (want_ts) {
                static const std::string kTsOuts[] = {"h_ts", "h_wb"};
                session.run(kEncoderProg, enc_in, enc_out, kTsOuts);
            } else {
                static const std::string kDoneOnly[] = {"done"};
                session.run(kEncoderProg, enc_in, enc_out, kDoneOnly);
            }
            result.stats.encode_ms += elapsed_ms(enc_t0);
            result.stats.media_encoded += 1;

            // 3. Decoder prefill (6 prompt tokens)
            const auto pre_t0 = Clock::now();
            HostTensor p_tok(DType::I32, {static_cast<int64_t>(prompt.size())});
            HostTensor p_pos(DType::I32, {static_cast<int64_t>(prompt.size())});
            for (size_t i = 0; i < prompt.size(); ++i) {
                p_tok.data<int32_t>()[i] = prompt[i];
                p_pos.data<int32_t>()[i] = static_cast<int32_t>(i);
            }
            TensorMap dec_out;
            session.run(kDecoderProg, {{"tokens", std::move(p_tok)}, {"positions", std::move(p_pos)}}, dec_out);
            result.stats.prefill_ms += elapsed_ms(pre_t0);
            result.stats.prompt_tokens += static_cast<int>(prompt.size());

            // 4. Autoregressive decode loop
            const auto dec_t0 = Clock::now();
            Sampler sampler(request.sampling);
            std::vector<int32_t> generated;
            generated.reserve(static_cast<size_t>(std::min(max_tokens, 256)));
            size_t emitted_bytes = 0;
            bool sent_prefix_sep = false;
            const auto emit_delta = [&](std::string_view delta) -> bool {
                if (delta.empty() || !on_text) return true;
                if (!sent_prefix_sep && ci > 0) {
                    sent_prefix_sep = true;
                    const bool no_sp = (lang == "ja" || lang == "zh");
                    if (!no_sp && !on_text(" ")) return false;
                }
                return on_text(delta);
            };

            int64_t pos = static_cast<int64_t>(prompt.size());
            const int step_budget = std::max(1, max_tokens - static_cast<int>(prompt.size()));
            for (int step = 0; step < step_budget; ++step) {
                HostTensor& logits_t = dec_out.at("logits");
                const int32_t next = sampler.sample(
                    std::span<float>(logits_t.data<float>(), static_cast<size_t>(logits_t.numel())), prompt, generated);
                if (next == cfg_.decoder.eos_token_id) break;
                generated.push_back(next);
                result.stats.generated_tokens += 1;

                if (on_text) {
                    const std::string decoded = tokenizer.decode(generated, /*skip_special=*/true);
                    const bool trailing_incomplete =
                        decoded.size() >= 3 && decoded.compare(decoded.size() - 3, 3, "\xEF\xBF\xBD") == 0;
                    const size_t safe_len = trailing_incomplete ? decoded.size() - 3 : decoded.size();
                    if (safe_len > emitted_bytes) {
                        const std::string_view delta(decoded.data() + emitted_bytes, safe_len - emitted_bytes);
                        emitted_bytes = safe_len;
                        if (!emit_delta(delta)) {
                            cancelled = true;
                            break;
                        }
                    }
                }
                if (step + 1 >= step_budget) {
                    hit_length = true;
                    break;
                }
                HostTensor nt(DType::I32, {1});
                HostTensor np(DType::I32, {1});
                nt.data<int32_t>()[0] = next;
                np.data<int32_t>()[0] = static_cast<int32_t>(pos++);
                dec_out.clear();
                session.run(kDecoderProg, {{"tokens", std::move(nt)}, {"positions", std::move(np)}}, dec_out);
            }
            if (on_text && !cancelled) {
                const std::string decoded = tokenizer.decode(generated, /*skip_special=*/true);
                if (decoded.size() > emitted_bytes) {
                    if (!emit_delta(std::string_view(decoded.data() + emitted_bytes, decoded.size() - emitted_bytes))) {
                        cancelled = true;
                    }
                }
            }
            result.stats.decode_ms += elapsed_ms(dec_t0);

            const std::string chunk_text = trim_whitespace(tokenizer.decode(generated, /*skip_special=*/true));
            chunk_texts.push_back(chunk_text);

            // 5. Optional 2-stage forced-alignment word timestamps (CTC + word-boundary head)
            if (want_ts && !cancelled && !chunk_text.empty()) {
                const auto al_t0 = Clock::now();
                TensorMap ctc_out;
                session.run(kAlignCtcProg, {{"h_ts", enc_out.at("h_ts")}, {"h_wb", enc_out.at("h_wb")}}, ctc_out);
                const HostTensor& ctc_logits = ctc_out.at("ctc_logits");
                const HostTensor& enc_proj = ctc_out.at("enc_proj");

                // Upsample enc_proj [l3, 256] + subframe_emb [8, 256] -> enc_up [1, 256, 1, clamped_m]
                const int64_t ah = cfg_.alignment.hidden_size;
                const int64_t sf = cfg_.encoder.subsampling_factor;
                HostTensor enc_up(DType::F32, {1, ah, 1, clamped_m});
                float* up_p = enc_up.data<float>();
                const float* ep = enc_proj.data<float>();
                for (int64_t f = 0; f < clamped_m; ++f) {
                    const int64_t ef = f / sf;
                    const int64_t sub = f % sf;
                    const float* sub_row = subframe_emb_.data() + sub * ah;
                    if (ef < l3) {
                        const float* enc_row = ep + ef * ah;
                        for (int64_t c = 0; c < ah; ++c) up_p[c * clamped_m + f] = enc_row[c] + sub_row[c];
                    } else {
                        for (int64_t c = 0; c < ah; ++c) up_p[c * clamped_m + f] = 0.0f;
                    }
                }
                // Transpose valid mel [clamped_m, 128] -> [1, 128, 1, clamped_m]
                const int64_t n_mels = cfg_.encoder.num_mel_bins;
                HostTensor mel_wb(DType::F32, {1, n_mels, 1, clamped_m});
                float* mw = mel_wb.data<float>();
                for (int64_t f = 0; f < clamped_m; ++f) {
                    const float* src_f = cf.mel.data() + f * n_mels;
                    for (int64_t m = 0; m < n_mels; ++m) mw[m * clamped_m + f] = src_f[m];
                }

                TensorMap wb_out;
                session.run(kAlignBoundaryProg, {{"enc_up", std::move(enc_up)}, {"mel", std::move(mel_wb)}}, wb_out);
                const HostTensor& wb_logits = wb_out.at("wb_logits");

                std::vector<TimedWord> cw =
                    align_chunk_words(chunk_text, lang, tokenizer, *align_encoder, ctc_logits.data<float>(), l3,
                                      cfg_.alignment.vocab_size, wb_logits.data<float>(), clamped_m, cfg_, cf.offset_s);
                result.words.insert(result.words.end(), std::make_move_iterator(cw.begin()),
                                    std::make_move_iterator(cw.end()));
                result.align_ms += elapsed_ms(al_t0);
            }
        }

        // Reassemble chunk texts (no space for ja/zh or CJK-majority when auto-detected)
        std::string joined_no_space;
        for (const std::string& t : chunk_texts) {
            if (!t.empty()) joined_no_space += t;
        }
        const bool no_space =
            (lang == "ja" || lang == "zh") || (lang.empty() && is_cjk_or_kana_script(joined_no_space));
        if (no_space) {
            result.text = std::move(joined_no_space);
        } else {
            for (const std::string& t : chunk_texts) {
                if (t.empty()) continue;
                if (!result.text.empty()) result.text += ' ';
                result.text += t;
            }
        }

        if (request.want_segment_timestamps || (want_ts && !result.words.empty())) {
            result.segments = build_segments(result.words, no_space, result.text, result.seconds);
        }

        result.finish = cancelled ? FinishReason::Cancelled : (hit_length ? FinishReason::Length : FinishReason::Stop);
        return result;
    }

private:
    Config cfg_;
    TranscriberModelSpec spec_;
    std::unique_ptr<CohereWeightStore> weights_;
    std::vector<float> mel_fb_;
    std::vector<float> hann_window_;
    std::vector<float> subframe_emb_;
};

}  // namespace

std::unique_ptr<TranscriberModel> load(const std::filesystem::path& dir, const nlohmann::json& config_json) {
    const std::filesystem::path proc_path = dir / "processor_config.json";
    const std::filesystem::path gen_path = dir / "generation_config.json";
    const nlohmann::json processor_json =
        std::filesystem::exists(proc_path) ? cfg::read_json(proc_path) : nlohmann::json::object();
    const nlohmann::json generation_json =
        std::filesystem::exists(gen_path) ? cfg::read_json(gen_path) : nlohmann::json::object();

    Config cfg = parse_config(config_json, processor_json, generation_json);

    // Prefer model.safetensors directly so sidecar fp8_scales.safetensors is ignored; fall back to open_dir for sharded.
    const std::filesystem::path single = dir / "model.safetensors";
    std::unique_ptr<SafetensorsWeights> base =
        std::filesystem::exists(single) ? SafetensorsWeights::open_file(single) : SafetensorsWeights::open_dir(dir);
    auto weights = std::make_unique<CohereWeightStore>(std::move(base), cfg);

    log::info("cohere_asr: ", cfg.encoder.num_hidden_layers, "x", cfg.encoder.hidden_size, " encoder + ",
              cfg.decoder.num_hidden_layers, "x", cfg.decoder.hidden_size, " decoder",
              cfg.alignment.present ? " + 2-stage word-timestamp alignment head" : "");
    return std::make_unique<CohereAsrModel>(dir, std::move(cfg), std::move(weights));
}

}  // namespace xs::cohere_asr
