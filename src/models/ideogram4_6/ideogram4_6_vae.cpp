// AutoencoderKLFlux2 (Ideogram 4.6 dev VAE):
// - Encoder: RGB [-1, 1] [1, 3, H, W] -> GroupNorm(32, 1e-6) + SiLU + ResNets + Downsamplers (pad right=1, bottom=1) +
//   Mid AttnBlock -> quant_conv -> mean (first 32 channels) -> 2x2 latent normalization -> 4x4 reference packing
//   [H/32 * W/32, 512].
// - Decoder: 2x2 output latents [H/16 * W/16, 128] -> denormalize + unpatch -> post_quant_conv + conv_in + mid_block +
//   windowed up_blocks.{0..3} + conv_norm_out + SiLU + conv_out -> RGB [-1, 1] [3, H, W].

#include <algorithm>
#include <cmath>
#include <vector>

#include "models/ideogram4_6/ideogram4_6.h"
#include "util/error.h"

namespace xs::ideogram4_6 {
namespace {

using graph::AttentionAttrs;
using graph::Conv2dAttrs;
using graph::Graph;
using graph::Value;

class VaeBuilder {
public:
    VaeBuilder(Graph& g, const VaeConfig& c, const WeightStore& w) : g_(g), c_(c), w_(w) {}

    Value weight(const std::string& name) const { return g_.weight(w_, name); }
    const Dims& shape(Value x) const { return g_.type(x).shape; }

    Value conv(Value x, const std::string& name, int64_t kernel, int64_t upsample = 1) const {
        Conv2dAttrs a;
        a.pad_top = a.pad_bottom = a.pad_left = a.pad_right = kernel / 2;
        a.upsample = upsample;
        return g_.conv2d(x, weight(name + ".weight"), weight(name + ".bias"), a);
    }

    Value conv_downsample(Value x, const std::string& name) const {
        Conv2dAttrs a;
        a.stride_h = a.stride_w = 2;
        a.pad_top = a.pad_left = 0;
        a.pad_bottom = a.pad_right = 1;
        return g_.conv2d(x, weight(name + ".weight"), weight(name + ".bias"), a);
    }

    Value gnorm(Value x, const std::string& name) const {
        return g_.group_norm(x, weight(name + ".weight"), weight(name + ".bias"), static_cast<int>(c_.norm_num_groups),
                             1e-6f);
    }

    Value residual(Value x, const std::string& p, int64_t in_ch, int64_t out_ch) const {
        const Value h = in_ch == out_ch ? x : conv(x, p + "conv_shortcut", 1);
        Value y = conv(g_.silu(gnorm(x, p + "norm1")), p + "conv1", 3);
        y = conv(g_.silu(gnorm(y, p + "norm2")), p + "conv2", 3);
        return g_.add(y, h);
    }

    // [1, C, H, W] <-> [H * W, C]
    Value to_rows(Value x) const {
        const Dims& s = shape(x);
        return g_.transpose(g_.reshape(x, {s[1], s[2] * s[3]}), {1, 0});
    }
    Value from_rows(Value r, int64_t h, int64_t w) const {
        return g_.reshape(g_.transpose(r, {1, 0}), {1, shape(r)[1], h, w});
    }

    Value linear2d(Value r, const std::string& p) const {
        return g_.add(g_.matmul(r, weight(p + ".weight")), weight(p + ".bias"));
    }

    Value attention(Value x, const std::string& p) const {
        const Dims& s = shape(x);
        const int64_t ch = s[1], h = s[2], w = s[3], pixels = h * w;
        const Value r = to_rows(gnorm(x, p + "group_norm"));
        const Value q = g_.reshape(linear2d(r, p + "to_q"), {pixels, 1, ch});
        const Value k = g_.reshape(linear2d(r, p + "to_k"), {pixels, 1, ch});
        const Value v = g_.reshape(linear2d(r, p + "to_v"), {pixels, 1, ch});
        AttentionAttrs a;
        a.causal = false;
        a.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(ch)));
        const Value att = g_.reshape(g_.attention(q, k, v, a), {pixels, ch});
        const Value o = linear2d(att, p + "to_out.0");
        return g_.add(from_rows(o, h, w), x);
    }

    // Decoder head: 2x2-packed output latents [grid_h * grid_w, 128] -> mid_block output [1, 512, lh, lw].
    Value decoder_head(Value latents, int64_t lh, int64_t lw) const {
        const int64_t grid_h = lh / kPatchSize;
        const int64_t grid_w = lw / kPatchSize;
        const std::vector<float> scale_v(kLatentScale.begin(), kLatentScale.end());
        const std::vector<float> shift_v(kLatentShift.begin(), kLatentShift.end());
        Value z = g_.add(g_.mul(latents, g_.constant(HostTensor::from_vector(DType::F32, {1, 128}, scale_v))),
                         g_.constant(HostTensor::from_vector(DType::F32, {1, 128}, shift_v)));
        // [grid_h * grid_w, 128] -> [grid_h, grid_w, 2, 2, 32] -> [32, grid_h, 2, grid_w, 2] -> [1, 32, lh, lw]
        z = g_.reshape(z, {grid_h, grid_w, kPatchSize, kPatchSize, c_.z_channels});
        z = g_.transpose(z, {4, 0, 2, 1, 3});
        z = g_.reshape(z, {1, c_.z_channels, lh, lw});

        Value x = conv(z, "post_quant_conv", 1);
        x = conv(x, "decoder.conv_in", 3);
        {
            Graph::Scope s(g_, "mid");
            const int64_t ch = c_.up_in(0);
            x = residual(x, "decoder.mid_block.resnets.0.", ch, ch);
            x = attention(x, "decoder.mid_block.attentions.0.");
            x = residual(x, "decoder.mid_block.resnets.1.", ch, ch);
        }
        return x;
    }

    // Decoder up block i (0..levels-1); the last block finishes with conv_norm_out -> SiLU -> conv_out -> clamp(-1, 1).
    Value decoder_up(size_t i, Value x) const {
        Graph::Scope s(g_, "up." + std::to_string(i));
        const std::string p = "decoder.up_blocks." + std::to_string(i) + ".";
        const int64_t in_ch = c_.up_in(i), out_ch = c_.up_out(i);
        for (int64_t j = 0; j <= c_.num_res_blocks; ++j) {
            x = residual(x, p + "resnets." + std::to_string(j) + ".", j == 0 ? in_ch : out_ch, out_ch);
        }
        if (i + 1 < c_.levels()) {
            return conv(x, p + "upsamplers.0.conv", 3, 2);
        }
        x = conv(g_.silu(gnorm(x, "decoder.conv_norm_out")), "decoder.conv_out", 3);
        const Dims& d = shape(x);
        return g_.reshape(g_.clamp(x, -1.0f, 1.0f), {d[1], d[2], d[3]});
    }

    // Full VAE encoder: RGB [-1, 1] [1, 3, H, W] -> normalized 4x4-packed reference latents [gh*gw, 512].
    Value encode_image(Value img, int64_t width, int64_t height) const {
        Value x = conv(img, "encoder.conv_in", 3);
        for (size_t i = 0; i < c_.levels(); ++i) {
            Graph::Scope s(g_, "down." + std::to_string(i));
            const std::string p = "encoder.down_blocks." + std::to_string(i) + ".";
            const int64_t in_ch = c_.down_in(i), out_ch = c_.down_out(i);
            for (int64_t j = 0; j < c_.num_res_blocks; ++j) {
                x = residual(x, p + "resnets." + std::to_string(j) + ".", j == 0 ? in_ch : out_ch, out_ch);
            }
            if (i + 1 < c_.levels()) {
                x = conv_downsample(x, p + "downsamplers.0.conv");
            }
        }
        {
            Graph::Scope s(g_, "mid");
            const int64_t ch = c_.down_out(c_.levels() - 1);
            x = residual(x, "encoder.mid_block.resnets.0.", ch, ch);
            x = attention(x, "encoder.mid_block.attentions.0.");
            x = residual(x, "encoder.mid_block.resnets.1.", ch, ch);
        }
        x = conv(g_.silu(gnorm(x, "encoder.conv_norm_out")), "encoder.conv_out", 3);
        x = conv(x, "quant_conv", 1);  // [1, 64, lh, lw]
        Value z = g_.slice(x, 1, 0, c_.z_channels);  // mean: [1, 32, lh, lw]

        const int64_t lh = height / c_.scale;
        const int64_t lw = width / c_.scale;
        const int64_t h2 = lh / kPatchSize;
        const int64_t w2 = lw / kPatchSize;
        const int64_t gh = lh / kRefPatchSize;
        const int64_t gw = lw / kRefPatchSize;

        // Apply per-(2x2 patch, 32 channels) normalization: z = (z - shift) * inv_scale.
        std::vector<float> neg_shift(128), inv_scale(128);
        for (size_t i = 0; i < 128; ++i) {
            neg_shift[i] = -kLatentShift[i];
            inv_scale[i] = 1.0f / kLatentScale[i];
        }
        z = g_.reshape(z, {c_.z_channels, h2, kPatchSize, w2, kPatchSize});
        z = g_.transpose(z, {1, 3, 2, 4, 0});  // [h2, w2, 2, 2, 32]
        z = g_.reshape(z, {h2 * w2, 128});
        z = g_.mul(g_.add(z, g_.constant(HostTensor::from_vector(DType::F32, {1, 128}, neg_shift))),
                   g_.constant(HostTensor::from_vector(DType::F32, {1, 128}, inv_scale)));
        z = g_.reshape(z, {h2, w2, kPatchSize, kPatchSize, c_.z_channels});
        z = g_.transpose(z, {4, 0, 2, 1, 3});  // [32, h2, 2, w2, 2]
        z = g_.reshape(z, {c_.z_channels, gh, kRefPatchSize, gw, kRefPatchSize});
        z = g_.transpose(z, {1, 3, 2, 4, 0});  // [gh, gw, 4, 4, 32]
        return g_.reshape(z, {gh * gw, c_.z_channels * kRefPatchSize * kRefPatchSize});
    }

private:
    Graph& g_;
    const VaeConfig& c_;
    const WeightStore& w_;
};

std::string buffer_label(size_t i) {
    return "ideogram.decoder.up." + std::to_string(i);
}

Graph stage_program(const VaeConfig& c, const WeightStore& w, bool head, size_t first, size_t last, int64_t rows,
                    int64_t window, int64_t columns) {
    Graph g;
    const VaeBuilder b(g, c, w);
    Value x = head ? b.decoder_head(
                         g.input("latents", DType::F32,
                                 {(rows / kPatchSize) * (columns / kPatchSize), c.z_channels * kPatchSize * kPatchSize}),
                         rows, columns)
                   : g.buffer_read(buffer_label(first), {1, c.up_in(first), rows, columns}, 2, window,
                                   g.input("at", DType::I32, {1}));
    int64_t scale = 1;
    for (size_t i = first; i < last; ++i) {
        x = b.decoder_up(i, x);
        scale *= i + 1 < c.levels() ? 2 : 1;
    }
    if (last == c.levels()) {
        g.output("image", x);
    } else {
        g.output("written", g.buffer_write(buffer_label(last), {1, c.up_in(last), rows * scale, columns * scale}, 2, x,
                                           g.input("place", DType::I32, {3})));
    }
    g.validate();
    return g;
}

int64_t widest(const Graph& g) {
    int64_t m = 0;
    for (const auto& n : g.nodes()) {
        for (const auto& t : n.outputs) m = std::max(m, numel(t.shape));
    }
    return m;
}

int64_t ceil_div(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

}  // namespace

Graph vae_encoder_graph(const VaeConfig& c, const WeightStore& w, int64_t width, int64_t height) {
    const int64_t mult = c.scale * kRefPatchSize;  // 32
    XS_CHECK(width > 0 && height > 0 && width % mult == 0 && height % mult == 0, "ideogram4_6: reference size ", width,
             "x", height, " is not a multiple of ", mult);
    Graph g;
    const VaeBuilder b(g, c, w);
    const Value img = g.input("image", DType::F32, {1, c.in_channels, height, width});
    g.output("latents", b.encode_image(img, width, height));
    g.validate();
    return g;
}

std::vector<DecoderStage> vae_decoder_stages(const VaeConfig& c, const WeightStore& w, int64_t width, int64_t height,
                                             int64_t band_elements) {
    const int64_t mult = c.scale * kPatchSize;  // 16
    XS_CHECK(width > 0 && height > 0 && width % mult == 0 && height % mult == 0, "ideogram4_6: image size ", width, "x",
             height, " is not a multiple of ", mult);
    XS_CHECK(band_elements >= 0, "ideogram4_6: a band of ", band_elements, " elements");
    const size_t levels = c.levels();
    const auto scale = [&](size_t i) -> int64_t { return i + 1 < levels ? 2 : 1; };
    // GroupNorm operates over the full spatial plane of each block, so windowing cuts GroupNorm stats slightly unless
    // the stage fits whole. With Ideogram's 11.3 GiB NF4 footprint on a 24 GiB B60, 1024x1024 fits completely whole
    // in one pass; windowing kicks in only for very large images (> 2048px) where VRAM would otherwise run out.
    const int64_t halo = 2 * (c.num_res_blocks + 1) + 1;
    std::vector<int64_t> window(levels, 0);
    for (size_t i = 0, rows = static_cast<size_t>(height / c.scale), columns = static_cast<size_t>(width / c.scale);
         i < levels && band_elements > 0; ++i) {
        const auto r = static_cast<int64_t>(rows), col = static_cast<int64_t>(columns);
        const int64_t per_row = ceil_div(widest(stage_program(c, w, false, i, i + 1, r, r, col)), r);
        const int64_t most = std::max(4 * halo, band_elements / per_row);
        if (most < r) {
            const int64_t n = ceil_div(r, most - 2 * halo);
            if (ceil_div(r, n) + 2 * halo < r) window[i] = ceil_div(r, n) + 2 * halo;
        }
        rows *= static_cast<size_t>(scale(i));
        columns *= static_cast<size_t>(scale(i));
    }
    std::vector<DecoderStage> stages;
    int64_t rows = height / c.scale, columns = width / c.scale;
    for (size_t first = 0; first < levels || stages.empty();) {
        const bool head = stages.empty();
        size_t last = first;
        DecoderStage s;
        s.rows = rows;
        if (!head && window[first] > 0) {
            s.window = window[first];
            s.halo = halo;
            last = first + 1;
        } else {
            s.window = rows;
            while (last < levels && window[last] == 0) ++last;
        }
        for (size_t i = first; i < last; ++i) s.scale *= scale(i);
        s.program = stage_program(c, w, head, first, last, rows, s.window, columns);
        rows *= s.scale;
        columns *= s.scale;
        if (last < levels) s.buffer_elements = c.up_in(last) * rows * columns;
        stages.push_back(std::move(s));
        first = last;
    }
    return stages;
}

}  // namespace xs::ideogram4_6
