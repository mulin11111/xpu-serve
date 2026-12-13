#include "backend/cpu_ref/ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <numbers>
#include <numeric>
#include <vector>

#include "util/error.h"

namespace xs::cpu_ref {

namespace {

constexpr int64_t kMatmulColumnsPerItem = 16;  // weight rows a work item keeps hot in cache across all x rows

void check_f32(const HostTensor& t, const char* what) {
    XS_CHECK(t.dtype() == DType::F32, what, " must be f32, got ", dtype_name(t.dtype()));
}

int64_t int_at(const HostTensor& t, int64_t i) {
    switch (t.dtype()) {
        case DType::I32:
            return t.data<int32_t>()[i];
        case DType::I64:
            return t.data<int64_t>()[i];
        default:
            fail("expected an integer tensor, got ", dtype_name(t.dtype()));
    }
}

template <typename Fn>
HostTensor map_unary(const HostTensor& x, Fn fn) {
    check_f32(x, "elementwise operand");
    HostTensor out(DType::F32, x.shape());
    std::transform(x.data<float>(), x.data<float>() + x.numel(), out.data<float>(), fn);
    return out;
}

// numpy broadcasting: shapes align on the right; a dim of 1 stretches.
Dims broadcast_shape(const Dims& a, const Dims& b) {
    const size_t rank = std::max(a.size(), b.size());
    Dims out(rank);
    for (size_t i = 0; i < rank; ++i) {
        const int64_t da = i < rank - a.size() ? 1 : a[i - (rank - a.size())];
        const int64_t db = i < rank - b.size() ? 1 : b[i - (rank - b.size())];
        XS_CHECK(da == db || da == 1 || db == 1, "cannot broadcast ", dims_to_string(a), " with ", dims_to_string(b));
        out[i] = da == 1 ? db : da;
    }
    return out;
}

// Row-major element strides of `shape` aligned to `out`, with stride 0 on broadcast dims.
std::vector<int64_t> broadcast_strides(const Dims& shape, const Dims& out) {
    std::vector<int64_t> strides(out.size(), 0);
    int64_t stride = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        const size_t o = i + (out.size() - shape.size());
        strides[o] = shape[i] == 1 ? 0 : stride;
        stride *= shape[i];
    }
    return strides;
}

template <typename Fn>
HostTensor map_binary(const HostTensor& a, const HostTensor& b, Fn fn) {
    check_f32(a, "elementwise operand");
    check_f32(b, "elementwise operand");
    const Dims out_shape = broadcast_shape(a.shape(), b.shape());
    HostTensor out(DType::F32, out_shape);
    const std::vector<int64_t> sa = broadcast_strides(a.shape(), out_shape);
    const std::vector<int64_t> sb = broadcast_strides(b.shape(), out_shape);
    const float* pa = a.data<float>();
    const float* pb = b.data<float>();
    float* po = out.data<float>();
    std::vector<int64_t> index(out_shape.size(), 0);
    int64_t oa = 0;
    int64_t ob = 0;
    for (int64_t i = 0; i < out.numel(); ++i) {
        po[i] = fn(pa[oa], pb[ob]);
        for (size_t d = out_shape.size(); d-- > 0;) {  // odometer increment of the output index
            oa += sa[d];
            ob += sb[d];
            if (++index[d] < out_shape[d]) break;
            oa -= sa[d] * out_shape[d];
            ob -= sb[d] * out_shape[d];
            index[d] = 0;
        }
    }
    return out;
}

// f32 products are exact in double; four partial sums keep the loop pipelined.
double dot(const float* a, const float* b, int64_t n) {
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += static_cast<double>(a[i]) * b[i];
        s1 += static_cast<double>(a[i + 1]) * b[i + 1];
        s2 += static_cast<double>(a[i + 2]) * b[i + 2];
        s3 += static_cast<double>(a[i + 3]) * b[i + 3];
    }
    for (; i < n; ++i)
        s0 += static_cast<double>(a[i]) * b[i];
    return (s0 + s1) + (s2 + s3);
}

// Softmax-weighted sum of v rows for one query head over keys [first, last]: those `visible` keeps (empty: all).
// `rel` [rel_extent]: this query head's bias by how far back a key sits from `pos`, and `sink`, its extra logit; or
// both null.
void attend_one(const float* q, const HostTensor& k_all, const HostTensor& v_all, int64_t kv_head, int64_t first,
                int64_t last, const graph::AttentionAttrs& attrs, const float* key_bias,
                const std::function<bool(int64_t)>& visible, const float* rel, const float* sink, int64_t pos,
                float* out) {
    const int64_t kv_heads = k_all.dim(1);
    const int64_t head_dim = k_all.dim(2);
    const float* k = k_all.data<float>();
    const float* v = v_all.data<float>();
    std::vector<double> scores(static_cast<size_t>(last - first + 1));
    double max_score = -std::numeric_limits<double>::infinity();
    for (int64_t j = first; j <= last; ++j) {
        if (visible && !visible(j)) {
            scores[static_cast<size_t>(j - first)] = -std::numeric_limits<double>::infinity();
            continue;
        }
        double s = attrs.scale * dot(q, k + (j * kv_heads + kv_head) * head_dim, head_dim);
        if (attrs.softcap > 0.0f) s = attrs.softcap * std::tanh(s / attrs.softcap);
        if (key_bias != nullptr) s += key_bias[j];
        if (rel != nullptr && pos - j < attrs.rel_extent) s += rel[pos - j];
        scores[static_cast<size_t>(j - first)] = s;
        max_score = std::max(max_score, s);
    }
    double denom = 0;
    if (sink != nullptr) {
        max_score = std::max(max_score, static_cast<double>(*sink));
        denom = std::exp(*sink - max_score);
    }
    for (double& s : scores) {
        s = std::exp(s - max_score);
        denom += s;
    }
    std::vector<double> acc(static_cast<size_t>(head_dim), 0.0);
    for (int64_t j = first; j <= last; ++j) {
        const double p = scores[static_cast<size_t>(j - first)] / denom;
        const float* vj = v + (j * kv_heads + kv_head) * head_dim;
        for (int64_t d = 0; d < head_dim; ++d)
            acc[static_cast<size_t>(d)] += p * vj[d];
    }
    for (int64_t d = 0; d < head_dim; ++d)
        out[d] = static_cast<float>(acc[static_cast<size_t>(d)]);
}

}  // namespace

HostTensor gather(const HostTensor& table, const HostTensor& ids) {
    XS_CHECK(table.dtype() == DType::F32 || table.dtype() == DType::I32, "gather table must be f32 or i32, got ",
             dtype_name(table.dtype()));
    const int64_t rows = table.dim(0);
    const int64_t width = table.dim(1);
    Dims shape = ids.shape();
    shape.push_back(width);
    HostTensor out(table.dtype(), std::move(shape));
    const size_t row_bytes = static_cast<size_t>(width) * 4;  // f32 or i32
    for (int64_t i = 0; i < ids.numel(); ++i) {
        const int64_t id = int_at(ids, i);
        XS_CHECK(id >= 0 && id < rows, "gather id ", id, " at index ", i, " is outside the table of ", rows, " rows");
        std::memcpy(static_cast<std::byte*>(out.raw()) + i * row_bytes,
                    static_cast<const std::byte*>(table.raw()) + id * row_bytes, row_bytes);
    }
    return out;
}

HostTensor matmul(ThreadPool& pool, const HostTensor& x, const HostTensor& w) {
    check_f32(x, "matmul x");
    check_f32(w, "matmul weight");
    const int64_t n = w.dim(0);
    const int64_t k = w.dim(1);
    XS_CHECK(x.rank() >= 1 && x.shape().back() == k, "matmul x ", dims_to_string(x.shape()), " does not match weight ",
             dims_to_string(w.shape()));
    const int64_t m = x.numel() / k;
    Dims out_shape = x.shape();
    out_shape.back() = n;
    HostTensor out(DType::F32, out_shape);
    const float* px = x.data<float>();
    const float* pw = w.data<float>();
    float* po = out.data<float>();
    const int64_t items = (n + kMatmulColumnsPerItem - 1) / kMatmulColumnsPerItem;
    pool.parallel_for(items, [&](int64_t item) {
        const int64_t col_end = std::min(n, (item + 1) * kMatmulColumnsPerItem);
        for (int64_t row = 0; row < m; ++row) {
            for (int64_t col = item * kMatmulColumnsPerItem; col < col_end; ++col) {
                po[row * n + col] = static_cast<float>(dot(px + row * k, pw + col * k, k));
            }
        }
    });
    return out;
}

HostTensor add(const HostTensor& a, const HostTensor& b) {
    return map_binary(a, b, [](float x, float y) { return x + y; });
}

HostTensor mul(const HostTensor& a, const HostTensor& b) {
    return map_binary(a, b, [](float x, float y) { return x * y; });
}

HostTensor scale(const HostTensor& x, float factor) {
    return map_unary(x, [factor](float v) { return v * factor; });
}

HostTensor tanh(const HostTensor& x) {
    return map_unary(x, [](float v) { return static_cast<float>(std::tanh(static_cast<double>(v))); });
}

HostTensor gelu_tanh(const HostTensor& x) {
    return map_unary(x, [](float v) {
        const double d = v;
        const double inner = std::sqrt(2.0 / std::numbers::pi) * (d + 0.044715 * d * d * d);
        return static_cast<float>(0.5 * d * (1.0 + std::tanh(inner)));
    });
}

HostTensor gelu(const HostTensor& x) {
    return map_unary(x, [](float v) {
        const double d = v;
        return static_cast<float>(0.5 * d * (1.0 + std::erf(d / std::numbers::sqrt2)));
    });
}

HostTensor softcap(const HostTensor& x, float cap) {
    return map_unary(x, [cap](float v) {
        return static_cast<float>(static_cast<double>(cap) * std::tanh(static_cast<double>(v) / cap));
    });
}

HostTensor sigmoid(const HostTensor& x) {
    return map_unary(x, [](float v) { return static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(v)))); });
}

HostTensor silu(const HostTensor& x) {
    return map_unary(x, [](float v) {
        const double d = v;
        return static_cast<float>(d / (1.0 + std::exp(-d)));
    });
}

HostTensor softplus(const HostTensor& x) {
    return map_unary(x, [](float v) {
        const double d = v;
        return static_cast<float>(d > 20.0 ? d : std::log1p(std::exp(d)));  // torch's threshold: identity above 20
    });
}

HostTensor leaky_relu(const HostTensor& x, float negative_slope) {
    return map_unary(x, [negative_slope](float v) { return v >= 0.0f ? v : v * negative_slope; });
}

HostTensor signed_sqrt(const HostTensor& x, float eps) {
    return map_unary(x, [eps](float v) {
        const double d = v;
        const double r = std::sqrt(std::max(std::fabs(d), static_cast<double>(eps)));
        return static_cast<float>(d > 0.0 ? r : d < 0.0 ? -r : 0.0);
    });
}

HostTensor clamp(const HostTensor& x, float lo, float hi) {
    return map_unary(x, [lo, hi](float v) { return std::min(std::max(v, lo), hi); });
}

HostTensor rms_norm(const HostTensor& x, const HostTensor* weight, float eps, int axis) {
    check_f32(x, "rms_norm x");
    const size_t a = axis < 0 ? x.rank() - 1 : static_cast<size_t>(axis);
    XS_CHECK(a < x.rank(), "rms_norm over axis ", axis, " of ", dims_to_string(x.shape()));
    const int64_t width = x.dim(a);
    int64_t inner = 1;
    for (size_t d = a + 1; d < x.rank(); ++d)
        inner *= x.dim(d);
    if (weight != nullptr) {
        check_f32(*weight, "rms_norm weight");
        XS_CHECK(weight->numel() == width || (inner == 1 && weight->numel() % width == 0), "rms_norm weight has ",
                 weight->numel(), " elements for rows of ", width);
    }
    const int64_t weight_rows = weight != nullptr ? weight->numel() / width : 1;  // row r reads row r % weight_rows
    HostTensor out(DType::F32, x.shape());
    for (int64_t row = 0; row < x.numel() / width; ++row) {  // (outer, inner) pairs: a vector of `width` at `inner`
        const int64_t base = row / inner * width * inner + row % inner;
        const float* in = x.data<float>() + base;
        float* o = out.data<float>() + base;
        double sum_sq = 0;
        for (int64_t i = 0; i < width; ++i)
            sum_sq += static_cast<double>(in[i * inner]) * in[i * inner];
        const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(width) + eps);
        const float* wr = weight != nullptr ? weight->data<float>() + row % weight_rows * width : nullptr;
        for (int64_t i = 0; i < width; ++i) {
            const double w = wr != nullptr ? wr[i] : 1.0;
            o[i * inner] = static_cast<float>(in[i * inner] * inv_rms * w);
        }
    }
    return out;
}

HostTensor reshape(const HostTensor& x, const Dims& shape) {
    return x.clone().reshaped(shape);
}

HostTensor slice(const HostTensor& x, int axis, int64_t begin, int64_t end) {
    XS_CHECK(axis >= 0 && static_cast<size_t>(axis) < x.rank(), "slice axis ", axis, " out of range for ",
             dims_to_string(x.shape()));
    const int64_t dim = x.dim(static_cast<size_t>(axis));
    const int64_t b = begin < 0 ? begin + dim : begin;
    const int64_t e = end == graph::kSliceEnd ? dim : (end < 0 ? end + dim : end);
    XS_CHECK(b >= 0 && b < e && e <= dim, "slice [", begin, ", ", end, ") out of range for runtime dim ", dim);
    int64_t outer = 1;
    for (int i = 0; i < axis; ++i)
        outer *= x.dim(static_cast<size_t>(i));
    const int64_t inner = x.numel() / (outer * dim);
    Dims out_shape = x.shape();
    out_shape[static_cast<size_t>(axis)] = e - b;
    HostTensor out(x.dtype(), out_shape);
    const size_t elem = dtype_size(x.dtype());
    const size_t chunk = static_cast<size_t>((e - b) * inner) * elem;
    const auto* src = static_cast<const unsigned char*>(x.raw());
    auto* dst = static_cast<unsigned char*>(out.raw());
    for (int64_t o = 0; o < outer; ++o) {
        std::memcpy(dst + static_cast<size_t>(o) * chunk, src + static_cast<size_t>((o * dim + b) * inner) * elem,
                    chunk);
    }
    return out;
}

HostTensor transpose(const HostTensor& x, const std::vector<int>& perm) {
    const size_t rank = x.rank();
    XS_CHECK(perm.size() == rank, "transpose of ", dims_to_string(x.shape()), " with ", perm.size(), " axes");
    Dims out_shape(rank);
    for (size_t i = 0; i < rank; ++i)
        out_shape[i] = x.dim(static_cast<size_t>(perm[i]));
    // Element stride in x of each output axis.
    std::vector<int64_t> in_strides(rank, 1);
    for (size_t d = rank; d-- > 1;)
        in_strides[d - 1] = in_strides[d] * x.dim(d);
    std::vector<int64_t> strides(rank);
    for (size_t i = 0; i < rank; ++i)
        strides[i] = in_strides[static_cast<size_t>(perm[i])];
    HostTensor out(x.dtype(), out_shape);
    const size_t elem = dtype_size(x.dtype());
    const auto* src = static_cast<const unsigned char*>(x.raw());
    auto* dst = static_cast<unsigned char*>(out.raw());
    std::vector<int64_t> index(rank, 0);
    int64_t offset = 0;
    for (int64_t i = 0; i < out.numel(); ++i) {
        std::memcpy(dst + static_cast<size_t>(i) * elem, src + static_cast<size_t>(offset) * elem, elem);
        for (size_t d = rank; d-- > 0;) {  // odometer increment of the output index
            offset += strides[d];
            if (++index[d] < out_shape[d]) break;
            offset -= strides[d] * out_shape[d];
            index[d] = 0;
        }
    }
    return out;
}

HostTensor rope(const HostTensor& x, const HostTensor& positions, const HostTensor& inv_freq, int64_t rotary_dim,
                const HostTensor* pair_axes, bool interleaved) {
    check_f32(x, "rope x");
    check_f32(inv_freq, "rope inv_freq");
    const int64_t tokens = x.dim(0);
    const int64_t heads = x.dim(1);
    const int64_t dim = x.dim(2);
    const int64_t rotated = rotary_dim == 0 ? dim : rotary_dim;
    const int64_t sections = positions.rank() == 2 ? positions.dim(1) : 1;
    if (pair_axes != nullptr) {  // one section; pair i reads axis pair_axes[i]
        const int64_t half = rotated / 2;
        XS_CHECK(pair_axes->numel() == half && inv_freq.numel() == half, "rope pair_axes and inv_freq hold ",
                 pair_axes->numel(), " and ", inv_freq.numel(), " entries for ", half, " pairs");
        HostTensor out = x.clone();
        for (int64_t t = 0; t < tokens; ++t) {
            for (int64_t i = 0; i < half; ++i) {
                const int64_t axis = int_at(*pair_axes, i);
                XS_CHECK(axis >= 0 && axis < sections, "rope pair_axes[", i, "] = ", axis, " of ", sections, " axes");
                const double pos = static_cast<double>(int_at(positions, t * sections + axis));
                const double angle = pos * inv_freq.data<float>()[i];
                const double c = std::cos(angle), sn = std::sin(angle);
                const int64_t lo = interleaved ? 2 * i : i, hi = interleaved ? 2 * i + 1 : half + i;
                for (int64_t h = 0; h < heads; ++h) {
                    const int64_t base = (t * heads + h) * dim;
                    const double x1 = x.data<float>()[base + lo];
                    const double x2 = x.data<float>()[base + hi];
                    out.data<float>()[base + lo] = static_cast<float>(x1 * c - x2 * sn);
                    out.data<float>()[base + hi] = static_cast<float>(x2 * c + x1 * sn);
                }
            }
        }
        return out;
    }
    const int64_t width = rotated / sections;
    const int64_t half = width / 2;
    XS_CHECK(positions.numel() == tokens * sections, "rope has ", positions.numel(), " positions for ", tokens,
             " tokens of ", sections, " sections");
    XS_CHECK(inv_freq.numel() == half, "rope inv_freq has ", inv_freq.numel(), " entries, expected ", half);
    HostTensor out = x.clone();  // channels past rotary_dim pass through
    for (int64_t t = 0; t < tokens; ++t) {
        for (int64_t s = 0; s < sections; ++s) {
            const double pos = static_cast<double>(int_at(positions, t * sections + s));
            for (int64_t i = 0; i < half; ++i) {
                const double angle = pos * inv_freq.data<float>()[i];
                const double c = std::cos(angle);
                const double sn = std::sin(angle);
                const int64_t lo = interleaved ? 2 * i : i, hi = interleaved ? 2 * i + 1 : half + i;
                for (int64_t h = 0; h < heads; ++h) {
                    const int64_t base = (t * heads + h) * dim + s * width;
                    const double x1 = x.data<float>()[base + lo];
                    const double x2 = x.data<float>()[base + hi];
                    out.data<float>()[base + lo] = static_cast<float>(x1 * c - x2 * sn);
                    out.data<float>()[base + hi] = static_cast<float>(x2 * c + x1 * sn);
                }
            }
        }
    }
    return out;
}

HostTensor l2_clip(const HostTensor& x, float threshold, float eps) {
    check_f32(x, "l2_clip x");
    const int64_t d = x.shape().back();
    HostTensor out(DType::F32, x.shape());
    for (int64_t r = 0; r < x.numel() / d; ++r) {
        const float* in = x.data<float>() + r * d;
        const double factor = std::min(1.0, threshold / (std::sqrt(dot(in, in, d)) + eps));
        for (int64_t i = 0; i < d; ++i)
            out.data<float>()[r * d + i] = static_cast<float>(in[i] * factor);
    }
    return out;
}

HostTensor snake(const HostTensor& x, const HostTensor& alpha, const HostTensor& beta, int axis) {
    check_f32(x, "snake x");
    check_f32(alpha, "snake alpha");
    check_f32(beta, "snake beta");
    int64_t inner = 1;
    for (size_t d = static_cast<size_t>(axis) + 1; d < x.rank(); ++d) inner *= x.dim(d);
    const int64_t c = x.dim(static_cast<size_t>(axis));
    HostTensor out(DType::F32, x.shape());
    const float* in = x.data<float>();
    for (int64_t i = 0; i < x.numel(); ++i) {
        const int64_t ch = (i / inner) % c;
        const float s = std::sin(alpha.data<float>()[ch] * in[i]);
        out.data<float>()[i] = in[i] + beta.data<float>()[ch] * s * s;
    }
    return out;
}

HostTensor dynamic_conv(const HostTensor& x, const HostTensor& w, const HostTensor& taps, std::vector<float>& state) {
    check_f32(x, "dynamic_conv x");
    check_f32(w, "dynamic_conv w");
    check_f32(taps, "dynamic_conv taps");
    const int64_t tokens = x.dim(0);
    const int64_t channels = x.dim(1);
    const int64_t kernel = w.dim(0);
    const int64_t groups = taps.dim(1);
    const int64_t past = kernel - 1;
    XS_CHECK(w.dim(1) == channels && taps.dim(0) == tokens && taps.dim(2) == kernel && channels % groups == 0 &&
                 static_cast<int64_t>(state.size()) == past * channels,
             "dynamic_conv shapes do not fit");
    const int64_t per_group = channels / groups;
    // x' = [state; x], [past + T, C]: the input j tokens back from t is row past + t - j
    std::vector<float> ext(static_cast<size_t>((past + tokens) * channels));
    std::copy(state.begin(), state.end(), ext.begin());
    std::copy(x.data<float>(), x.data<float>() + x.numel(), ext.begin() + past * channels);
    HostTensor out(DType::F32, {tokens, channels});
    for (int64_t t = 0; t < tokens; ++t) {
        for (int64_t c = 0; c < channels; ++c) {
            const float* tap = taps.data<float>() + (t * groups + c / per_group) * kernel;
            double acc = 0;
            for (int64_t j = 0; j < kernel; ++j) {
                acc += (static_cast<double>(w.data<float>()[j * channels + c]) + tap[j]) *
                       ext[static_cast<size_t>((past + t - j) * channels + c)];
            }
            out.data<float>()[t * channels + c] = static_cast<float>(acc);
        }
    }
    std::copy(ext.end() - past * channels, ext.end(), state.begin());
    return out;
}

HostTensor causal_conv(const HostTensor& x, const HostTensor& w, std::vector<float>& state) {
    check_f32(x, "causal_conv x");
    check_f32(w, "causal_conv w");
    const int64_t tokens = x.dim(0);
    const int64_t channels = x.dim(1);
    const int64_t kernel = w.dim(1);
    const int64_t past = kernel - 1;
    XS_CHECK(w.dim(0) == channels && static_cast<int64_t>(state.size()) == past * channels,
             "causal_conv shapes do not fit");
    // x' = [state; x], [past + T, C]
    std::vector<float> ext(static_cast<size_t>((past + tokens) * channels));
    std::copy(state.begin(), state.end(), ext.begin());
    std::copy(x.data<float>(), x.data<float>() + x.numel(), ext.begin() + past * channels);
    HostTensor out(DType::F32, {tokens, channels});
    for (int64_t t = 0; t < tokens; ++t) {
        for (int64_t c = 0; c < channels; ++c) {
            double acc = 0;
            for (int64_t j = 0; j < kernel; ++j)
                acc += static_cast<double>(w.data<float>()[c * kernel + j]) * ext[static_cast<size_t>((t + j) * channels + c)];
            out.data<float>()[t * channels + c] = static_cast<float>(acc);
        }
    }
    std::copy(ext.end() - past * channels, ext.end(), state.begin());
    return out;
}

HostTensor gated_delta(ThreadPool& pool, const HostTensor& q, const HostTensor& k, const HostTensor& v,
                       const HostTensor& g, const HostTensor& beta, float qk_l2norm_eps, std::vector<float>& state) {
    for (const HostTensor* t : {&q, &k, &v, &g, &beta}) check_f32(*t, "gated_delta operand");
    const int64_t tokens = q.dim(0);
    const int64_t k_heads = q.dim(1);
    const int64_t dk = q.dim(2);
    const int64_t v_heads = v.dim(1);
    const int64_t dv = v.dim(2);
    const int64_t group = v_heads / k_heads;
    XS_CHECK(static_cast<int64_t>(state.size()) == v_heads * dk * dv, "gated_delta state does not fit");
    HostTensor out(DType::F32, {tokens, v_heads, dv});
    const double q_scale = 1.0 / std::sqrt(static_cast<double>(dk));
    pool.parallel_for(v_heads, [&](int64_t h) {
        const int64_t kh = h / group;
        float* S = state.data() + h * dk * dv;  // [dk, dv]
        std::vector<double> qn(static_cast<size_t>(dk)), kn(static_cast<size_t>(dk)), kv(static_cast<size_t>(dv));
        for (int64_t t = 0; t < tokens; ++t) {
            const float* qt = q.data<float>() + (t * k_heads + kh) * dk;
            const float* kt = k.data<float>() + (t * k_heads + kh) * dk;
            double q_norm = 1.0, k_norm = 1.0;
            if (qk_l2norm_eps > 0.0f) {
                double sq = 0, sk = 0;
                for (int64_t i = 0; i < dk; ++i) {
                    sq += static_cast<double>(qt[i]) * qt[i];
                    sk += static_cast<double>(kt[i]) * kt[i];
                }
                q_norm = 1.0 / std::sqrt(sq + qk_l2norm_eps);
                k_norm = 1.0 / std::sqrt(sk + qk_l2norm_eps);
            }
            for (int64_t i = 0; i < dk; ++i) {
                qn[static_cast<size_t>(i)] = qt[i] * q_norm * q_scale;
                kn[static_cast<size_t>(i)] = kt[i] * k_norm;
            }
            const double decay = std::exp(static_cast<double>(g.data<float>()[t * v_heads + h]));
            const double b = beta.data<float>()[t * v_heads + h];
            const float* vt = v.data<float>() + (t * v_heads + h) * dv;
            // S *= decay; kv = S^T k
            std::fill(kv.begin(), kv.end(), 0.0);
            for (int64_t i = 0; i < dk; ++i) {
                float* row = S + i * dv;
                for (int64_t j = 0; j < dv; ++j) {
                    row[j] = static_cast<float>(row[j] * decay);
                    kv[static_cast<size_t>(j)] += kn[static_cast<size_t>(i)] * row[j];
                }
            }
            // S += k (beta (v - kv))^T; out = S^T q
            float* o = out.data<float>() + (t * v_heads + h) * dv;
            std::vector<double> acc(static_cast<size_t>(dv), 0.0);
            for (int64_t i = 0; i < dk; ++i) {
                float* row = S + i * dv;
                for (int64_t j = 0; j < dv; ++j) {
                    row[j] = static_cast<float>(row[j] + kn[static_cast<size_t>(i)] * b * (vt[j] - kv[static_cast<size_t>(j)]));
                    acc[static_cast<size_t>(j)] += row[j] * qn[static_cast<size_t>(i)];
                }
            }
            for (int64_t j = 0; j < dv; ++j)
                o[j] = static_cast<float>(acc[static_cast<size_t>(j)]);
        }
    });
    return out;
}

HostTensor sparse_attention(ThreadPool& pool, const HostTensor& q, const HostTensor& k, const HostTensor& v,
                            const HostTensor& iq, const HostTensor& ik, const HostTensor& iv,
                            const HostTensor& key_norm, const HostTensor& inv_freq,
                            const graph::SparseAttentionAttrs& a, const HostTensor* at, const HostTensor* pair_axes) {
    for (const HostTensor* t : {&q, &k, &v, &iq, &ik, &iv, &key_norm, &inv_freq}) check_f32(*t, "sparse attention");
    XS_CHECK((at == nullptr) == (pair_axes == nullptr), "sparse attention: positions without pair_axes or the reverse");
    const int64_t axes = at != nullptr ? at->dim(2) : 1;
    if (at != nullptr) {
        check_f32(*at, "sparse attention positions");
        XS_CHECK(at->dim(0) == k.dim(0) && pair_axes->numel() == a.rotary_dim / 2, "sparse attention: positions of ",
                 at->dim(0), " rows over ", k.dim(0), " keys, ", pair_axes->numel(), " pair axes");
    }
    // The axis frequency i reads (0 without positions on several axes).
    std::vector<int64_t> axis_of(static_cast<size_t>(a.rotary_dim / 2), 0);
    for (int64_t i = 0; at != nullptr && i < a.rotary_dim / 2; ++i) {
        axis_of[static_cast<size_t>(i)] =
            pair_axes->dtype() == DType::I64 ? pair_axes->data<int64_t>()[i] : pair_axes->data<int32_t>()[i];
        XS_CHECK(axis_of[static_cast<size_t>(i)] >= 0 && axis_of[static_cast<size_t>(i)] < axes,
                 "sparse attention: pair_axes[", i, "] is not one of ", axes, " axes");
    }
    const int64_t tokens = q.dim(0), heads = q.dim(1), dim = q.dim(2);
    const int64_t keys = k.dim(0), kv_heads = k.dim(1);
    const int64_t index_heads = iq.dim(1), index_dim = iq.dim(2), half = index_dim / 2, pairs = a.rotary_dim / 2;
    const int64_t complete = keys / a.group, keep = a.budget / a.group, per_kv = heads / kv_heads;
    XS_CHECK(tokens <= keys, "sparse attention: ", tokens, " queries over ", keys, " keys");

    // Each complete group's key: the mean of its rows' indexer keys, RMS-normed, times the norm's weight, rotated at
    // the group's first position (on the axis each frequency reads, with positions on several).
    std::vector<double> gkey(static_cast<size_t>(complete * index_dim));
    pool.parallel_for(complete, [&](int64_t g) {
        double* out = gkey.data() + g * index_dim;
        for (int64_t c = 0; c < index_dim; ++c) {
            double s = 0;
            for (int64_t r = g * a.group; r < (g + 1) * a.group; ++r) {
                s += c < half ? ik.data<float>()[r * half + c] : iv.data<float>()[r * half + c - half];
            }
            out[c] = s / static_cast<double>(a.group);
        }
        double ms = 0;
        for (int64_t c = 0; c < index_dim; ++c) ms += out[c] * out[c];
        const double inv = 1.0 / std::sqrt(ms / static_cast<double>(index_dim) + a.eps);
        for (int64_t c = 0; c < index_dim; ++c) out[c] *= inv * key_norm.data<float>()[c];
        const int64_t first = g * a.group;
        for (int64_t i = 0; i < pairs; ++i) {
            const double pos = at != nullptr ? at->data<float>()[first * axes + axis_of[static_cast<size_t>(i)]]
                                             : static_cast<double>(first);
            const double angle = pos * inv_freq.data<float>()[i];
            const double c = std::cos(angle), sn = std::sin(angle);
            const double x1 = out[i], x2 = out[i + pairs];
            out[i] = x1 * c - x2 * sn;
            out[i + pairs] = x2 * c + x1 * sn;
        }
    });

    HostTensor out(DType::F32, {tokens, heads, dim});
    pool.parallel_for(tokens, [&](int64_t t) {
        const int64_t p = keys - tokens + t, visible = (p + 1) / a.group;
        std::vector<int64_t> picked;
        if (visible <= keep) {
            for (int64_t g = 0; g < visible; ++g) picked.push_back(g);
        } else {
            std::vector<std::pair<double, int64_t>> scored;
            for (int64_t g = 0; g < visible; ++g) {
                double s = 0;
                for (int64_t h = 0; h < index_heads; ++h) {
                    const float* qi = iq.data<float>() + (t * index_heads + h) * index_dim;
                    double d = 0;
                    for (int64_t c = 0; c < index_dim; ++c) d += static_cast<double>(qi[c]) * gkey[g * index_dim + c];
                    s += std::max(d, 0.0);
                }
                scored.push_back({s / std::sqrt(static_cast<double>(index_dim)), g});
            }
            std::stable_sort(scored.begin(), scored.end(),
                             [](const auto& x, const auto& y) { return x.first > y.first; });
            for (int64_t i = 0; i < keep; ++i) picked.push_back(scored[static_cast<size_t>(i)].second);
            std::sort(picked.begin(), picked.end());
        }
        std::vector<int64_t> rows;
        for (const int64_t g : picked) {
            for (int64_t r = g * a.group; r < (g + 1) * a.group; ++r) rows.push_back(r);
        }
        for (int64_t r = visible * a.group; r <= p; ++r) rows.push_back(r);
        std::vector<double> w(rows.size());
        for (int64_t h = 0; h < heads; ++h) {
            const float* qh = q.data<float>() + (t * heads + h) * dim;
            const int64_t kh = h / per_kv;
            double top = -std::numeric_limits<double>::infinity();
            for (size_t j = 0; j < rows.size(); ++j) {
                const float* kr = k.data<float>() + (rows[j] * kv_heads + kh) * dim;
                double d = 0;
                for (int64_t c = 0; c < dim; ++c) d += static_cast<double>(qh[c]) * kr[c];
                w[j] = d * a.scale;
                top = std::max(top, w[j]);
            }
            double sum = 0;
            for (double& x : w) sum += (x = std::exp(x - top));
            float* oh = out.data<float>() + (t * heads + h) * dim;
            for (int64_t c = 0; c < dim; ++c) {
                double acc = 0;
                for (size_t j = 0; j < rows.size(); ++j)
                    acc += w[j] * v.data<float>()[(rows[j] * kv_heads + kh) * dim + c];
                oh[c] = static_cast<float>(acc / sum);
            }
        }
    });
    return out;
}

HostTensor attention(ThreadPool& pool, const HostTensor& q, const HostTensor& k_all, const HostTensor& v_all,
                     const graph::AttentionAttrs& attrs, const HostTensor* key_bias, const HostTensor* groups,
                     const HostTensor* rel, const HostTensor* sink, const HostTensor* reach) {
    check_f32(q, "attention q");
    check_f32(k_all, "attention k");
    check_f32(v_all, "attention v");
    const int64_t tokens = q.dim(0);
    const int64_t q_heads = q.dim(1);
    const int64_t head_dim = q.dim(2);
    const int64_t kv_len = k_all.dim(0);
    const int64_t kv_heads = k_all.dim(1);
    const bool positioned = attrs.causal || attrs.sliding_window > 0;  // queries are the cache's last rows
    XS_CHECK(!positioned || kv_len >= tokens, "attention has ", kv_len, " keys for ", tokens, " queries");
    XS_CHECK(k_all.shape() == v_all.shape() && k_all.dim(2) == head_dim && q_heads % kv_heads == 0,
             "attention shapes q ", dims_to_string(q.shape()), ", k ", dims_to_string(k_all.shape()), ", v ",
             dims_to_string(v_all.shape()), " do not fit");
    const int64_t heads_per_kv = q_heads / kv_heads;
    XS_CHECK(key_bias == nullptr || key_bias->numel() == kv_len, "attention key bias of ",
             key_bias == nullptr ? 0 : key_bias->numel(), " for ", kv_len, " keys");
    const float* bias = key_bias != nullptr ? key_bias->data<float>() : nullptr;
    XS_CHECK(attrs.grouped == (groups != nullptr), "attention in groups needs the tokens' groups, and only it");
    XS_CHECK(groups == nullptr || (groups->dtype() == DType::I32 && groups->numel() == tokens && kv_len == tokens),
             "attention groups of ", groups == nullptr ? 0 : groups->numel(), " for ", tokens, " queries and ", kv_len,
             " keys");
    const int32_t* group = groups != nullptr ? groups->data<int32_t>() : nullptr;
    const bool relative = attrs.rel_extent > 0;
    XS_CHECK(relative == (rel != nullptr) && relative == (sink != nullptr) && (!relative || attrs.causal),
             "attention with a relative bias is causal and needs the bias and the sink, and only it");
    XS_CHECK(!relative ||
                 (rel->shape() == Dims{tokens, q_heads, attrs.rel_extent} && sink->shape() == Dims{tokens, q_heads}),
             "attention relative bias and sink do not fit ", tokens, " queries of ", q_heads, " heads");
    XS_CHECK(attrs.reaching == (reach != nullptr) && (reach == nullptr || attrs.causal),
             "attention reaching ahead is causal and needs each query's reach, and only it");
    XS_CHECK(reach == nullptr || (reach->dtype() == DType::I32 && reach->numel() == 2 * tokens), "attention reach of ",
             reach == nullptr ? 0 : reach->numel(), " values for ", tokens, " queries (two a query)");
    const int32_t* bounds = reach != nullptr ? reach->data<int32_t>() : nullptr;  // (back, ahead) a query
    for (int64_t t = 0; bounds != nullptr && t < tokens; ++t) {
        XS_CHECK(bounds[2 * t] >= 0 && bounds[2 * t + 1] >= 0 && t + bounds[2 * t + 1] < tokens, "attention reach (",
                 bounds[2 * t], ", ", bounds[2 * t + 1], ") of query ", t, " passes the ", tokens,
                 " keys of the step");
    }
    HostTensor out(DType::F32, q.shape());
    pool.parallel_for(tokens * q_heads, [&](int64_t item) {
        const int64_t t = item / q_heads;
        const int64_t h = item % q_heads;
        const int64_t pos = kv_len - tokens + t;
        int64_t first = attrs.sliding_window > 0 ? std::max<int64_t>(0, pos - attrs.sliding_window + 1) : 0;
        if (bounds != nullptr) first = std::max<int64_t>(0, std::min(first, pos - bounds[2 * t]));
        int64_t last = attrs.causal ? pos + (bounds != nullptr ? bounds[2 * t + 1] : 0) : kv_len - 1;
        if (attrs.sliding_window > 0 && !attrs.causal) last = std::min(last, pos + attrs.sliding_window - 1);
        if (attrs.anchored) {  // the step and the window before it, whichever the query
            first = std::max<int64_t>(0, kv_len - tokens - attrs.sliding_window);
            last = kv_len - 1;
        }
        if (attrs.block > 0) {  // the keys of the query's own block
            first = t / attrs.block * attrs.block;
            last = first + attrs.block - 1;
        }
        std::function<bool(int64_t)> visible;
        if (group != nullptr) {
            visible = [group, t](int64_t j) { return group[t] == 0 || group[j] == 0 || group[t] == group[j]; };
        }
        const int64_t offset = (t * q_heads + h) * head_dim;
        const int64_t row = t * q_heads + h;
        attend_one(q.data<float>() + offset, k_all, v_all, h / heads_per_kv, first, last, attrs, bias, visible,
                   relative ? rel->data<float>() + row * attrs.rel_extent : nullptr,
                   relative ? sink->data<float>() + row : nullptr, pos, out.data<float>() + offset);
    });
    return out;
}

HostTensor layer_norm(const HostTensor& x, const HostTensor* weight, const HostTensor* bias, float eps) {
    check_f32(x, "layer_norm x");
    const int64_t width = x.shape().back();
    const float* wp = weight != nullptr ? weight->data<float>() : nullptr;
    const float* bp = bias != nullptr ? bias->data<float>() : nullptr;
    HostTensor out(DType::F32, x.shape());
    for (int64_t r = 0; r < x.numel() / width; ++r) {
        const float* in = x.data<float>() + r * width;
        float* o = out.data<float>() + r * width;
        double mean = 0;
        for (int64_t i = 0; i < width; ++i)
            mean += in[i];
        mean /= static_cast<double>(width);
        double var = 0;
        for (int64_t i = 0; i < width; ++i)
            var += (in[i] - mean) * (in[i] - mean);
        const double inv = 1.0 / std::sqrt(var / static_cast<double>(width) + eps);
        for (int64_t i = 0; i < width; ++i) {
            double v = (in[i] - mean) * inv;
            if (wp != nullptr) v = v * wp[i] + bp[i];
            o[i] = static_cast<float>(v);
        }
    }
    return out;
}

HostTensor group_norm(const HostTensor& x, const HostTensor& weight, const HostTensor& bias, int num_groups, float eps) {
    check_f32(x, "group_norm x");
    check_f32(weight, "group_norm weight");
    check_f32(bias, "group_norm bias");
    XS_CHECK(x.rank() == 4 && num_groups >= 1 && x.dim(1) % num_groups == 0, "group_norm: invalid shape ",
             dims_to_string(x.shape()), " for groups=", num_groups);
    const int64_t n = x.dim(0), c = x.dim(1), spatial = x.dim(2) * x.dim(3);
    const int64_t c_per_g = c / num_groups;
    const int64_t group_elems = c_per_g * spatial;
    HostTensor out(DType::F32, x.shape());
    const float* xp = x.data<float>();
    const float* wp = weight.data<float>();
    const float* bp = bias.data<float>();
    float* op = out.data<float>();
    for (int64_t b = 0; b < n; ++b) {
        for (int64_t g = 0; g < num_groups; ++g) {
            const int64_t c0 = g * c_per_g;
            const float* gx = xp + (b * c + c0) * spatial;
            double mean = 0.0;
            for (int64_t i = 0; i < group_elems; ++i) mean += gx[i];
            mean /= static_cast<double>(group_elems);
            double var = 0.0;
            for (int64_t i = 0; i < group_elems; ++i) {
                const double d = gx[i] - mean;
                var += d * d;
            }
            const double inv = 1.0 / std::sqrt(var / static_cast<double>(group_elems) + eps);
            for (int64_t ci = 0; ci < c_per_g; ++ci) {
                const int64_t ch = c0 + ci;
                const double w = wp[ch], bv = bp[ch];
                const float* in = xp + (b * c + ch) * spatial;
                float* o = op + (b * c + ch) * spatial;
                for (int64_t s = 0; s < spatial; ++s) {
                    o[s] = static_cast<float>((in[s] - mean) * inv * w + bv);
                }
            }
        }
    }
    return out;
}

HostTensor concat(const std::vector<HostTensor>& parts, int axis) {
    Dims shape = parts[0].shape();
    shape[static_cast<size_t>(axis)] = 0;
    for (const HostTensor& p : parts)
        shape[static_cast<size_t>(axis)] += p.dim(static_cast<size_t>(axis));
    HostTensor out(parts[0].dtype(), shape);
    int64_t outer = 1;
    for (int d = 0; d < axis; ++d)
        outer *= shape[static_cast<size_t>(d)];
    const size_t esize = dtype_size(out.dtype());
    const int64_t out_row = out.numel() / outer;  // elements per outer index
    int64_t offset = 0;
    for (const HostTensor& p : parts) {
        const int64_t row = p.numel() / outer;
        for (int64_t o = 0; o < outer; ++o) {
            std::memcpy(static_cast<char*>(out.raw()) + static_cast<size_t>(o * out_row + offset) * esize,
                        static_cast<const char*>(p.raw()) + static_cast<size_t>(o * row) * esize,
                        static_cast<size_t>(row) * esize);
        }
        offset += row;
    }
    return out;
}

HostTensor div(const HostTensor& a, const HostTensor& b) {
    return map_binary(a, b, [](float x, float y) { return x / y; });
}

HostTensor softmax(const HostTensor& x) {
    check_f32(x, "softmax x");
    const int64_t width = x.shape().back();
    HostTensor out(DType::F32, x.shape());
    for (int64_t r = 0; r < x.numel() / width; ++r) {
        const float* in = x.data<float>() + r * width;
        float* o = out.data<float>() + r * width;
        double peak = in[0];
        for (int64_t i = 1; i < width; ++i)
            peak = std::max(peak, static_cast<double>(in[i]));
        double sum = 0;
        for (int64_t i = 0; i < width; ++i)
            sum += std::exp(static_cast<double>(in[i]) - peak);
        for (int64_t i = 0; i < width; ++i)
            o[i] = static_cast<float>(std::exp(static_cast<double>(in[i]) - peak) / sum);
    }
    return out;
}

std::pair<HostTensor, HostTensor> topk(const HostTensor& x, int64_t k) {
    check_f32(x, "topk x");
    const int64_t width = x.shape().back();
    XS_CHECK(k >= 1 && k <= width, "topk ", k, " of rows of ", width);
    Dims shape = x.shape();
    shape.back() = k;
    HostTensor values(DType::F32, shape);
    HostTensor indices(DType::I32, shape);
    std::vector<int32_t> order(static_cast<size_t>(width));
    for (int64_t r = 0; r < x.numel() / width; ++r) {
        const float* in = x.data<float>() + r * width;
        for (int64_t i = 0; i < width; ++i)
            order[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        std::partial_sort(order.begin(), order.begin() + k, order.end(),
                          [&](int32_t a, int32_t b) { return in[a] > in[b] || (in[a] == in[b] && a < b); });
        for (int64_t j = 0; j < k; ++j) {
            indices.data<int32_t>()[r * k + j] = order[static_cast<size_t>(j)];
            values.data<float>()[r * k + j] = in[order[static_cast<size_t>(j)]];
        }
    }
    return {std::move(values), std::move(indices)};
}

HostTensor sample(const HostTensor& logits, const HostTensor& draws) {
    check_f32(logits, "sample logits");
    check_f32(draws, "sample draws");
    XS_CHECK(logits.rank() == 2 && draws.shape() == (Dims{logits.dim(0), 4}), "sample of logits ",
             dims_to_string(logits.shape()), " with draws ", dims_to_string(draws.shape()));
    const int64_t rows = logits.dim(0);
    const auto n = static_cast<size_t>(logits.dim(1));
    HostTensor out(DType::I32, {rows});
    std::vector<int32_t> order(n);
    std::vector<double> weights;
    for (int64_t r = 0; r < rows; ++r) {
        const float* l = logits.data<float>() + r * static_cast<int64_t>(n);
        const float* d = draws.data<float>() + r * 4;
        const float u = d[0], temperature = d[1], top_p = d[3];
        const auto top_k = static_cast<int64_t>(d[2]);
        int32_t& token = out.data<int32_t>()[r];
        if (temperature <= 0.0f || top_k == 1) {
            token = static_cast<int32_t>(std::max_element(l, l + n) - l);
            continue;
        }
        // Sampler::distribution, then Sampler::draw.
        const size_t k = top_k > 0 ? std::min(n, static_cast<size_t>(top_k)) : n;
        std::iota(order.begin(), order.end(), 0);
        float largest = *std::max_element(l, l + n);
        weights.clear();
        double total = 0.0;
        const auto weight = [&](int32_t t) {
            return std::exp((static_cast<double>(l[t]) - largest) / static_cast<double>(temperature));
        };
        size_t kept_n = n;
        if (k == n && top_p >= 1.0f) {
            for (size_t t = 0; t < n; ++t) {
                weights.push_back(weight(static_cast<int32_t>(t)));
                total += weights.back();
            }
        } else {
            std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k), order.end(),
                              [&](int32_t a, int32_t b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
            largest = l[order[0]];
            double all = 0.0;
            for (size_t i = 0; i < k; ++i)
                all += weight(order[i]);
            for (size_t i = 0; i < k; ++i) {
                weights.push_back(weight(order[i]));
                total += weights.back();
                if (top_p < 1.0f && total / all >= top_p) break;
            }
            kept_n = weights.size();
        }
        double left = static_cast<double>(u) * total;
        size_t last = 0;
        token = order[0];
        for (size_t i = 0; i < kept_n; ++i) {
            if (weights[i] <= 0.0) continue;
            if (left < weights[i]) {
                last = i;
                break;
            }
            left -= weights[i];
            last = i;
        }
        token = order[last];
    }
    return out;
}

std::vector<HostTensor> candidates(const HostTensor& logits, const HostTensor& draws, int64_t k) {
    check_f32(logits, "candidates logits");
    check_f32(draws, "candidates draws");
    XS_CHECK(logits.rank() == 2 && draws.shape() == (Dims{logits.dim(0), 4}) && k >= 1 && k <= logits.dim(1),
             "candidates ", k, " of logits ", dims_to_string(logits.shape()), " with draws ",
             dims_to_string(draws.shape()));
    const int64_t rows = logits.dim(0), n = logits.dim(1);
    auto [values, indices] = topk(logits, k);
    HostTensor sums(DType::F32, {rows, 6});
    HostTensor drawn(DType::I32, {rows});
    const auto pair = [](double v, float* out) {
        out[0] = static_cast<float>(v);
        out[1] = static_cast<float>(v - static_cast<double>(out[0]));
    };
    for (int64_t r = 0; r < rows; ++r) {
        const float* l = logits.data<float>() + r * n;
        const float* d = draws.data<float>() + r * 4;
        float* out = sums.data<float>() + r * 6;
        const double u = static_cast<double>(d[0]) + static_cast<double>(d[1]);
        const auto temperature = static_cast<double>(d[2]);
        const auto x = static_cast<int64_t>(d[3]);
        XS_CHECK(x >= -1 && x < n, "candidates: row ", r, "'s draw excludes token ", x, " of ", n);
        const double m = *std::max_element(l, l + n);
        double s = 0.0, st = 0.0;
        for (int64_t i = 0; i < n; ++i)
            s += std::exp(static_cast<double>(l[i]) - m);
        const auto weight = [&](int64_t i) { return std::exp((static_cast<double>(l[i]) - m) / temperature); };
        if (temperature > 0.0) {
            for (int64_t i = 0; i < n; ++i)
                st += weight(i);
        }
        pair(s, out);
        pair(st, out + 2);
        out[4] = x >= 0 ? l[x] : 0.0f;
        out[5] = 0.0f;
        int32_t& token = drawn.data<int32_t>()[r];
        token = -1;
        if (d[0] < 0.0f || temperature <= 0.0) continue;
        // Sampler::draw over the row in index order without x: the first token whose weight the draw falls within.
        double left = u * (st - (x >= 0 ? weight(x) : 0.0));
        for (int64_t i = 0; i < n; ++i) {
            const double w = i == x ? 0.0 : weight(i);
            if (w <= 0.0) continue;
            token = static_cast<int32_t>(i);
            if (left < w) break;
            left -= w;
        }
        out[5] = token >= 0 ? l[token] : 0.0f;
    }
    std::vector<HostTensor> out;
    out.push_back(std::move(values));
    out.push_back(std::move(indices));
    out.push_back(std::move(sums));
    out.push_back(std::move(drawn));
    return out;
}

HostTensor reduce_sum(const HostTensor& x, int axis) {
    check_f32(x, "reduce_sum x");
    const int64_t dim = x.dim(static_cast<size_t>(axis));
    int64_t outer = 1;
    for (int i = 0; i < axis; ++i)
        outer *= x.dim(static_cast<size_t>(i));
    const int64_t inner = x.numel() / (outer * dim);
    Dims shape = x.shape();
    shape.erase(shape.begin() + axis);
    HostTensor out(DType::F32, shape);
    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t i = 0; i < inner; ++i) {
            double sum = 0;
            for (int64_t d = 0; d < dim; ++d)
                sum += x.data<float>()[(o * dim + d) * inner + i];
            out.data<float>()[o * inner + i] = static_cast<float>(sum);
        }
    }
    return out;
}

HostTensor expert_matmul(ThreadPool& pool, const HostTensor& x, const HostTensor& w, const HostTensor& idx) {
    check_f32(x, "expert_matmul x");
    check_f32(w, "expert_matmul w");
    const int64_t tokens = idx.dim(0);
    const int64_t slots = idx.dim(1);
    const int64_t experts = w.dim(0);
    const int64_t n = w.dim(1);
    const int64_t k = w.dim(2);
    const bool per_slot = x.rank() == 3;
    HostTensor out(DType::F32, {tokens, slots, n});
    pool.parallel_for(tokens * slots, [&](int64_t item) {
        const int64_t t = item / slots;
        const int64_t e = int_at(idx, item);
        XS_CHECK(e >= 0 && e < experts, "expert_matmul: expert ", e, " at token ", t, " is outside [0, ", experts, ")");
        const float* row = x.data<float>() + (per_slot ? item : t) * k;
        for (int64_t c = 0; c < n; ++c)
            out.data<float>()[item * n + c] = static_cast<float>(dot(row, w.data<float>() + (e * n + c) * k, k));
    });
    return out;
}

HostTensor prev_row(const HostTensor& x) {
    check_f32(x, "prev_row x");
    HostTensor out(DType::F32, x.shape());
    const int64_t rows = x.dim(0);
    const int64_t row = rows > 0 ? x.numel() / rows : 0;
    if (rows > 1) std::copy_n(x.data<float>(), (rows - 1) * row, out.data<float>() + row);
    return out;
}

HostTensor sign_matmul(ThreadPool& pool, const HostTensor& x, const HostTensor& signs, const HostTensor& scales) {
    check_f32(x, "sign_matmul x");
    check_f32(scales, "sign_matmul scales");
    XS_CHECK(signs.dtype() == DType::I32, "sign_matmul signs are ", dtype_name(signs.dtype()), ", expected i32");
    const int64_t n = signs.dim(0);
    const int64_t words = signs.dim(1);
    const int64_t k = words * 32;
    const int64_t rows = x.numel() / k;
    Dims shape = x.shape();
    shape.back() = n;
    HostTensor out(DType::F32, shape);
    pool.parallel_for(rows * n, [&](int64_t item) {
        const float* xr = x.data<float>() + (item / n) * k;
        const auto* bits = reinterpret_cast<const uint32_t*>(signs.data<int32_t>()) + (item % n) * words;
        double acc = 0;
        for (int64_t c = 0; c < k; ++c)
            acc += (bits[c / 32] >> (c % 32)) & 1u ? xr[c] : -xr[c];
        out.data<float>()[item] = static_cast<float>(acc * scales.data<float>()[item % n]);
    });
    return out;
}

std::vector<HostTensor> mhc_route(const HostTensor& z, const HostTensor* bias, int64_t streams, int iterations) {
    check_f32(z, "mhc_route z");
    if (bias != nullptr) check_f32(*bias, "mhc_route bias");
    const int64_t s = streams, width = 2 * s + s * s;
    const int64_t rows = z.numel() / width;
    Dims lead(z.shape().begin(), z.shape().end() - 1);
    Dims maps = lead, mixes = lead;
    maps.push_back(s);
    mixes.push_back(s);
    mixes.push_back(s);
    HostTensor pre(DType::F32, maps), post(DType::F32, maps), mix(DType::F32, mixes);
    std::vector<double> v(static_cast<size_t>(width));
    const auto logsumexp = [&](int64_t first, int64_t stride) {
        double peak = v[static_cast<size_t>(first)];
        for (int64_t i = 1; i < s; ++i)
            peak = std::max(peak, v[static_cast<size_t>(first + i * stride)]);
        double sum = 0;
        for (int64_t i = 0; i < s; ++i)
            sum += std::exp(v[static_cast<size_t>(first + i * stride)] - peak);
        return peak + std::log(sum);
    };
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t i = 0; i < width; ++i)
            v[static_cast<size_t>(i)] = static_cast<double>(z.data<float>()[r * width + i]) +
                                         (bias != nullptr ? bias->data<float>()[i] : 0.0f);
        for (int64_t i = 0; i < s; ++i) {
            pre.data<float>()[r * s + i] = static_cast<float>(1.0 / (1.0 + std::exp(-v[static_cast<size_t>(i)])));
            post.data<float>()[r * s + i] = static_cast<float>(2.0 / (1.0 + std::exp(-v[static_cast<size_t>(s + i)])));
        }
        for (int it = 0; it < iterations; ++it) {
            for (int64_t row = 0; row < s; ++row) {
                const double l = logsumexp(2 * s + row * s, 1);
                for (int64_t c = 0; c < s; ++c)
                    v[static_cast<size_t>(2 * s + row * s + c)] -= l;
            }
            for (int64_t c = 0; c < s; ++c) {
                const double l = logsumexp(2 * s + c, s);
                for (int64_t row = 0; row < s; ++row)
                    v[static_cast<size_t>(2 * s + row * s + c)] -= l;
            }
        }
        for (int64_t i = 0; i < s * s; ++i)
            mix.data<float>()[r * s * s + i] = static_cast<float>(std::exp(v[static_cast<size_t>(2 * s + i)]));
    }
    std::vector<HostTensor> out;
    out.push_back(std::move(pre));
    out.push_back(std::move(post));
    out.push_back(std::move(mix));
    return out;
}

HostTensor conv2d(ThreadPool& pool, const HostTensor& x, const HostTensor& w, const HostTensor* bias,
                  const graph::Conv2dAttrs& a) {
    check_f32(x, "conv2d x");
    check_f32(w, "conv2d w");
    if (bias != nullptr) check_f32(*bias, "conv2d bias");
    const int64_t n = x.dim(0), c = x.dim(1), u_ = a.upsample, xh = x.dim(2), xw = x.dim(3);
    const int64_t h = xh * u_, wd = xw * u_;  // the upsampled input's (graph.h Conv2d)
    const int64_t o = w.dim(0), cg = w.dim(1), kh = w.dim(2), kw = w.dim(3);
    const int64_t og = o / a.groups;
    const int64_t ho = (h + a.pad_top + a.pad_bottom - a.dilation_h * (kh - 1) - 1) / a.stride_h + 1;
    const int64_t wo = (wd + a.pad_left + a.pad_right - a.dilation_w * (kw - 1) - 1) / a.stride_w + 1;
    HostTensor out(DType::F32, {n, o, ho, wo});
    const float* xp = x.data<float>();
    const float* wp = w.data<float>();
    pool.parallel_for(n * o, [&](int64_t item) {
        const int64_t b = item / o, oc = item % o, g = oc / og;
        for (int64_t i = 0; i < ho; ++i) {
            for (int64_t j = 0; j < wo; ++j) {
                double acc = bias != nullptr ? bias->data<float>()[oc] : 0.0;
                for (int64_t ci = 0; ci < cg; ++ci) {
                    const int64_t ch = g * cg + ci;
                    for (int64_t u = 0; u < kh; ++u) {
                        const int64_t y = i * a.stride_h + u * a.dilation_h - a.pad_top;
                        if (y < 0 || y >= h) continue;
                        for (int64_t v = 0; v < kw; ++v) {
                            const int64_t z = j * a.stride_w + v * a.dilation_w - a.pad_left;
                            if (z < 0 || z >= wd) continue;
                            acc += static_cast<double>(wp[((oc * cg + ci) * kh + u) * kw + v]) *
                                   xp[((b * c + ch) * xh + y / u_) * xw + z / u_];
                        }
                    }
                }
                out.data<float>()[((b * o + oc) * ho + i) * wo + j] = static_cast<float>(acc);
            }
        }
    });
    return out;
}

HostTensor gated_stream_read(const HostTensor& u, const HostTensor& x, const graph::GatedStreamAttrs& a) {
    check_f32(u, "gated_stream_read u");
    check_f32(x, "gated_stream_read x");
    XS_CHECK(x.rank() >= 2 && u.shape() == x.shape(), "gated_stream_read: u ", dims_to_string(u.shape()), " and x ",
             dims_to_string(x.shape()));
    const int64_t streams = x.dim(x.rank() - 2), width = x.dim(x.rank() - 1), rows = x.numel() / (streams * width);
    Dims out_shape(x.shape().begin(), x.shape().end() - 2);
    out_shape.push_back(width);
    HostTensor out(DType::F32, out_shape);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t d = 0; d < width; ++d) {
            double sum = 0;
            for (int64_t s = 0; s < streams; ++s) {
                const int64_t at = (r * streams + s) * width + d;
                sum += x.data<float>()[at] / (1.0 + std::exp(-static_cast<double>(u.data<float>()[at])));
            }
            out.data<float>()[r * width + d] = static_cast<float>(sum * a.scale);
        }
    }
    return out;
}

HostTensor gated_stream_write(const HostTensor& r, const HostTensor& v, const HostTensor& y,
                              const graph::GatedStreamAttrs& a) {
    for (const HostTensor* t : {&r, &v, &y}) check_f32(*t, "gated_stream_write");
    const int64_t streams = r.dim(r.rank() - 2), width = r.dim(r.rank() - 1), rows = r.numel() / (streams * width);
    XS_CHECK(v.numel() == rows * streams && y.numel() == rows * width, "gated_stream_write: r ",
             dims_to_string(r.shape()), ", v ", dims_to_string(v.shape()), ", y ", dims_to_string(y.shape()));
    HostTensor out(DType::F32, r.shape());
    for (int64_t t = 0; t < rows; ++t) {
        for (int64_t s = 0; s < streams; ++s) {
            const double z = static_cast<double>(a.scale) * v.data<float>()[t * streams + s];
            const double gate = a.gain / (1.0 + std::exp(-z));
            for (int64_t d = 0; d < width; ++d) {
                const int64_t at = (t * streams + s) * width + d;
                out.data<float>()[at] = static_cast<float>(r.data<float>()[at] + gate * y.data<float>()[t * width + d]);
            }
        }
    }
    return out;
}

HostTensor stream_mix(const HostTensor& m, const HostTensor& x, const HostTensor* a, const HostTensor* y) {
    check_f32(m, "stream_mix m");
    check_f32(x, "stream_mix x");
    const bool outer = a != nullptr;
    if (outer) {
        check_f32(*a, "stream_mix a");
        check_f32(*y, "stream_mix y");
    }
    const int64_t p = m.shape()[m.rank() - 2];
    const int64_t s = m.shape().back();
    const int64_t d = x.shape().back();
    const int64_t lead = m.numel() / (p * s);
    Dims shape = m.shape();
    shape.back() = d;
    HostTensor out(DType::F32, shape);
    for (int64_t t = 0; t < lead; ++t) {
        for (int64_t i = 0; i < p; ++i) {
            for (int64_t c = 0; c < d; ++c) {
                const float* mr = m.data<float>() + (t * p + i) * s;
                double acc = outer ? static_cast<double>(a->data<float>()[t * p + i]) * y->data<float>()[t * d + c] : 0;
                for (int64_t j = 0; j < s; ++j)
                    acc += static_cast<double>(mr[j]) * x.data<float>()[(t * s + j) * d + c];
                out.data<float>()[(t * p + i) * d + c] = static_cast<float>(acc);
            }
        }
    }
    return out;
}

HostTensor bilstm(ThreadPool& pool, const HostTensor& x, const HostTensor& w_ih, const HostTensor& w_hh,
                  const HostTensor& b_ih, const HostTensor& b_hh, const HostTensor& w_ih_r, const HostTensor& w_hh_r,
                  const HostTensor& b_ih_r, const HostTensor& b_hh_r) {
    check_f32(x, "bilstm x");
    const int64_t T = x.dim(0);
    const int64_t H = w_hh.dim(1);
    const int64_t H4 = 4 * H;
    HostTensor out(DType::F32, {T, 2 * H});
    float* po = out.data<float>();

    auto run_dir = [&](bool rev, const HostTensor& wih, const HostTensor& whh, const HostTensor& bih,
                       const HostTensor& bhh) {
        const HostTensor ih_all = matmul(pool, x, wih);  // [T, 4H]
        const float* p_ih = ih_all.data<float>();
        const float* p_whh = whh.data<float>();
        const float* p_bih = bih.data<float>();
        const float* p_bhh = bhh.data<float>();
        std::vector<float> h(static_cast<size_t>(H), 0.0f);
        std::vector<double> c(static_cast<size_t>(H), 0.0);
        std::vector<double> gates(static_cast<size_t>(H4), 0.0);
        const auto sig = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
        for (int64_t step = 0; step < T; ++step) {
            const int64_t t = rev ? (T - 1 - step) : step;
            const float* ih_t = p_ih + t * H4;
            for (int64_t g = 0; g < H4; ++g) {
                gates[static_cast<size_t>(g)] =
                    static_cast<double>(ih_t[g]) + p_bih[g] + p_bhh[g] + dot(h.data(), p_whh + g * H, H);
            }
            float* out_t = po + t * (2 * H) + (rev ? H : 0);
            for (int64_t j = 0; j < H; ++j) {
                const double ig = sig(gates[static_cast<size_t>(j)]);
                const double fg = sig(gates[static_cast<size_t>(H + j)]);
                const double gg = std::tanh(gates[static_cast<size_t>(2 * H + j)]);
                const double og = sig(gates[static_cast<size_t>(3 * H + j)]);
                c[static_cast<size_t>(j)] = fg * c[static_cast<size_t>(j)] + ig * gg;
                h[static_cast<size_t>(j)] = static_cast<float>(og * std::tanh(c[static_cast<size_t>(j)]));
                out_t[j] = h[static_cast<size_t>(j)];
            }
        }
    };
    run_dir(false, w_ih, w_hh, b_ih, b_hh);
    run_dir(true, w_ih_r, w_hh_r, b_ih_r, b_hh_r);
    return out;
}

}  // namespace xs::cpu_ref
