#include "backend/sycl/encoder/sycl_conv.h"

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <oneapi/mkl/blas.hpp>

#include "backend/sycl/core/sycl_onemkl.h"
#include "util/error.h"

namespace xs::sycl_be {

namespace {

namespace blas = oneapi::mkl::blas::row_major;
namespace syclex = sycl::ext::oneapi::experimental;
using oneapi::mkl::transpose;

// col [rows, CG * KH * KW] for output rows first.. (row (n, i, j) of N * HO * WO): group g's patch under output (i, j),
// zeros where the kernel reaches into the padding. Indices within a row and a patch are 32-bit (64-bit division is
// emulated on the device).
template <typename T>
void unfold(sycl::queue& q, const float* x, T* col, const Conv2dShape& s, int64_t g, int64_t first, int64_t rows) {
    const graph::Conv2dAttrs a = s.attrs;
    const auto i32 = [](int64_t v) { return static_cast<int32_t>(v); };
    const int32_t cg = i32(s.c / a.groups), khw = i32(s.kh * s.kw), kw = i32(s.kw), wo = i32(s.wo);
    const int32_t positions = i32(s.ho * s.wo), up = i32(a.upsample), xh = i32(s.h), xw = i32(s.w);
    const int32_t h = xh * up, w = xw * up;  // the upsampled input's (graph.h Conv2d)
    const int32_t sh = i32(a.stride_h), sw = i32(a.stride_w), dh = i32(a.dilation_h), dw = i32(a.dilation_w);
    const int32_t pt = i32(a.pad_top), pl = i32(a.pad_left);
    const int64_t c = s.c, k = int64_t{cg} * khw, channel0 = g * cg;
    const auto first32 = static_cast<int32_t>(first);
    const sycl::range<2> range(static_cast<size_t>(rows), static_cast<size_t>(k));
    syclex::parallel_for(q, range, [=](sycl::id<2> id) {
        const auto local = static_cast<int32_t>(id[0]), col_k = static_cast<int32_t>(id[1]);
        const int32_t row = first32 + local;
        const int32_t b = row / positions, p = row - b * positions, i = p / wo, j = p - i * wo;
        const int32_t ci = col_k / khw, uv = col_k - ci * khw, u = uv / kw, v = uv - u * kw;
        const int32_t y = i * sh + u * dh - pt, z = j * sw + v * dw - pl;
        const bool inside = y >= 0 && y < h && z >= 0 && z < w;
        const float value = inside ? x[((b * c + channel0 + ci) * xh + y / up) * xw + z / up] : 0.0f;
        col[static_cast<int64_t>(local) * k + col_k] = static_cast<T>(value);
    });
}

// Channel-first 1D unfold (N=1, H=1, groups=1, upsample=1): col_cf [C * KW, cur] from x [C, W].
// Adjacent work-items vary along id[1] (output position), so both reads from x[ci, z] and writes to col_cf[k, j]
// are fully coalesced, and oneMKL GEMM w [O, K] @ col_cf [K, cur] writes directly into out [O, WO] with zero transpose.
template <typename T>
void unfold_1d_cf(sycl::queue& q, const float* x, T* col, int64_t c, int64_t w_in, int64_t kw, int64_t sw, int64_t dw,
                  int64_t pl, int64_t r0, int64_t cur, int64_t ld) {
    const auto w32 = static_cast<int32_t>(w_in);
    const auto sw32 = static_cast<int32_t>(sw), dw32 = static_cast<int32_t>(dw), pl32 = static_cast<int32_t>(pl);
    const auto r0_32 = static_cast<int32_t>(r0), cur32 = static_cast<int32_t>(cur);
    syclex::parallel_for(
        q, sycl::range<3>(static_cast<size_t>(c), static_cast<size_t>(kw), static_cast<size_t>(ld)),
        [=](sycl::id<3> id) {
            const auto ci = static_cast<int64_t>(id[0]);
            const auto v = static_cast<int32_t>(id[1]);
            const auto local = static_cast<int32_t>(id[2]);
            float val = 0.0f;
            if (local < cur32) {
                const int32_t z = (r0_32 + local) * sw32 + v * dw32 - pl32;
                if (z >= 0 && z < w32) val = x[ci * w_in + z];
            }
            col[(ci * kw + v) * ld + local] = static_cast<T>(val);
        });
}

void add_bias_1d(sycl::queue& q, float* out, const float* bias, int64_t o, int64_t wo) {
    syclex::parallel_for(q, sycl::range<2>(static_cast<size_t>(o), static_cast<size_t>(wo)), [=](sycl::id<2> id) {
        const auto oc = static_cast<int64_t>(id[0]);
        const auto j = static_cast<int64_t>(id[1]);
        out[oc * wo + j] += bias[oc];
    });
}

void copy_padded_1d(sycl::queue& q, const float* src, const float* bias, float* out, int64_t o, int64_t wo, int64_t r0,
                    int64_t cur, int64_t ld) {
    syclex::parallel_for(q, sycl::range<2>(static_cast<size_t>(o), static_cast<size_t>(cur)), [=](sycl::id<2> id) {
        const auto oc = static_cast<int64_t>(id[0]);
        const auto j = static_cast<int64_t>(id[1]);
        out[oc * wo + r0 + j] = src[oc * ld + j] + (bias != nullptr ? bias[oc] : 0.0f);
    });
}

}  // namespace

template <typename W>
void conv2d(sycl::queue& q, Scratch& scratch, const float* x, const W* w, const float* bias, float* out,
            const Conv2dShape& s, int64_t band_bytes) {
    using T = std::conditional_t<std::is_same_v<W, half>, half, float>;
    const int64_t groups = s.attrs.groups, cg = s.c / groups, og = s.o / groups;
    const int64_t k = cg * s.kh * s.kw, positions = s.ho * s.wo, rows = s.n * positions;
    XS_CHECK(rows < INT32_MAX && k < INT32_MAX, "sycl conv2d: ", rows, " output positions of ", k,
             " values each is past the 32-bit indices it computes with");

    // Depthwise fast path (groups == C, e.g. AdainResBlk1d.pool, ConvNeXt dwconv): one launch instead of C GEMMs.
    if (groups == s.c && cg == 1) {
        const graph::Conv2dAttrs a = s.attrs;
        const int64_t o = s.o, c = s.c, xh = s.h, xw = s.w, wo = s.wo, kh = s.kh, kw = s.kw;
        const int64_t h = xh * a.upsample, w_in = xw * a.upsample;
        const int64_t total = s.n * o * positions;
        syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> id) {
            const auto idx = static_cast<int64_t>(id[0]);
            const int64_t p = idx % positions;
            const int64_t tmp = idx / positions;
            const int64_t oc = tmp % o;
            const int64_t b = tmp / o;
            const int64_t ic = oc / og;
            const int64_t i = p / wo, j = p - i * wo;
            const float* xin = x + (b * c + ic) * xh * xw;
            const W* win = w + oc * kh * kw;
            float acc = bias != nullptr ? bias[oc] : 0.0f;
            for (int64_t u = 0; u < kh; ++u) {
                const int64_t y = i * a.stride_h + u * a.dilation_h - a.pad_top;
                if (y < 0 || y >= h) continue;
                const int64_t yr = (y / a.upsample) * xw;
                for (int64_t v = 0; v < kw; ++v) {
                    const int64_t z = j * a.stride_w + v * a.dilation_w - a.pad_left;
                    if (z < 0 || z >= w_in) continue;
                    acc += xin[yr + z / a.upsample] * static_cast<float>(win[u * kw + v]);
                }
            }
            out[idx] = acc;
        });
        return;
    }

    // Channel-first 1D conv fast path (N=1, H=1, HO=1, KH=1, groups=1, upsample=1):
    // coalesced unfold into [K, ld] (ld padded to 16 so oneMKL XMX/DPAS kernels always fire, even for odd wo like
    // 120*F + 1) + oneMKL GEMM directly into out [O, WO] (or padded scratch + coalesced copy+bias when wo % 16 != 0).
    if (s.n == 1 && s.h == 1 && s.ho == 1 && s.kh == 1 && groups == 1 && s.attrs.upsample == 1) {
        const graph::Conv2dAttrs a = s.attrs;
        const int64_t o = s.o, c = s.c, w_in = s.w, wo = s.wo, kw = s.kw;
        const bool wo_aligned = (wo % 16 == 0);
        const bool is_1x1 = kw == 1 && a.stride_w == 1 && a.pad_left == 0 && a.pad_right == 0 && wo == w_in;
        if (is_1x1 && wo_aligned && (std::is_same_v<W, float> || static_cast<int64_t>(c * w_in * sizeof(T)) <= band_bytes)) {
            if constexpr (std::is_same_v<W, half>) {
                auto* xh = static_cast<half*>(scratch.get(static_cast<size_t>(c * w_in) * sizeof(half)));
                to_half(q, x, xh, c * w_in);
                ordered(q, [&](const std::vector<sycl::event>& deps) {
                    return blas::gemm(q, transpose::nontrans, transpose::nontrans, o, wo, c, 1.0f, w, c, xh, wo, 0.0f,
                                      out, wo, deps);
                });
            } else {
                ordered(q, [&](const std::vector<sycl::event>& deps) {
                    return blas::gemm(q, transpose::nontrans, transpose::nontrans, o, wo, c, 1.0f, w, c, x, wo, 0.0f,
                                      out, wo, deps);
                });
            }
            if (bias != nullptr) add_bias_1d(q, out, bias, o, wo);
            return;
        }
        const auto per_pos = static_cast<int64_t>(k * sizeof(T) + (wo_aligned ? 0 : o * sizeof(float)));
        const int64_t eff_band_bytes = std::min<int64_t>(band_bytes, int64_t{16} << 20);
        const int64_t band_raw = std::clamp<int64_t>(eff_band_bytes / std::max<int64_t>(1, per_pos), 1, wo);
        const int64_t band = (band_raw >= wo || band_raw < 16) ? band_raw : (band_raw & ~int64_t{15});
        const int64_t ld_max = (band + 15) & ~int64_t{15};
        const size_t col_bytes = align_up(static_cast<size_t>(ld_max * k) * sizeof(T));
        const size_t tmp_bytes = wo_aligned ? 0 : align_up(static_cast<size_t>(ld_max * o) * sizeof(float));
        char* base = static_cast<char*>(scratch.get(col_bytes + tmp_bytes));
        T* col = reinterpret_cast<T*>(base);
        float* tmp = wo_aligned ? nullptr : reinterpret_cast<float*>(base + col_bytes);
        for (int64_t r0 = 0; r0 < wo; r0 += band) {
            const int64_t cur = std::min(band, wo - r0);
            const int64_t ld = (cur + 15) & ~int64_t{15};
            unfold_1d_cf<T>(q, x, col, c, w_in, kw, a.stride_w, a.dilation_w, a.pad_left, r0, cur, ld);
            if (wo_aligned && ld == cur) {
                ordered(q, [&](const std::vector<sycl::event>& deps) {
                    return blas::gemm(q, transpose::nontrans, transpose::nontrans, o, cur, k, 1.0f, w, k, col, ld,
                                      0.0f, out + r0, wo, deps);
                });
            } else {
                ordered(q, [&](const std::vector<sycl::event>& deps) {
                    return blas::gemm(q, transpose::nontrans, transpose::nontrans, o, ld, k, 1.0f, w, k, col, ld,
                                      0.0f, tmp, ld, deps);
                });
                copy_padded_1d(q, tmp, bias, out, o, wo, r0, cur, ld);
            }
        }
        if (wo_aligned && bias != nullptr) add_bias_1d(q, out, bias, o, wo);
        return;
    }

    const auto per_row = static_cast<int64_t>(k * sizeof(T) + og * sizeof(float));
    const int64_t band = std::clamp<int64_t>(band_bytes / per_row, 1, rows);
    const size_t col_bytes = align_up(static_cast<size_t>(band * k) * sizeof(T));
    char* base = static_cast<char*>(scratch.get(col_bytes + static_cast<size_t>(band * og) * sizeof(float)));
    T* col = reinterpret_cast<T*>(base);
    float* gemm = reinterpret_cast<float*>(base + col_bytes);  // [band, OG]
    for (int64_t g = 0; g < groups; ++g) {
        for (int64_t r0 = 0; r0 < rows; r0 += band) {
            const int64_t cur = std::min(band, rows - r0);
            unfold(q, x, col, s, g, r0, cur);
            if constexpr (std::is_same_v<W, half>) {
                matmul_half_x(q, col, w + g * og * k, gemm, cur, og, k);
            } else {
                matmul(q, scratch, col, w + g * og * k, gemm, cur, og, k);
            }
            const int64_t o = s.o;
            const sycl::range<2> range(static_cast<size_t>(og), static_cast<size_t>(cur));
            syclex::parallel_for(q, range, [=](sycl::id<2> id) {
                const auto oc = static_cast<int64_t>(id[0]), local = static_cast<int64_t>(id[1]);
                const int64_t row = r0 + local, b = row / positions, p = row - b * positions;
                const int64_t channel = g * og + oc;
                out[(b * o + channel) * positions + p] =
                    gemm[local * og + oc] + (bias != nullptr ? bias[channel] : 0.0f);
            });
        }
    }
}

template void conv2d<half>(sycl::queue&, Scratch&, const float*, const half*, const float*, float*, const Conv2dShape&,
                           int64_t);
template void conv2d<float>(sycl::queue&, Scratch&, const float*, const float*, const float*, float*,
                            const Conv2dShape&, int64_t);

}  // namespace xs::sycl_be
