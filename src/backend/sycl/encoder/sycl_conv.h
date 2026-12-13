#pragma once

// Conv2d of the SYCL backend (graph.h): each group's input unfolded into rows of patches, a GEMM, then the result
// laid out NCHW with the bias added; a band of output rows at a time, so the patches and the GEMM's rows of one band
// take at most `band_bytes` of scratch (a VAE's convolutions at a megapixel image's resolution unfold gigabytes).

#include <cstdint>

#include "backend/sycl/gemm/sycl_matmul.h"
#include "graph/graph.h"

namespace xs::sycl_be {

struct Conv2dShape {
    int64_t n = 0, c = 0, h = 0, w = 0;  // input (before attrs.upsample)
    int64_t o = 0, kh = 0, kw = 0;       // weight [O, C / groups, KH, KW]
    int64_t ho = 0, wo = 0;              // output
    graph::Conv2dAttrs attrs;
};

inline constexpr int64_t kConvBandBytes = int64_t{256} << 20;

// A 3x3 convolution with padding 1, or a 1x1, stride 1, batch 1, on the matrix engines (sycl_conv_xmx.cpp): x [C,
// H, W] f32 (with `up2`, [C, H / 2, W / 2] read as its nearest 2x upsampling), out [O, H, W] f32, bias [O] or null,
// the weights [O, C, k, k] f16 packed once by conv_xmx_pack. Covers C a multiple of 16, W a multiple of 16.
bool conv_xmx_fits(int64_t c, int64_t h, int64_t w, int64_t o, int kernel, bool up2);
size_t conv_xmx_packed_bytes(int64_t o, int64_t c, int kernel);
void conv_xmx_pack(sycl::queue& q, const half* w, void* packed, int64_t o, int64_t c, int kernel);
void conv_xmx(sycl::queue& q, const float* x, const void* packed, const float* bias, float* out, int64_t c, int64_t h,
              int64_t w, int64_t o, int kernel, bool up2);

// Direct implicit-GEMM 1D convolution on the matrix engines (sycl_conv1d_xmx.cpp): N=1, H=1, stride 1, groups 1,
// same-length (pad_left + pad_right == dilation * (kw - 1) <= 128), C and O multiples of 16, any L (even or odd).
bool conv1d_xmx_fits(int64_t c, int64_t o, int kw, int dilation, int pad_left, int pad_right);
size_t conv1d_xmx_packed_bytes(int64_t o, int64_t c, int kw);
void conv1d_xmx_pack(sycl::queue& q, const half* w, void* packed, int64_t o, int64_t c, int kw);
void conv1d_xmx(sycl::queue& q, const float* x, const void* packed, const float* bias, float* out, int64_t c, int64_t l,
                int64_t o, int kw, int dilation, int pad_left, int pad_right);

// out [N, O, HO, WO] from x [N, C, H, W]; w in f16 or f32, bias [O] or null.
template <typename W>
void conv2d(sycl::queue& q, Scratch& scratch, const float* x, const W* w, const float* bias, float* out,
            const Conv2dShape& s, int64_t band_bytes = kConvBandBytes);

}  // namespace xs::sycl_be
