#pragma once

// What every kernel family of the SYCL backend shares: f16, a device-quantized weight and how its codes read; and
// the ops of no family: elementwise ops a launch each, the sum over an axis, and data movement (slices, transposes,
// concat, copies, conversion to f16, a buffer's rows).

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include "util/error.h"

namespace xs::sycl_be {

using half = sycl::half;

inline constexpr int kMaxRank = 6;

// A quantized weight [N, K] on the device (pack formats, tensor.h QuantParams): Q8 codes int8 [N, K]; Q4 codes
// [N, K / 2] with the even column in the low nibble; f16 scales and (Q4) biases [N, K / group]; group >= 32.
// A Q4 weight without biases is symmetric: its codes are read around 8, value = scale * (code - 8) (QuantCode).
// Or, with `block` set, a weight in a GGUF block format (sycl_block_kernels.h) and none of the other fields: the
// GEMV, dequantize and gather_quant read it through the block kernels, and no other kernel takes it.
struct BlockWeight;
struct QuantWeight {
    bool q4 = true;
    const uint8_t* codes = nullptr;
    const half* scales = nullptr;
    const half* biases = nullptr;
    const float* input_scales = nullptr;  // AWQ: [K], multiplies column k of the dequantized weight; or null
    int64_t group = 0;
    const BlockWeight* block = nullptr;  // on the host; kernels never follow it
};
// How a weight's codes become values: what the kernels' compile-time variants differ by.
enum class QuantCode {
    Q8,     // scale * code
    Q4,     // scale * code + bias
    Q4Sym,  // scale * (code - 8): no biases to read
};
constexpr bool quant_nibbles(QuantCode c) { return c != QuantCode::Q8; }
inline QuantCode quant_code(const QuantWeight& w) {
    return !w.q4 ? QuantCode::Q8 : w.biases != nullptr ? QuantCode::Q4 : QuantCode::Q4Sym;
}
// Calls f.template operator()<QC, AWQ>() for w's codes and whether it carries AWQ input scales (the kernels'
// compile-time variants). No symmetric weight carries them, so that variant is not compiled.
template <typename F>
void quant_dispatch(const QuantWeight& w, F&& f) {
    const bool awq = w.input_scales != nullptr;
    switch (quant_code(w)) {
        case QuantCode::Q8:
            return awq ? f.template operator()<QuantCode::Q8, true>() : f.template operator()<QuantCode::Q8, false>();
        case QuantCode::Q4:
            return awq ? f.template operator()<QuantCode::Q4, true>() : f.template operator()<QuantCode::Q4, false>();
        case QuantCode::Q4Sym:
            XS_CHECK(!awq, "sycl: a symmetric q4 weight with AWQ input scales");
            return f.template operator()<QuantCode::Q4Sym, false>();
    }
}

enum class UnaryOp : uint8_t { Scale, Tanh, GeluTanh, Softcap, Sigmoid, Silu, Softplus, LeakyRelu, Clamp, Gelu, SignedSqrt };
// y = op(x); `a` is the scale factor, softcap or lower bound, `b` the upper bound.
// Elementwise and norm kernels write f32 or f16 (Y = float or half): an f16 output feeds a GEMM directly.
template <typename Y>
void unary(sycl::queue& q, UnaryOp op, const float* x, Y* y, int64_t n, float a, float b);

// y = act(x) * b, same shapes; act is Silu, GeluTanh or Sigmoid (a fused activation-times-gate).
template <typename X, typename Y>
void act_mul(sycl::queue& q, UnaryOp act, const X* x, const X* b, Y* y, int64_t n);

enum class BinaryOp : uint8_t { Add, Mul, Div };
// numpy broadcasting over at most kMaxRank dims: out shape and the element strides of a and b per out dim (0 where
// the operand is broadcast).
struct Broadcast {
    int rank = 0;
    int64_t out[kMaxRank] = {};
    int64_t stride_a[kMaxRank] = {};
    int64_t stride_b[kMaxRank] = {};
};
template <typename Y>
void binary(sycl::queue& q, BinaryOp op, const float* a, const float* b, Y* y, int64_t n, const Broadcast& shape);
// Fast paths: same shape, b repeating every `period` elements of a (a row vector over the leading dims), and each
// element of b held across a block of `block` elements of a (b of a's shape with trailing dims of 1).
template <typename Y>
void binary_same(sycl::queue& q, BinaryOp op, const float* a, const float* b, Y* y, int64_t n);
template <typename Y>
void binary_period(sycl::queue& q, BinaryOp op, const float* a, const float* b, Y* y, int64_t n, int64_t period);
template <typename Y>
void binary_block(sycl::queue& q, BinaryOp op, const float* a, const float* b, Y* y, int64_t n, int64_t block);

// y [outer, inner] = the sum over the middle axis of x [outer, dim, inner].
void reduce_sum(sycl::queue& q, const float* x, float* y, int64_t outer, int64_t dim, int64_t inner);

// graph.h's buffers: rows along an axis between a buffer [outer, dim, inner] (B float or half) and a value
// [outer, n, inner] f32, the rows from device i32s. read: out = the buffer's n rows from at[0]; write: x's rows
// [place[0], place[0] + place[1]) to the buffer's rows from place[2]. Rows past either end are left alone (read: 0).
template <typename B>
void buffer_read_rows(sycl::queue& q, const B* buf, float* out, int64_t outer, int64_t dim, int64_t n, int64_t inner,
                      const int32_t* at);
template <typename B>
void buffer_write_rows(sycl::queue& q, const float* x, B* buf, int64_t outer, int64_t n, int64_t dim, int64_t inner,
                       const int32_t* place);
// Row-indexed exact buffers (BufferScatter / BufferGather): x [r_count, width] <-> buf [dim, width] (f32),
// row r addressed by rows[r] (scatter drops rows[r] < 0; out-of-range gather reads 0).
void buffer_scatter_rows(sycl::queue& q, const float* x, float* buf, int64_t r_count, int64_t dim, int64_t width,
                         const int32_t* rows);
void buffer_gather_rows(sycl::queue& q, const float* buf, float* out, int64_t r_count, int64_t dim, int64_t width,
                        const int32_t* rows);

// Concat as one copy kernel: `outer` rows, each the parts' rows (part k: bytes[k] from src[k] + o * bytes[k]) laid end
// to end in `out`. Up to kConcatParts parts.
inline constexpr int kConcatParts = 8;
struct ConcatParts {
    int count = 0;
    const void* src[kConcatParts] = {};
    size_t bytes[kConcatParts] = {};  // per outer row
};
void concat(sycl::queue& q, const ConcatParts& parts, void* out, int64_t outer);

// For each of `outer` blocks: rows [begin, begin + len) of `dim` rows of `inner` elements of `elem` bytes.
void slice(sycl::queue& q, const void* x, void* y, size_t elem, int64_t outer, int64_t dim, int64_t begin, int64_t len,
           int64_t inner);

// out[i] = x[sum_d index_d(i) * stride[d]] with index_d over the out shape.
struct Permute {
    int rank = 0;
    int64_t out[kMaxRank] = {};
    int64_t stride[kMaxRank] = {};
};
void transpose(sycl::queue& q, const void* x, void* y, size_t elem, int64_t n, const Permute& p);

void to_half(sycl::queue& q, const float* x, half* y, int64_t n);
// Up to kCopyParts copies in one launch: dst[p][0, count[p]) = src[p][0, count[p]) (a queue memcpy each costs a
// launch of the driver's, several times a kernel's on an integrated GPU).
inline constexpr int kCopyParts = 4;
struct CopyPart {
    const float* src = nullptr;
    float* dst = nullptr;
    int64_t count = 0;
};
void copy_parts(sycl::queue& q, const CopyPart* parts, int count);

}  // namespace xs::sycl_be
