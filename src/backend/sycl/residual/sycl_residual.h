#pragma once

// The residual family of the SYCL backend's kernels: the norms (RMSNorm by rows or along a strided axis, LayerNorm,
// L2 clipping), the hyper-connections that keep several residual streams (MhcRoute, StreamMix, GatedStreamRead,
// GatedStreamWrite), and Qwen4's gated residual run as a few fused kernels a branch (sycl_gated_residual.cpp).

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include "backend/sycl/core/sycl_core.h"
#include "backend/sycl/core/sycl_scratch.h"
#include "backend/sycl/gemm/sycl_gemm.h"

namespace xs::sycl_be {

// Rows of `width`: x / rms(x) [* w] [+ bias]; w and bias may be null. w holds w_rows rows of `width`: row r of x
// reads row r % w_rows.
template <typename Y>
void rms_norm(sycl::queue& q, const float* x, const float* w, const float* bias, Y* y, int64_t rows, int64_t width,
              float eps, int64_t w_rows = 1);

// A residual's add and the RMSNorm of its sum in one pass: sum = a + b, y = sum / rms(sum) * w, rows of `width` (a
// multiple of 128 up to 8,192), every pointer 16-byte aligned (add_rms_norm_fits). The sum's bits are the Add's; y the
// norm's but for the order of its sum of squares. A work-group a row, each lane 8 columns from load to store.
bool add_rms_norm_fits(const void* a, const void* b, const void* w, const void* sum, const void* y, int64_t width);
template <typename Y>
void add_rms_norm(sycl::queue& q, const float* a, const float* b, const float* w, float* sum, Y* y, int64_t rows,
                  int64_t width, float eps);

// Fused timestep-gated residual add + adaptive RMSNorm (pi0.5 action expert & flow-matching DiTs):
//   h_out[r, c] = h[r, c] + o[r, c] * gate[c]  (or h + o when gate == nullptr)
//   y[r, c]     = (h_out[r, c] / rms(h_out[r])) * (add_one ? 1 + scale[c] : scale[c]) + shift[c]
template <typename Y>
void adarmsnorm_gated_residual(sycl::queue& q, const float* h, const float* o, const float* gate, const float* scale,
                               const float* shift, float* h_out, Y* y, int64_t rows, int64_t width, float eps,
                               bool add_one = true);

// Rows of `width`: x / rms(x) * w * act(z), act Sigmoid or Silu (RmsNorm and act_mul in one pass: a gated RMSNorm,
// the output norm of Qwen3.5's and Qwen4's linear attention); w one row. With swap_a: x's rows are each token's
// swap_a x swap_b heads read swapped (graph.h Transpose of [T, a, b, width] to [T, b, a, width]): row h of a token
// reads x's head (h % a) b + h / a.
template <typename Y>
void rms_norm_gated(sycl::queue& q, const float* x, const float* w, const float* z, UnaryOp act, Y* y, int64_t rows,
                    int64_t width, float eps, int64_t swap_a = 0, int64_t swap_b = 0);
// x [outer, width, inner]: each vector along `width` (at stride inner) / rms [* w] (a map's channels at each pixel).
template <typename Y>
void rms_norm_strided(sycl::queue& q, const float* x, const float* w, Y* y, int64_t outer, int64_t width,
                      int64_t inner, float eps);
// Rows of `width`: (x - mean) / sqrt(var + eps) * w + b; with `shift` (a row, or null), of x + shift.
template <typename Y>
void layer_norm(sycl::queue& q, const float* x, const float* shift, const float* w, const float* b, Y* y, int64_t rows,
                int64_t width, float eps);
// GroupNorm over [N, C, spatial] with `groups` dividing C and affine w[C], b[C] (f32 -> f32).
void group_norm(sycl::queue& q, const float* x, const float* w, const float* b, float* y, int64_t n, int64_t c,
                int64_t spatial, int64_t groups, float eps);

// Fused per-row InstanceNorm / AdaIN1d with optional trailing activation over [rows, width] f32 -> f32:
//   u = (x[r, i] - mean_r) / sqrt(var_r + eps) * scale[r] + bias[r]
//   act_kind == 0: y = u;  1: y = u + beta[r] * sin(alpha[r] * u)^2 (Snake);  2: y = u > 0 ? u : u * leaky_slope.
void instance_norm_adain(sycl::queue& q, const float* x, const float* scale, const float* bias, const float* alpha,
                         const float* beta, float leaky_slope, int act_kind, float* y, int64_t rows, int64_t width,
                         float eps);

// y = x * min(1, threshold / (|x| + eps)), |x| the L2 norm of each row of `width` values (graph.h L2Clip).
void l2_clip(sycl::queue& q, const float* x, float* y, int64_t rows, int64_t width, float threshold, float eps);

// MhcRoute (graph.h) of `rows` router outputs z [rows, 2 s + s^2] (+ bias [2 s + s^2] when not null): pre and post
// [rows, s], mix [rows, s, s]. s is 2 or 4.
void mhc_route(sycl::queue& q, const float* z, const float* bias, float* pre, float* post, float* mix, int64_t rows,
               int64_t s, int iterations);
// out [lead, p, d] = m [lead, p, s] @ x [lead, s, d] per leading index, plus a [lead, p] (outer) y [lead, d] when a is
// not null.
void stream_mix(sycl::queue& q, const float* m, const float* x, const float* a, const float* y, float* out,
                int64_t lead, int64_t p, int64_t s, int64_t d);
// GatedStreamRead (graph.h): out [lead, d] = scale * sum_s sigmoid(u) x over u, x [lead, s, d].
void gated_stream_read(sycl::queue& q, const float* u, const float* x, float* out, int64_t lead, int64_t s,
                       int64_t d, float scale);
// GatedStreamWrite (graph.h): out [lead, s, d] = r + gain * sigmoid(scale * v [lead, s]) * y [lead, d].
void gated_stream_write(sycl::queue& q, const float* r, const float* v, const float* y, float* out, int64_t lead,
                        int64_t s, int64_t d, float scale, float gain);

// Qwen4's gated residual fused (sycl_gated_residual.cpp; the SYCL session's plan_gated_residual finds its ops).
//
// GatedStreamWrite and the RmsNorm of its output in one pass: r_out [rows, s, d] = r + gain sigmoid(scale v) y, and
// normed = r_out / rms(r_out) * w (w holds w_rows rows of d: stream j reads row j % w_rows), the arithmetic of
// gated_stream_write and rms_norm. fits: d a multiple of 8 up to 8192, the pointers 16-byte aligned (normed 8).
bool gated_write_norm_fits(int64_t d, const void* r, const void* y, const void* w, const void* r_out,
                           const void* normed);
template <typename Y>
void gated_write_norm(sycl::queue& q, const float* r, const float* v, const float* y, const float* w, float* r_out,
                      Y* normed, int64_t rows, int64_t s, int64_t d, int64_t w_rows, float scale, float gain,
                      float eps);

// A gated residual's read without its gates in memory: out [m, d] = scale * sum_s sigmoid(u_s) normed_s over
// normed [m, kGatedStreams, d], u = silu(a down) @ dequant(up)^T [m, kGatedStreams * d], down [m, rank] f32 and up a
// pack's q8 / q4 weight. On the matrix engines (needs xmx_device), the weight and silu's output in f16; up to
// kGemvMaxRows rows one launch (normed in f32), past them silu's output in f16 in scratch first
// (gated_up_mix_scratch bytes) and normed in f32 or f16.
// fits (the weight a pack's q8 / q4 without AWQ input scales, or a GGUF format read as one): four streams, d a
// multiple of 16, rank of 128 to 512 in steps of 128, a group of 32, 64 or 128.
inline constexpr int64_t kGatedStreams = 4;
bool gated_up_mix_fits(int64_t group, int64_t streams, int64_t d, int64_t rank);
size_t gated_up_mix_scratch(int64_t m, int64_t rank);
template <typename N>
void gated_up_mix(sycl::queue& q, Scratch& scratch, const float* down, float a, const QuantWeight& up, const N* normed,
                  float* out, int64_t m, int64_t d, int64_t rank, float scale);

// The quantized matmuls of one x past kGemvMaxRows rows with a narrow output and a long K (a gated residual's down
// and inject: N 256 and 4 over K 8192): y_p [m, N_p] = x @ dequant(w_p)^T, x f32 or f16 read once, on the matrix
// engines (needs xmx_device), K split between work-groups whose partial sums add up in a fixed order in a second
// launch (gated_down_scratch bytes). fits: up to kQuantGemvParts parts that match (quant_gemv_parts_match) with
// groups of 32, 64 or 128, no AWQ input scales, at most kGatedDownMaxN outputs in all (a part rounded up to 16), K a
// multiple of 128.
// Beside the quantized parts, `dense` (or null) is one f16 weight of at most 16 rows read as it is: the inject matmul
// of a pack, which keeps so small a weight in f16. x 64-byte aligned.
inline constexpr int64_t kGatedDownMaxN = 512;
struct GatedDense {
    const half* w = nullptr;  // [n, k] f16, 32-byte aligned
    float* y = nullptr;       // [m, n]
    int64_t n = 0;
};
bool gated_down_fits(const QuantGemvPart* parts, int count, const GatedDense* dense, int64_t k);
bool gated_down_decode_fits(const QuantGemvPart* parts, int count, const GatedDense* dense, int64_t k);
size_t gated_down_scratch(const QuantGemvPart* parts, int count, const GatedDense* dense, int64_t m, int64_t k,
                          int64_t compute_units);
template <typename X>
void gated_down(sycl::queue& q, Scratch& scratch, const X* x, const QuantGemvPart* parts, int count,
                const GatedDense* dense, int64_t m, int64_t k, int64_t compute_units);

}  // namespace xs::sycl_be
