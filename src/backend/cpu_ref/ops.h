#pragma once

// The reference kernels, one per graph op. Float operands are f32 tensors with concrete shapes; outputs are freshly
// allocated. Semantics follow the OpKind comments in graph/graph.h.

#include <cstdint>
#include <utility>
#include <vector>

#include "backend/cpu_ref/thread_pool.h"
#include "graph/graph.h"
#include "tensor/tensor.h"

namespace xs::cpu_ref {

HostTensor gather(const HostTensor& table, const HostTensor& ids);
HostTensor matmul(ThreadPool& pool, const HostTensor& x, const HostTensor& w);
HostTensor add(const HostTensor& a, const HostTensor& b);
HostTensor mul(const HostTensor& a, const HostTensor& b);
HostTensor scale(const HostTensor& x, float factor);
HostTensor tanh(const HostTensor& x);
HostTensor gelu_tanh(const HostTensor& x);
HostTensor gelu(const HostTensor& x);
HostTensor softcap(const HostTensor& x, float cap);
HostTensor sigmoid(const HostTensor& x);
HostTensor silu(const HostTensor& x);
HostTensor softplus(const HostTensor& x);
// sign(x) sqrt(max(|x|, eps)), in f64.
HostTensor signed_sqrt(const HostTensor& x, float eps);
HostTensor clamp(const HostTensor& x, float lo, float hi);
// `weight` may be null (no scaling).
// Over `axis` (-1: the last): each vector along it.
HostTensor rms_norm(const HostTensor& x, const HostTensor* weight, float eps, int axis = -1);
HostTensor l2_clip(const HostTensor& x, float threshold, float eps);
// x + beta[c] sin(alpha[c] x)^2, c the index along `axis` (graph.h Snake).
HostTensor snake(const HostTensor& x, const HostTensor& alpha, const HostTensor& beta, int axis);
// Any dtype; `shape` is concrete.
HostTensor reshape(const HostTensor& x, const Dims& shape);
// Any dtype; begin/end as in graph::SliceAttrs, resolved against the runtime dim.
HostTensor slice(const HostTensor& x, int axis, int64_t begin, int64_t end);
// Any dtype.
HostTensor transpose(const HostTensor& x, const std::vector<int>& perm);
// positions [T] or [T, S] (axial sections); rotary_dim 0 = the whole head dim; interleaved: channel 2c pairs with
// 2c + 1 within a section, else c with c + width / 2.
HostTensor rope(const HostTensor& x, const HostTensor& positions, const HostTensor& inv_freq, int64_t rotary_dim = 0,
                const HostTensor* pair_axes = nullptr, bool interleaved = false);
// x [T, C], w [C, K], state [(K-1) * C] row-major (updated in place to the last K-1 inputs).
HostTensor causal_conv(const HostTensor& x, const HostTensor& w, std::vector<float>& state);
// x [T, C], w [K, C], taps [T, G, K], state as causal_conv's.
HostTensor dynamic_conv(const HostTensor& x, const HostTensor& w, const HostTensor& taps, std::vector<float>& state);
// q, k [T, Hk, Dk], v [T, Hv, Dv], g, beta [T, Hv], state [Hv * Dk * Dv] (updated in place).
HostTensor gated_delta(ThreadPool& pool, const HostTensor& q, const HostTensor& k, const HostTensor& v,
                       const HostTensor& g, const HostTensor& beta, float qk_l2norm_eps, std::vector<float>& state);
// `groups` [T] i32: the tokens' groups of attention in groups (AttentionAttrs::grouped), else null. `rel` [T, Hq, E]
// and `sink` [T, Hq]: the relative bias and the sink of AttentionAttrs::rel_extent, else null. `reach` [T] i32: each
// query's keys ahead (AttentionAttrs::reaching), else null.
// Qwen Sparse Attention (graph.h, SparseAttention), in f64. `at` [L, 1, S] f32 and `pair_axes` [R/2] int: the rows'
// positions on S axes and the axis each frequency reads, or both null (a row's position is its index).
HostTensor sparse_attention(ThreadPool& pool, const HostTensor& q, const HostTensor& k, const HostTensor& v,
                            const HostTensor& iq, const HostTensor& ik, const HostTensor& iv,
                            const HostTensor& key_norm, const HostTensor& inv_freq,
                            const graph::SparseAttentionAttrs& a, const HostTensor* at = nullptr,
                            const HostTensor* pair_axes = nullptr);
HostTensor attention(ThreadPool& pool, const HostTensor& q, const HostTensor& k_all, const HostTensor& v_all,
                     const graph::AttentionAttrs& attrs, const HostTensor* key_bias = nullptr,
                     const HostTensor* groups = nullptr, const HostTensor* rel = nullptr,
                     const HostTensor* sink = nullptr, const HostTensor* reach = nullptr);
HostTensor div(const HostTensor& a, const HostTensor& b);
HostTensor softmax(const HostTensor& x);
// (values f32, indices i32) of the k largest along the last axis, largest first; ties keep the lower index first.
std::pair<HostTensor, HostTensor> topk(const HostTensor& x, int64_t k);
// logits [R, N], draws [R, 4] -> [R] i32 (graph.h Sample), in f64 as the host's Sampler computes.
HostTensor sample(const HostTensor& logits, const HostTensor& draws);
// logits [R, N], draws [R, 4] -> (values [R, k], indices [R, k], sums [R, 6], drawn [R]) (graph.h Candidates): sums and
// the draw in f64 in index order, as the host's Sampler computes them.
std::vector<HostTensor> candidates(const HostTensor& logits, const HostTensor& draws, int64_t k);
HostTensor reduce_sum(const HostTensor& x, int axis);
HostTensor layer_norm(const HostTensor& x, const HostTensor* weight, const HostTensor* bias, float eps);
HostTensor group_norm(const HostTensor& x, const HostTensor& weight, const HostTensor& bias, int num_groups, float eps);
HostTensor leaky_relu(const HostTensor& x, float negative_slope);
HostTensor bilstm(ThreadPool& pool, const HostTensor& x, const HostTensor& w_ih, const HostTensor& w_hh,
                  const HostTensor& b_ih, const HostTensor& b_hh, const HostTensor& w_ih_r, const HostTensor& w_hh_r,
                  const HostTensor& b_ih_r, const HostTensor& b_hh_r);
// Any dtype; the parts agree off the axis.
HostTensor concat(const std::vector<HostTensor>& parts, int axis);
// x [T, K] or [T, S, K], w [E, N, K], idx [T, S] int -> [T, S, N].
HostTensor expert_matmul(ThreadPool& pool, const HostTensor& x, const HostTensor& w, const HostTensor& idx);
// Row t is x's row t - 1, row 0 zeros.
HostTensor prev_row(const HostTensor& x);
// x [..., K], signs [N, K / 32] i32, scales [N] -> [..., N] (graph.h SignMatMul).
HostTensor sign_matmul(ThreadPool& pool, const HostTensor& x, const HostTensor& signs, const HostTensor& scales);
// The three maps of hyper-connections from a router's output z [..., 2S + S^2] (+ bias): pre, post, mix (graph.h,
// MhcRoute); in f64.
std::vector<HostTensor> mhc_route(const HostTensor& z, const HostTensor* bias, int64_t streams, int iterations);
// x [N, C, H, W] cross-correlated with w [O, C / groups, KH, KW] (+ bias [O]) as graph.h Conv2d says; f64 sums.
HostTensor conv2d(ThreadPool& pool, const HostTensor& x, const HostTensor& w, const HostTensor* bias,
                  const graph::Conv2dAttrs& a);
// m [..., P, S] @ x [..., S, D] per leading index, plus a [..., P] (outer) y [..., D] when given.
HostTensor stream_mix(const HostTensor& m, const HostTensor& x, const HostTensor* a = nullptr,
                      const HostTensor* y = nullptr);
// graph.h's GatedStreamRead and GatedStreamWrite, in f64.
HostTensor gated_stream_read(const HostTensor& u, const HostTensor& x, const graph::GatedStreamAttrs& a);
HostTensor gated_stream_write(const HostTensor& r, const HostTensor& v, const HostTensor& y,
                              const graph::GatedStreamAttrs& a);

}  // namespace xs::cpu_ref
