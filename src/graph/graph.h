#pragma once

// The step graph: an in-memory description of one engine step (prefill chunk or decode), built by model code at load
// time and executed by a backend. It is not a file format and is never traced from a framework.
//
// Conventions (every backend must implement exactly these semantics; the OpKind comments are the op spec):
//   * Two symbolic dims exist: kT = tokens fed in this step, kL = tokens in the KV cache after this step (past + T).
//     All other dims are static.
//   * Tensors carry no batch dim. One graph run advances one sequence; a graph that allows segments
//     (Graph::allow_segments) may advance several, its rows then segments of the next tokens of one sequence each.
//   * Weights are referenced by name from a WeightStore and keep their stored dtype (e.g. bf16); backends decide the
//     compute precision. Computed values are logically f32 (DType::F32); backends may compute in f16 where noted.
//   * Matmul weights use the Hugging Face layout [out, in]: matmul(x, w) = x @ w^T.

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "io/safetensors.h"
#include "tensor/tensor.h"

namespace xs::graph {

inline constexpr int64_t kT = -1;  // tokens in this step
inline constexpr int64_t kL = -2;  // tokens in the KV cache after this step
inline constexpr int64_t kSliceEnd = INT64_MAX;

std::string dim_to_string(int64_t d);
std::string shape_to_string(const Dims& dims);

// Reference to output `index` of node `node`.
struct Value {
    int32_t node = -1;
    int32_t index = 0;
    bool valid() const { return node >= 0; }
    friend bool operator==(const Value&, const Value&) = default;
};

enum class OpKind : uint8_t {
    Input,      // graph input fed by the caller every run
    Weight,     // named tensor from the WeightStore
    Constant,   // small tensor embedded in the graph
    Gather,     // (table [V, D], ids [...] int) -> [..., D]; rows of table (an i32 table gives i32 rows)
    MatMul,     // (x [..., K], w [N, K]) -> [..., N] = x @ w^T
    Add,        // (a, b) numpy broadcasting
    Mul,        // (a, b) numpy broadcasting
    Scale,      // x * factor
    Tanh,       // tanh(x)
    GeluTanh,   // 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
    Softcap,    // cap * tanh(x / cap)
    Sigmoid,    // 1 / (1 + exp(-x))
    Silu,       // x * sigmoid(x)
    Softplus,   // log(1 + exp(x))
    LeakyRelu,  // x >= 0 ? x : factor * x (ScaleAttrs::factor)
    Clamp,      // min(max(x, lo), hi); either bound may be infinite
    SignedSqrt, // sign(x) sqrt(max(|x|, eps)) (NormAttrs::eps): Qwen4's n-gram gate
    RmsNorm,    // (x [..., D] [, w [D] or [..., D]]) -> x * (mean(x^2) + eps)^-1/2 [* w], computed in f32. No "+1"
                // offset. A weight of more dims is x's trailing dims (each of R rows of x's its own, repeating).
                // Over NormAttrs::axis when it is not the last: each vector along that axis (a map's channels).
    LayerNorm,  // (x [..., D] [, w [D], b [D]]) -> (x - mean(x)) * (var(x) + eps)^-1/2 [* w + b], over last dim, f32
    Reshape,    // same element count; target may use kT / kL
    Slice,      // python-style [begin, end) on one axis; a symbolic axis only supports "last n" (begin < 0, end = kSliceEnd)
    Transpose,  // out.shape[i] = x.shape[perm[i]]; any dtype
    Rope,       // (x [T, H, D], positions [T] or [T, S] int, inv_freq [R/(2S)] f32 [, pair_axes [R/2] int])
                // -> [T, H, D]; T may be static; see below
    KvCache,    // (k [T, Hkv, D], v [T, Hkv, D]) -> (k_all [L, Hkv, D], v_all [L, Hkv, D]); appends to the slot's state
    Attention,  // (q [T, Hq, D], k [N, Hkv, D], v [N, Hkv, D] [, key_bias [N] f32]) -> [T, Hq, D]; see AttentionAttrs; GQA
    CausalConv, // (x [T, C], w [C, K]) -> [T, C]; depthwise causal conv over the slot's last K-1 inputs, see below
    GatedDelta, // (q [T, Hk, Dk], k [T, Hk, Dk], v [T, Hv, Dv], g [T, Hv], beta [T, Hv]) -> [T, Hv, Dv]; see below
    Div,        // (a, b) numpy broadcasting: a / b
    Softmax,    // softmax over the last axis, computed in f32
    TopK,       // (x [..., N]) -> (values [..., k] f32, indices [..., k] i32): the k largest along the last axis,
                // largest first; equal values keep the lower index first
    ReduceSum,  // sum over one axis (AxisAttrs::axis), which is removed; f32
    ExpertMatMul, // (x [T, K] or [T, S, K], w [E, N, K], idx [T, S] int) -> [T, S, N]: out[t, s] = x[t] (or
                  // x[t, s]) @ w[idx[t, s]]^T; every idx in [0, E). The expert matmuls of a mixture of experts
    SignMatMul, // (x [..., K], signs [N, K / 32] i32, scales [N]) -> [..., N] = x @ w^T for the one-bit weight
                // w[n, c] = scales[n] if bit c % 32 of signs[n, c / 32] is set, else -scales[n] (quant::sign_sketch
                // of a weight): a cheap score of every row, to shortlist the rows worth an exact product
    PrevRow,    // (x [T, ...]) -> same shape: row t is x's row t - 1, row 0 zeros: each row's predecessor in the step
    Concat,     // (x0, x1, ...) joined along AxisAttrs::axis (static there); the other dims and the dtype agree
    KvRead,     // () -> (k_all [L, Hkv, D], v_all [L, Hkv, D]): a KV slot another program of the session writes, read
                // without appending; L is that slot's length (a graph either appends to its KV slots or only reads)
    Gelu,       // 0.5 x (1 + erf(x / sqrt(2))): the exact GELU (torch.nn.GELU)
    MhcRoute,   // (z [..., 2S + S^2] [, b [2S + S^2]]) -> (pre [..., S], post [..., S], mix [..., S, S]): the three
                // maps of manifold-constrained hyper-connections from a router's output, see below
    StreamMix,  // (m [..., P, S], x [..., S, D] [, a [..., P], y [..., D]]) -> [..., P, D]: out[..., p, :] =
                // sum_s m[..., p, s] x[..., s, :] (+ a[..., p] y[..., :]); leading dims equal. Mixes the residual
                // streams of hyper-connections (S streams of width D), and reads a weighted sum of them (P = 1)
    Conv2d,     // (x [N, C, H, W], w [O, C / groups, KH, KW] [, b [O]]) -> [N, O, HO, WO]; see below
    L2Clip,     // (x [..., D]) -> x * min(1, threshold / (|x| + eps)), |x| the L2 norm over the last dim, f32: a
                // vector longer than the threshold is scaled down to it, a shorter one passes
    DynamicConv, // (x [T, C], w [K, C], taps [T, G, K]) -> [T, C]; a depthwise causal conv with taps per token, see
                 // below
    BufferWrite, // (x, place [3] i32) -> [1] i32 (nothing in it): x's rows [place[0], place[0] + place[1]) along
                 // BufferAttrs::axis into the session's buffer from its row place[2]; see below
    BufferRead,  // (at [1] i32) -> the buffer's BufferAttrs::rows rows along its axis from row at[0], f32; see below
    BufferScatter, // (x [R, ...], rows [R] i32) -> [1] i32 (nothing in it): row r of x into row rows[r] of the
                   // session's exact buffer (rows[r] < 0 dropped); R may be kT; see below
    BufferGather,  // (rows [R] i32) -> [R, ...] f32: row r from row rows[r] of the session's exact buffer; R may be kT
    Snake,       // (x, alpha [C], beta [C]) -> x + beta[c] sin(alpha[c] x)^2, c the index along AxisAttrs::axis (of
                 // static size C): DAC's Snake activation (beta = 1 / (alpha + 1e-9) there), f32
    Sample,      // (logits [R, N] f32, draws [R, 4] f32) -> [R] i32: a token of each row drawn as the host's Sampler
                 // draws it, on the device (a decoding loop unrolled in one program); see below
    SparseAttention,  // (q [T, Hq, D], k [L, Hkv, D], v [L, Hkv, D], iq [T, Hi, Di], ik [L, 1, Di/2], iv [L, 1, Di/2],
                      //  key_norm [Di], inv_freq [R/2] [, at [L, 1, S], pair_axes [R/2] int]) -> [T, Hq, D]: Qwen
                      //  Sparse Attention (Qwen4); see below
    GatedStreamRead,  // (u [..., S, D], x [..., S, D]) -> [..., D]: A.scale * sum_s sigmoid(u[..., s, :]) x[..., s, :]
                      // (A = GatedStreamAttrs), f32: Qwen4's gated residual reading its streams
    GatedStreamWrite, // (r [..., S, D], v [..., S], y [..., D]) -> [..., S, D]: r[..., s, :] + A.gain
                      // sigmoid(A.scale v[..., s]) y[..., :], f32: a branch's output added into each stream by its gate
    Candidates,  // (logits [R, N] f32, draws [R, 4] f32) -> (values [R, k] f32, indices [R, k] i32, sums [R, 6] f32,
                 //  drawn [R] i32): what the host's Sampler reads of each row in place of the row (TopKAttrs::k); see
                 //  below
    BiLstm,      // (x [T, I], w_ih [4H, I], w_hh [4H, H], b_ih [4H], b_hh [4H], w_ih_r, w_hh_r, b_ih_r, b_hh_r)
                 // -> [T, 2H] f32: 1-layer bidirectional LSTM (PyTorch nn.LSTM gate order i, f, g, o)
    GroupNorm,   // (x [N, C, H, W], w [C], b [C]) -> [N, C, H, W] f32: nn.GroupNorm(groups, C, eps)
};

// SparseAttention (A = SparseAttentionAttrs): the step's T queries are the last T of the L keys, query t at position
// p = L - T + t. Row j's indexer key is [ik[j] | iv[j]] (Di values, unnormed, unrotated). Group g is rows
// [A.group g, A.group (g + 1)); its key is rmsnorm(mean of its rows, A.eps) * key_norm, rotate-half RoPE over its first
// R dims at position A.group g (inv_freq). Query t may pick the complete groups before it, g < (p + 1) / A.group; it
// scores each sum over heads h of relu(iq[t, h] . key_g) / sqrt(Di), keeps the A.budget / A.group best (the higher
// score first, the lower g on equal scores), and attends to their rows and to rows A.group ((p + 1) / A.group) .. p
// (its unfinished group), in position order: softmax of q . k * A.scale, query head h reading KV head h / (Hq / Hkv).
// When a query may pick at most A.budget / A.group groups it keeps them all: causal attention over rows 0 .. p.
// With `at` and `pair_axes` (positions on S axes, Qwen's multimodal RoPE): row j's rotary position on axis a is
// at[j, 0, a] (whole numbers, kept in a KV slot beside the keys), and group g's key rotates as Rope with pair_axes
// does at its first row's position: frequency i by at[A.group g, 0, pair_axes[i]] inv_freq[i].

// Sample: row r's draw is (u, temperature, top_k, top_p), u in [0, 1) the uniform draw the host's Sampler would make
// (Sampler::uniform); the token is the one Sampler::sample returns for those logits without penalties or min_p.
// Greedy (temperature <= 0 or top_k == 1): the first of the largest logits. Otherwise the candidates are every token in
// index order when top_k <= 0 (or >= N) and top_p >= 1; else the tokens sorted by logit (larger first, equal logits
// the lower index first), the first top_k of them, cut after the first whose running weight reaches top_p of their
// total. A token weighs exp((logit - largest) / temperature); the one drawn is the first candidate whose running
// weight passes u times the candidates' total. Computed in f32 on a device (the host's Sampler in f64), so a draw
// within rounding of a boundary may land on its neighbour.

// Candidates (k = TopKAttrs::k): values and indices are TopK's, the row's k largest logits (larger first, equal ones
// the lower index first). Row r's draw is draws[r] = (u_hi, u_lo, t, x): u = u_hi + u_lo in [0, 1) a uniform draw of
// the host's Sampler (Sampler::candidate_draw), or u_hi < 0 for none; t a temperature (<= 0: none); x a token, or -1.
// With m the row's largest logit and w_n = exp((l_n - m) / t), sums[r] = (s hi, s lo, st hi, st lo, l_x, l_drawn): s =
// sum_n exp(l_n - m) and, when t > 0, st = sum_n w_n (else 0), each computed in f64 and given as two f32 whose sum is
// the value (hi the value rounded to f32, lo the rest); l_x the logit at x (0 when x < 0). With a draw (u_hi >= 0,
// t > 0), drawn[r] is the first n != x in index order whose running sum of w passes u (st - w_x) (w_x = 0 when x < 0;
// the last n with w_n > 0 when rounding leaves the sum below it), the token the host's Sampler draws from the whole
// row, and l_drawn its logit; else drawn[r] = -1 and l_drawn 0. The sums' order is the backend's (cpu-ref's is index
// order, the host Sampler's): a draw within f64 rounding of a boundary may take its neighbour.

// Buffers (BufferWrite, BufferRead): a tensor of BufferAttrs::shape that the session keeps on its device between
// runs under BufferAttrs::label, for all of its programs (not a sequence's: no reset, truncate or snapshot touches
// it), until Session::release_scratch (the SYCL backend keeps it in f16 at f16 precision). One run writes rows of it
// and a later run, of any of the session's programs, reads them: a value reaches another program without a trip
// through the host (an image decoder's stages, a window of rows a run). A new buffer holds zeros; rows a write leaves
// out keep what they held. The rows a node names (from the run's i32 inputs) must lie inside the buffer and the
// value. Every node of a label agrees on its shape and axis.
//
// Row-indexed buffers (BufferScatter, BufferGather): the same session-wide tensor of BufferAttrs::shape (rows along
// axis 0), addressed row by row through an i32 vector `rows [R]` (R static > 0 or kT). BufferScatter writes row r of x
// into buffer row rows[r] (rows[r] < 0 is dropped; distinct rows in one scatter target distinct buffer rows);
// BufferGather reads row rows[r] into output row r. Stored in the exact value dtype (f32), kept across
// Session::release_scratch, billed with the session's reservation, and allowed in graphs of segments when R is kT
// (each row is independent). A label is either slice-addressed (Write/Read) or row-indexed (Scatter/Gather), not both.

// Conv2d (torch.nn.functional.conv2d: cross-correlation, NCHW): with x zero-padded by Conv2dAttrs::pad,
// out[n, o, i, j] = b[o] + sum over c in o's group, u < KH, v < KW of
// w[o, c, u, v] * x[n, c, i * stride_h + u * dilation_h, j * stride_w + v * dilation_w];
// HO = (H + pad_top + pad_bottom - dilation_h (KH - 1) - 1) / stride_h + 1, WO likewise. A 1-D convolution is H = 1
// with a kernel of height 1; a causal one pads the left only. N may be symbolic. With Conv2dAttrs::upsample u > 1 the
// convolution is over x's nearest-neighbour upsampling x'[n, c, i, j] = x[n, c, i / u, j / u] of H u x W u (a
// decoder's upsampler without the upsampled map).

// MhcRoute (S = MhcRouteAttrs::streams): with z + b when b is given, pre = sigmoid(z[:S]) (how much of each stream a
// layer's branch reads), post = 2 sigmoid(z[S:2S]) (how much of the branch's output each stream takes) and mix the
// S x S matrix z[2S:] (row-major) made doubly stochastic by Sinkhorn-Knopp in log space: repeat
// MhcRouteAttrs::iterations times { subtract each row's logsumexp; subtract each column's logsumexp }, then exp.
// Computed in f32.

// CausalConv: with x' = [the slot's K-1 previous inputs (zeros at the start), x], out[t, c] = sum_j w[c, j] x'[t + j, c];
// the slot then keeps the last K-1 rows of x'.
//
// DynamicConv: with x[t - j] the input j tokens back (before the step, the slot's K - 1 previous inputs; zeros at the
// start), out[t, c] = sum_j (w[j, c] + taps[t, c / (C / G), j]) x[t - j, c]: tap j weights the token j back, and the
// channels of one of G equal groups share a token's taps. The slot then keeps the last K - 1 inputs, as CausalConv's.
//
// GatedDelta (gated delta rule, the recurrence of Gated DeltaNet linear attention): v head h reads key head
// h / (Hv / Hk) and owns a state S_h [Dk, Dv] (zeros at the start), kept in the slot across runs. Per token t:
//   q, k = l2norm(q_t), l2norm(k_t) (when qk_l2norm_eps > 0: x / sqrt(sum x^2 + eps)), then q *= 1 / sqrt(Dk);
//   S = S * exp(g_t); S = S + k (beta_t (v_t - S^T k))^T; out_t = S^T q. Computed in f32.

// Rope: rotate-half (NeoX) rotary embedding in the Hugging Face form, out = x * cos + rotate_half(x) * sin, over the
// first R = rotary_dim channels of each head (all D when 0); channels R.. pass through (partial rotary).
// With positions [T] the rotated channels are one section. With positions [T, S] (axial RoPE, e.g. 2-D image patches)
// they split into S contiguous sections of R/S channels; section s rotates by positions[:, s]. Within a section of
// width W, channel c < W/2 pairs with c + W/2 and both rotate by the angle position * inv_freq[c].
// x may be [T, L, H, D] (L rows a token, rotated as T * L rows of [H, D]) with positions [T, L] or [T, L, S].
// With pair_axes (multimodal RoPE: positions [T, S] on S axes, e.g. time, height, width), the R channels are one
// section whose frequencies each read an axis: channel c < R/2 pairs with c + R/2 and both rotate by
// positions[:, pair_axes[c]] * inv_freq[c], inv_freq [R/2]; every pair_axes value in [0, S).
// Interleaved (RopeAttrs::interleaved; the GPT-J / complex form, x read as complex numbers of adjacent channels):
// the same angles, but within a section channel 2c pairs with 2c + 1 (with pair_axes: channels 2c and 2c + 1 rotate
// by positions[:, pair_axes[c]] * inv_freq[c]).

std::string_view op_name(OpKind kind);

struct InputAttrs {
    std::string name;
};
struct WeightAttrs {
    std::string name;
};
struct ConstantAttrs {
    HostTensor value;
};
struct ScaleAttrs {
    float factor = 1.0f;
};
struct SoftcapAttrs {
    float cap = 0.0f;
};
struct NormAttrs {  // RmsNorm, LayerNorm, GroupNorm
    float eps = 1e-6f;
    int axis = -1;  // RmsNorm: the axis it normalizes over (-1: the last; 1: a [N, C, H, W] map's channels)
    int groups = 1; // GroupNorm: number of channel groups (divides C)
};
struct ReshapeAttrs {
    Dims shape;
};
struct SliceAttrs {
    int axis = 0;
    int64_t begin = 0;
    int64_t end = kSliceEnd;
};
struct ClampAttrs {
    float lo = 0.0f;
    float hi = 0.0f;
};
struct TransposeAttrs {
    std::vector<int> perm;
};
struct KvCacheAttrs {
    int slot = -1;
};
struct RopeAttrs {
    int64_t rotary_dim = 0;  // 0 = the whole head dim
    bool interleaved = false;  // pairs of adjacent channels (see Rope above)
};
struct TopKAttrs {
    int64_t k = 1;
};
struct AxisAttrs {  // ReduceSum, Concat
    int axis = 0;
};
struct Conv2dAttrs {
    int64_t stride_h = 1, stride_w = 1;
    int64_t pad_top = 0, pad_bottom = 0, pad_left = 0, pad_right = 0;
    int64_t dilation_h = 1, dilation_w = 1;
    int64_t groups = 1;
    int64_t upsample = 1;  // x read as its nearest-neighbour upsampling by this factor, [N, C, H u, W u] (see below)
};
struct MhcRouteAttrs {
    int64_t streams = 2;
    int iterations = 1;
};
struct SparseAttentionAttrs {  // SparseAttention
    float scale = 1.0f;     // of q . k
    int64_t budget = 0;     // tokens of complete groups a query keeps
    int64_t group = 0;      // tokens a group
    float eps = 1e-6f;      // of the group keys' RMSNorm
    int64_t rotary_dim = 0; // R: the group keys' rotated dims
};
struct GatedStreamAttrs {  // GatedStreamRead, GatedStreamWrite
    float scale = 1.0f;
    float gain = 1.0f;  // GatedStreamWrite only
};
struct L2ClipAttrs {
    float threshold = 0.0f;
    float eps = 1e-6f;
};
struct BufferAttrs {  // BufferWrite and BufferRead
    std::string label;
    Dims shape;       // the buffer's, static
    int axis = 0;     // the axis rows are counted along
    int64_t rows = 0; // BufferRead: rows it reads
};
struct StateAttrs {  // CausalConv, DynamicConv and GatedDelta: the slot that carries the op's state across runs
    int slot = -1;
    float qk_l2norm_eps = 0.0f;  // GatedDelta only; 0 = no l2norm of q and k
};
// Causal (the default): k and v are KvCache or KvRead outputs [L, Hkv, D]. Query i of the step sits at absolute
// position p_i = L - T + i (after a KvRead, the slot's last T positions); key j sits at position j. Key j is visible to query i iff j <= p_i and (sliding_window == 0 or
// p_i - j < sliding_window).
// Not causal (encoders, policy prefixes): every key is visible to every query; q may have a static length and k, v
// any length N (e.g. kT for self-attention over the step's own tokens). The optional key_bias [N] is added to every
// query's score of key j (0 keeps it, -inf masks it: prompt padding).
// Not causal with a sliding_window: q is [T, ...], k and v are KvCache outputs [L, ...] or the step's own [T, ...],
// positions are the causal ones, and key j is visible to query i iff |p_i - j| < sliding_window: the window reaches as
// far after a query as before it. A block drafter's block sees itself whole and the window of the cache before it
// (T <= sliding_window); an encoder's local attention sees the keys within sliding_window - 1 of it (ModernBERT).
// Not causal with a sliding_window, `anchored` (a block drafter whose window is measured from its block's start): q is
// [T, ...], k and v a cache [L, ...], and every query sees the same keys, those of the step and the sliding_window
// before it: key j is visible iff j >= L - T - sliding_window.
// Not causal with a block (an encoder over several images at once): q, k and v have one static length, a multiple of
// `block`, and key j is visible to query i iff both fall in the same run of `block` tokens.
// Not causal over rows of several a token (q [T, R, Hq, D], k / v [N, R, Hkv, D]: a vision tower's patches, R of each
// merged token): one sequence of T * R queries over N * R keys, every key visible; no window, block or groups. Its
// key_bias is [N, R], one a key (-inf: a row that holds no patch).
// Not causal in groups (`grouped`; questions packed after the state they ask about): q, k and v are the step's own
// [T, ...] and a fourth input, groups [T] i32, gives each token's group; key j is visible to query i iff
// groups[i] == 0, groups[j] == 0 or groups[i] == groups[j]. Group 0 sees every token and every token sees it; any
// other group sees group 0 and itself. No window, block or key bias.
// Causal with a relative bias and a sink (`rel_extent` > 0): a fourth input, rel [T, Hq, rel_extent] f32, and a fifth,
// sink [T, Hq] f32. Head h of query i adds rel[i, h, p_i - j] to its score of key j when p_i - j < rel_extent (a bias
// by how far back the key sits), and its softmax runs over the visible keys and one more logit, sink[i, h], which has
// no value: the keys' weights then sum to less than 1. No softcap.
// Causal reaching (`reaching`; the tokens of an image attending to each other both ways, Gemma 4's
// use_bidirectional_attention "vision"): a fourth input, reach [T, 2] i32 >= 0, (back, ahead) a query: query i also
// sees the step's keys up to ahead[i] past its own position, and with a sliding_window the keys back[i] behind it
// even past the window: key j is visible iff j <= p_i + ahead[i] (< L) and (sliding_window == 0 or
// p_i - j < sliding_window or p_i - j <= back[i]); the window never bounds the keys ahead. (Gemma 4's sliding layers
// keep the window over an image's keys behind, back 0; Gemma 4 12B's lets an image see itself whole.) No block,
// groups, key bias or relative bias.
// Not causal over a cache and the step (`after_cache`; a prefix another program keyed once, read by every step of a
// denoising loop): q [T, Hq, D], k and v a cache's [L, Hkv, D] (a KvRead's, or any static length), and a fourth and
// fifth input k_step, v_step [T, Hkv, D], the step's own. The keys are the cache's L, then the step's T, every one
// visible to every query; an optional sixth input cache_bias [L] f32 is added to the scores of the cache's keys (-inf:
// a row the cache holds as padding). With `causal` the step's keys are causal: query i sees every key of the cache
// and the step's keys 0 to i (SmolVLA's action tokens). No window, block, groups, reach, relative bias or softcap.
// scores = scale * q.k (f32); if softcap > 0: scores = softcap * tanh(scores / softcap); softmax in f32.
struct AttentionAttrs {
    float scale = 1.0f;
    int64_t sliding_window = 0;
    float softcap = 0.0f;
    bool causal = true;
    int64_t block = 0;
    bool grouped = false;
    int64_t rel_extent = 0;
    bool anchored = false;
    bool reaching = false;
    bool after_cache = false;
    bool anchor_only = false;  // with after_cache over kL: read only cache[0 .. L - T] (history + anchor row 0)
};

using Attrs = std::variant<std::monostate, InputAttrs, WeightAttrs, ConstantAttrs, ScaleAttrs, SoftcapAttrs,
                           ClampAttrs, NormAttrs, ReshapeAttrs, SliceAttrs, TransposeAttrs, KvCacheAttrs,
                           RopeAttrs, StateAttrs, AttentionAttrs, TopKAttrs, AxisAttrs, MhcRouteAttrs, Conv2dAttrs,
                           L2ClipAttrs, BufferAttrs, SparseAttentionAttrs, GatedStreamAttrs>;

struct TensorType {
    DType dtype = DType::F32;
    Dims shape;  // may contain kT / kL
};

struct Node {
    OpKind kind = OpKind::Input;
    std::vector<Value> inputs;
    Attrs attrs;
    std::vector<TensorType> outputs;
    std::string label;  // scope path for debugging and backend node names, e.g. "layers.3.attn.q_proj"
};

// Per-sequence state owned by the backend session, shared by label between the programs of a session (backend.h).
// Each slot is used by exactly one node per graph. A graph without slots is stateless: every run stands alone
// (encoders). KV slots grow with the sequence and can be cut back to a prefix; conv and recurrent slots have a fixed
// size and summarize the whole sequence, so they cannot (except within a short last step: SessionOptions).
struct KvSlot {
    int64_t num_kv_heads = 0;
    int64_t head_dim = 0;
    int64_t sliding_window = 0;  // hint: keys older than this are never read (0 = all are)
    std::string label;
};
struct ConvSlot {  // the last kernel - 1 inputs of a CausalConv or a DynamicConv: [kernel - 1, channels]
    int64_t channels = 0;
    int64_t kernel = 0;
    std::string label;
};
struct RecurrentSlot {  // a GatedDelta state: [heads, key_dim, value_dim], f32
    int64_t heads = 0;
    int64_t key_dim = 0;
    int64_t value_dim = 0;
    std::string label;
};

struct MhcMaps {  // MhcRoute's outputs
    Value pre;
    Value post;
    Value mix;
};

struct GraphOutput {
    std::string name;
    Value value;
};

class Graph {
public:
    // Leaves.
    Value input(const std::string& name, DType dtype, Dims shape);
    Value weight(const WeightStore& store, const std::string& name);
    Value constant(HostTensor value);

    // Ops. Each checks its operands and infers the output type; misuse throws xs::Error naming the node.
    Value gather(Value table, Value ids);
    Value matmul(Value x, Value w);
    Value add(Value a, Value b);
    Value mul(Value a, Value b);
    Value scale(Value x, float factor);
    Value tanh(Value x);
    Value gelu_tanh(Value x);
    Value gelu(Value x);
    Value softcap(Value x, float cap);
    Value sigmoid(Value x);
    Value silu(Value x);
    Value softplus(Value x);
    Value leaky_relu(Value x, float negative_slope);
    Value clamp(Value x, float lo, float hi);
    Value signed_sqrt(Value x, float eps);
    Value rms_norm(Value x, float eps);
    Value rms_norm(Value x, Value weight, float eps);
    // RmsNorm over `axis` (not the last) of x, weight [x's dim there]: e.g. each pixel's channels of [N, C, H, W].
    Value rms_norm_over(Value x, Value weight, int axis, float eps);
    Value l2_clip(Value x, float threshold, float eps = 1e-6f);
    Value layer_norm(Value x, float eps);
    Value layer_norm(Value x, Value weight, Value bias, float eps);
    Value group_norm(Value x, Value weight, Value bias, int num_groups, float eps);
    Value reshape(Value x, Dims shape);
    Value slice(Value x, int axis, int64_t begin, int64_t end = kSliceEnd);
    Value transpose(Value x, std::vector<int> perm);
    Value rope(Value x, Value positions, Value inv_freq, int64_t rotary_dim = 0, Value pair_axes = {},
               bool interleaved = false);
    int add_kv_slot(int64_t num_kv_heads, int64_t head_dim, int64_t sliding_window, std::string label);
    std::pair<Value, Value> kv_cache(int slot, Value k, Value v);
    std::pair<Value, Value> kv_read(int slot);
    Value attention(Value q, Value k_all, Value v_all, const AttentionAttrs& attrs);
    // Non-causal attention whose key j's scores get key_bias[j] added (AttentionAttrs::causal must be false).
    Value attention(Value q, Value k, Value v, Value key_bias, const AttentionAttrs& attrs);
    // Causal attention with a relative bias rel [T, Hq, rel_extent] and a sink [T, Hq] (AttentionAttrs::rel_extent).
    Value attention_relative(Value q, Value k_all, Value v_all, Value rel, Value sink, const AttentionAttrs& attrs);
    // Attention of the step's tokens in groups, groups [T] i32 (AttentionAttrs::grouped, not causal).
    Value attention_in_groups(Value q, Value k, Value v, Value groups, const AttentionAttrs& attrs);
    // Causal attention whose query i also sees the step's keys up to reach[i][1] past its position and, past a
    // sliding window, those reach[i][0] behind it, reach [T, 2] i32 (AttentionAttrs::reaching).
    Value attention_reaching(Value q, Value k_all, Value v_all, Value reach, const AttentionAttrs& attrs);
    // Attention over a cache's keys k, v [L, Hkv, D] and then the step's own k_step, v_step [T, Hkv, D], every key
    // visible (the step's causal with AttentionAttrs::causal); cache_bias [L] f32 (optional) added to the cache
    // keys' scores (AttentionAttrs::after_cache).
    Value attention_after_cache(Value q, Value k, Value v, Value k_step, Value v_step, Value cache_bias,
                                const AttentionAttrs& attrs);
    int add_conv_slot(int64_t channels, int64_t kernel, std::string label);
    Value causal_conv(int slot, Value x, Value w);
    // The slot is a conv slot of x's channels and w's taps (add_conv_slot).
    Value dynamic_conv(int slot, Value x, Value w, Value taps);
    int add_recurrent_slot(int64_t heads, int64_t key_dim, int64_t value_dim, std::string label);
    Value gated_delta(int slot, Value q, Value k, Value v, Value g, Value beta, float qk_l2norm_eps);
    // A buffer's rows (see above): x f32 of `shape` but along `axis`, place [3] i32 (x's first row, rows, the
    // buffer's first row); and `rows` rows from at [1] i32.
    Value buffer_write(const std::string& label, Dims shape, int axis, Value x, Value place);
    Value buffer_read(const std::string& label, Dims shape, int axis, int64_t rows, Value at);
    // Row-indexed exact buffers (axis 0, kept across release_scratch, allowed in segmented graphs when R is kT):
    // x [R, ...] f32 and rows [R] i32 (rows[r] < 0 dropped).
    Value buffer_scatter(const std::string& label, Dims shape, Value x, Value rows);
    Value buffer_gather(const std::string& label, Dims shape, Value rows);
    Value div(Value a, Value b);
    Value softmax(Value x);
    std::pair<Value, Value> topk(Value x, int64_t k);  // (values, indices)
    Value reduce_sum(Value x, int axis);
    Value expert_matmul(Value x, Value w, Value idx);
    Value sign_matmul(Value x, Value signs, Value scales);
    Value prev_row(Value x);
    Value concat(const std::vector<Value>& parts, int axis);
    // `bias` may be an invalid Value (none).
    MhcMaps mhc_route(Value z, Value bias, int64_t streams, int iterations);
    // `bias` may be an invalid Value (none).
    Value conv2d(Value x, Value w, Value bias, const Conv2dAttrs& attrs);
    // Snake over `axis` (the channels: 1 of an [N, C, H, W] map), alpha and beta [C].
    Value snake(Value x, Value alpha, Value beta, int axis);
    // 1-layer bidirectional LSTM over x [T, I] -> [T, 2H] (PyTorch gate order i, f, g, o).
    Value bilstm(Value x, Value w_ih, Value w_hh, Value b_ih, Value b_hh, Value w_ih_r, Value w_hh_r, Value b_ih_r,
                 Value b_hh_r);
    // A token of each row of logits [R, N], draws [R, 4] (see Sample).
    Value sample(Value logits, Value draws);
    // Each row's candidates of logits [R, N] (R may be kT), draws [R, 4] (see Candidates).
    struct CandidateValues {
        Value values, indices, sums, drawn;
    };
    CandidateValues candidates(Value logits, Value draws, int64_t k);
    // Qwen Sparse Attention over a KV slot's keys and values and the indexer keys of another slot (see above); with
    // `at` (a slot of the rows' rotary positions) and `pair_axes`, the group keys rotate at positions on several axes.
    Value sparse_attention(Value q, Value k_all, Value v_all, Value iq, Value ik, Value iv, Value key_norm,
                           Value inv_freq, const SparseAttentionAttrs& attrs, Value at = {}, Value pair_axes = {});
    Value gated_stream_read(Value u, Value x, float scale);
    Value gated_stream_write(Value r, Value v, Value y, float scale, float gain);
    Value stream_mix(Value m, Value x);
    // m @ x plus the outer product of a and y: out[..., p, :] += a[..., p] y[..., :].
    Value stream_mix(Value m, Value x, Value a, Value y);

    void output(const std::string& name, Value v);

    // Label scope for the nodes created while it is alive: Graph::Scope s(g, "layers.3");
    class Scope {
    public:
        Scope(Graph& g, std::string_view name);
        ~Scope();
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

    private:
        Graph& g_;
        size_t prev_size_;
    };

    // Inspection.
    const std::vector<Node>& nodes() const { return nodes_; }
    const Node& node(Value v) const;
    const TensorType& type(Value v) const;
    const std::vector<GraphOutput>& outputs() const { return outputs_; }
    const std::vector<KvSlot>& kv_slots() const { return kv_slots_; }
    const std::vector<ConvSlot>& conv_slots() const { return conv_slots_; }
    const std::vector<RecurrentSlot>& recurrent_slots() const { return recurrent_slots_; }
    bool stateful() const { return !kv_slots_.empty() || !conv_slots_.empty() || !recurrent_slots_.empty(); }
    // True when some state cannot be cut back to a prefix (conv or recurrent slots).
    bool has_fixed_state() const { return !conv_slots_.empty() || !recurrent_slots_.empty(); }
    std::vector<Value> inputs() const;  // Input nodes in creation order

    // Runs may carry the next tokens of several sequences, a segment of rows each (Session::run with segments): one
    // decode step of several requests. Such a run gives what running each segment alone on its sequence gives, its
    // outputs' rows one segment after another, which holds when the rows stay independent. validate() checks it: every
    // input and output has the token axis (kT) first, no value has it elsewhere (so no matmul reads across it), and no
    // op reads across it otherwise: no PrevRow or KvRead; no Slice or ReduceSum on it, nor a reduction over a last
    // axis that is it; no Gather from a table of the step's rows; attention only causal over the keys and values of a
    // KvCache of the graph, which feed nothing else. The stateful ops then act on each segment with its sequence's
    // state.
    void allow_segments() { segmented_ = true; }
    bool segmented() const { return segmented_; }

    // Every run of the graph feeds at least this many tokens (T >= min_tokens): a backend may plan its kT values for
    // long steps (keep them in f16 between matrix-engine kernels, as it does a static shape's). A run with fewer is
    // refused. 1 by default.
    void set_min_tokens(int64_t tokens);
    int64_t min_tokens() const { return min_tokens_; }

    // Checks graph-level invariants (outputs exist, every slot appended exactly once, unique names; a graph that
    // allows segments, the rules above). Throws.
    void validate() const;

    // A copy built node by node, with the same slots: after each node is copied, `after(copy, node, value)` gives the
    // value that later nodes and outputs read in place of the node's first output (`value`, or ops it adds to `copy`
    // reading it). Nodes keep their labels; ops `after` adds take the node's.
    using Rewrite = std::function<Value(Graph& copy, const Node& node, Value value)>;
    Graph rewritten(const Rewrite& after) const;
    // A copy with only what `outputs` (values of this graph) need: the nodes they read, directly or not, and the slots
    // those nodes keep state in, renumbered; no other output, and no segments. With `weights`, each Weight node takes
    // the dtype `weights` stores it in (the shape must match): a graph built over a checkpoint, run over a store where
    // some weights are already quantized (calibrating a quantizer layer after layer). With `from`, the computed values
    // of nodes before it that the copy needs become inputs named cut_input(value) of their type (inputs, weights and
    // constants stay what they are): the rest of a run that an earlier copy began, fed what that copy gave.
    Graph extracted(const std::vector<GraphOutput>& outputs, const WeightStore* weights = nullptr,
                    int32_t from = 0) const;
    static std::string cut_input(Value v);
    // Per node, whether its outputs come from weights and constants alone (no input, slot or buffer upstream): the
    // same every run. Weight and Constant nodes are; Input nodes are not.
    std::vector<char> weight_only() const;
    // A graph of the computed nodes `nodes` of this one (ascending; none a leaf or weight_only) giving `outputs`
    // (values of those nodes, or leaves and weight_only values): the leaves they read and the weight_only values they
    // read are copied (their nodes, with what those read); every other value they read becomes an input named
    // cut_input(value) of its type. The slots of the nodes, renumbered; segments and min_tokens kept. A part of every
    // run (a pipeline split: backend/split), fed the values the parts before it computed.
    Graph part(std::span<const int32_t> nodes, const std::vector<GraphOutput>& outputs) const;
    // Human-readable listing, one node per line.
    std::string dump() const;

private:
    Value add_node(OpKind kind, std::vector<Value> inputs, Attrs attrs, std::vector<TensorType> outputs,
                   std::string_view what = {});
    Value elementwise_binary(OpKind kind, Value a, Value b);
    Value elementwise_unary(OpKind kind, Value x, Attrs attrs);
    std::string where(Value v) const;  // "node 12 (layers.3.attn.q_proj: MatMul)"
    void validate_segments() const;    // the rules of allow_segments()

    std::vector<Node> nodes_;
    std::vector<GraphOutput> outputs_;
    std::vector<KvSlot> kv_slots_;
    std::vector<ConvSlot> conv_slots_;
    std::vector<RecurrentSlot> recurrent_slots_;
    std::string scope_;
    bool segmented_ = false;
    int64_t min_tokens_ = 1;
};

}  // namespace xs::graph
