// Attention with one key / value head and head_dim 256 on the matrix engines (π0.5's prefix and action expert: eight
// query heads share the head): out[t, h] = softmax_j(scale * q[t, h] . k[j] + key_bias[j]) v[j], not causal.
//
// The T * Hq query rows (row t * Hq + h of q [T, Hq, 256]) all see the same keys: one attention of that many rows. A
// work-group of 4 sub-groups owns 32 rows; per block of 64 keys:
//  - scores: sub-group g computes S^T [its 16 keys x 32 rows] = K Q^T, K tiles by 2D block loads (the A operand), Q
//    staged once per work-group in local memory as packed B tiles. Lane = query row, so a row's maximum and sum are
//    the lane's own.
//  - the four sub-groups' row maxima meet in local memory (barrier 1); P = exp2(s - max), in [0, 1], goes there in
//    f16 as contiguous 8 x 16 A tiles (barrier 2); O is rescaled only where a row's maximum moved.
//  - O [32 rows x its 64 columns] += P [32 x 64] V [64 x 64]: 16 accumulators, every V tile feeding 4 DPAS (a
//    sub-group of 8 rows over the whole head fed one, which is why the flash kernel stops at head_dim 128).
// Loads are issued a step ahead by hand (IGC places a 2D block load just before its DPAS). One P and one maxima buffer
// suffice: a block writes them only after its barrier 1, which every sub-group reaches after its PV reads, so a
// work-group holds 20.5 KB of local memory and six share an Xe core. Few rows (the 50 action tokens): the keys are
// split between work-groups so that one wave of them fills the device, each writes its rows' partial [O, max, sum]
// and mqa_combine merges them. Scores stay in f32 in log2 units (exp2 is the hardware's exponential).
//
// Keys come in two parts (KvSecond: the expert's own keys after the prefix's): k1 / v1 [n1, 256], k2 / v2 [n2, 256].
// Every loop of fixed count is unrolled: IGC 2.43 left arrays of tiles in private memory behind rolled loops.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>

#include "backend/sycl/attention/sycl_attention.h"
#include "backend/sycl/core/sycl_xmx.h"
#include "util/error.h"

namespace xs::sycl_be {
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace mxi = sycl::ext::intel::experimental::matrix;
namespace intelex = sycl::ext::intel::experimental;

constexpr int kSg = 16;  // the matrix engines' sub-group size (Xe2 and later)
constexpr int kTm = 8;
constexpr int kTn = 16;
constexpr int kTk = 16;
constexpr int kD = 256;  // head_dim
constexpr int kBc = 64;  // keys per block
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kNegInf = -std::numeric_limits<float>::infinity();
constexpr float kLazy = 8.0f;  // lazy rescale threshold (log2 units): P <= 2^8 stays far inside f16 range

using Acc = mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, kTm, kTn>;
using TileA = mx::joint_matrix<sycl::sub_group, half, mx::use::a, kTm, kTk, mx::layout::row_major>;
using TileV = mx::joint_matrix<sycl::sub_group, half, mx::use::b, kTk, kTn, mx::layout::row_major>;
using TileQ = mx::joint_matrix<sycl::sub_group, half, mx::use::b, kTk, kTn, mx::layout::ext_intel_packed>;

int64_t ceil_div(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

template <typename T>
auto local_ptr(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
}

template <typename T>
auto global_ptr(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
}

// Work-group barrier that only fences local memory: every exchange between sub-groups goes through SLM.
inline void wg_barrier(const sycl::nd_item<1>& it) {
    it.barrier(sycl::access::fence_space::local_space);
}

// f(x, i) over an accumulator's elements; a lane holds one column, its element i is row i.
template <typename F>
inline void for_rows(sycl::sub_group sg, Acc& c, F&& f) {
    int i = 0;
    mxi::joint_matrix_apply(sg, c, [&](float& x, size_t, size_t) {
        f(x, i);
        ++i;
    });
}

template <typename OT>
struct MqaArgs {
    const half* q;
    const half* k1;
    const half* v1;
    int64_t n1;
    const half* k2;
    const half* v2;
    int64_t n2;
    const float* bias;
    OT* out;
    float* part;       // [split, tail_rows, D] unnormalized
    float* ml;         // [split, tail_rows, 2]: reference maximum (log2 units), denominator
    int64_t rows;      // T * Hq
    int64_t unsplit;   // leading work-groups (= row blocks) that own all keys
    int64_t split;     // key splits of every remaining (tail) row block
    int64_t tail_row0; // first row of the tail row blocks
    int64_t tail_rows; // rows - tail_row0
    int64_t blocks1;   // key blocks of the first part
    int64_t blocks;
    float qk2;  // scale * log2(e)
};

template <typename OT>
struct MqaKernel {
    static constexpr int kSgs = 4;            // sub-groups a work-group
    static constexpr int kRows = 32;          // query rows a work-group
    static constexpr int kLt = kRows / 16;    // 16-row lane tiles of S^T
    static constexpr int kMt = kRows / kTm;   // 8-row tiles of O
    static constexpr int kKeys = kBc / kSgs;  // keys a sub-group scores per block
    static constexpr int kKt = kKeys / kTm;   // 8-key A tiles of K
    static constexpr int kCols = kD / kSgs;   // columns of O a sub-group accumulates
    static constexpr int kDt = kCols / kTn;
    static constexpr int kPk = kBc / kTk;  // 16-key steps of P V
    static constexpr int kPHalves = kRows * kBc;
    static constexpr int kQHalves = kLt * 16 * kD;
    static constexpr int kSlmFloats = kPHalves / 2 + kSgs * kRows + kQHalves / 2;
    static_assert(kKeys == kSg, "a sub-group's keys are its lanes (the key bias)");

    MqaArgs<OT> a;
    sycl::local_accessor<float, 1> slm;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int g = static_cast<int>(sg.get_group_linear_id());
        const auto wgid = static_cast<int64_t>(it.get_group(0));
        int64_t rb = wgid;
        int64_t sp = 0;
        int64_t nsplit = 1;
        if (wgid >= a.unsplit) {
            const int64_t idx = wgid - a.unsplit;
            rb = a.unsplit + idx / a.split;
            sp = idx % a.split;
            nsplit = a.split;
        }
        const int64_t r0 = rb * kRows;
        float* base = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        half* pbuf = reinterpret_cast<half*>(base);                 // P: tiles (mt, step) of 8 x 16
        float* smax = base + kPHalves / 2;                          // [kSgs][kRows] maxima, then sums
        half* qslm = reinterpret_cast<half*>(smax + kSgs * kRows);  // Q^T as packed B tiles (lane tile, k step)

        // Q^T: lane tile c, k step kk is the 16 x 16 block of rows r0 + 16 c.., columns 16 kk.., packed in K pairs.
        auto* qw = reinterpret_cast<uint32_t*>(qslm);
        #pragma unroll
        for (int c = 0; c < kLt; ++c) {
            const int64_t row = r0 + c * 16 + lane;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int kk = g * 4 + t;
                sycl::vec<uint32_t, 8> w(0u);
                if (row < a.rows) w = *reinterpret_cast<const sycl::vec<uint32_t, 8>*>(a.q + row * kD + kk * kTk);
                #pragma unroll
                for (int p = 0; p < 8; ++p)
                    qw[(c * 16 + kk) * 128 + p * 16 + lane] = w[p];
            }
        }
        wg_barrier(it);

        const int64_t per = ceil_div(a.blocks, nsplit);
        const int64_t b_begin = std::min(a.blocks, sp * per);
        const int64_t b_end = std::min(a.blocks, b_begin + per);

        float m_old[kLt];
        float ls[kLt];
        #pragma unroll
        for (int c = 0; c < kLt; ++c) {
            m_old[c] = kNegInf;
            ls[c] = 0.0f;
        }
        Acc o[kMt][kDt];
        #pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
            #pragma unroll
            for (int dt = 0; dt < kDt; ++dt)
                mx::joint_matrix_fill(sg, o[mt][dt], 0.0f);
        }

        for (int64_t b = b_begin; b < b_end; ++b) {
            const bool first = b < a.blocks1;
            const half* kp = first ? a.k1 : a.k2;
            const half* vp = first ? a.v1 : a.v2;
            const int64_t n = first ? a.n1 : a.n2;
            const int64_t kb = first ? b * kBc : (b - a.blocks1) * kBc;  // the block's first key in its part
            const int64_t jb = first ? kb : a.n1 + kb;                   // ... and among all keys
            const auto kg = global_ptr(kp);
            const auto vg = global_ptr(vp);
            const int64_t k0 = kb + g * kKeys;  // this sub-group's first key

            // Issue the key bias before the S loop so its latency hides behind QK^T.
            const int64_t key = k0 + lane;
            const float bias = key < n ? (a.bias != nullptr ? a.bias[jb + g * kKeys + lane] * kLog2e : 0.0f) : kNegInf;

            // S^T = K Q^T over keys [k0, k0 + 16) and rows [r0, r0 + 32)
            Acc st[kKt][kLt];
            #pragma unroll
            for (int kt = 0; kt < kKt; ++kt) {
                #pragma unroll
                for (int c = 0; c < kLt; ++c)
                    mx::joint_matrix_fill(sg, st[kt][c], 0.0f);
            }
            {
                // K tiles (global) are prefetched two steps ahead; Q tiles (SLM) one step ahead.
                TileA ka[3][kKt];
                TileQ qb[2][kLt];
                const auto load_k = [&](int kk, int buf) {
                    #pragma unroll
                    for (int kt = 0; kt < kKt; ++kt) {
                        mxi::joint_matrix_load_checked(sg, ka[buf][kt], kg, kD, static_cast<size_t>(n), kD,
                                                       static_cast<size_t>(k0 + kt * kTm),
                                                       static_cast<size_t>(kk * kTk));
                    }
                };
                const auto load_q = [&](int kk, int buf) {
                    #pragma unroll
                    for (int c = 0; c < kLt; ++c) {
                        mx::joint_matrix_load(sg, qb[buf][c], local_ptr(qslm + (c * 16 + kk) * 256), 32);
                    }
                };
                load_k(0, 0);
                load_k(1, 1);
                load_q(0, 0);
                #pragma unroll
                for (int kk = 0; kk < kD / kTk; ++kk) {
                    if (kk + 2 < kD / kTk) load_k(kk + 2, (kk + 2) % 3);
                    if (kk + 1 < kD / kTk) load_q(kk + 1, (kk + 1) & 1);
                    #pragma unroll
                    for (int kt = 0; kt < kKt; ++kt) {
                        #pragma unroll
                        for (int c = 0; c < kLt; ++c) {
                            mx::joint_matrix_mad(sg, st[kt][c], ka[kk % 3][kt], qb[kk & 1][c], st[kt][c]);
                        }
                    }
                }
            }
            // scores in log2 units with the key's bias; this sub-group's row maxima
            float mloc[kLt];
            #pragma unroll
            for (int c = 0; c < kLt; ++c)
                mloc[c] = kNegInf;
            #pragma unroll
            for (int kt = 0; kt < kKt; ++kt) {
                float bk[kTm];
                #pragma unroll
                for (int i = 0; i < kTm; ++i)
                    bk[i] = sycl::select_from_group(sg, bias, kt * kTm + i);
                #pragma unroll
                for (int c = 0; c < kLt; ++c) {
                    for_rows(sg, st[kt][c], [&](float& x, int i) {
                        x = x * a.qk2 + bk[i];
                        mloc[c] = sycl::fmax(mloc[c], x);
                    });
                }
            }
            #pragma unroll
            for (int c = 0; c < kLt; ++c)
                smax[g * kRows + c * 16 + lane] = mloc[c];
            wg_barrier(it);
            float m_new[kLt];
            float alpha[kLt];
            bool rescale = false;
            #pragma unroll
            for (int c = 0; c < kLt; ++c) {
                float mb = smax[c * 16 + lane];
                #pragma unroll
                for (int s = 1; s < kSgs; ++s)
                    mb = sycl::fmax(mb, smax[s * kRows + c * 16 + lane]);
                // Lazy rescale: only move reference max when block max exceeds it by > kLazy.
                const bool upd = mb > m_old[c] + kLazy;
                alpha[c] = upd ? sycl::native::exp2(m_old[c] - mb) : 1.0f;
                m_new[c] = upd ? mb : m_old[c];
                rescale = rescale || upd;
                m_old[c] = m_new[c];
                ls[c] *= alpha[c];
            }
            // P = exp2(s - ref) to local memory in f16 (<= 2^kLazy)
            #pragma unroll
            for (int kt = 0; kt < kKt; ++kt) {
                #pragma unroll
                for (int c = 0; c < kLt; ++c) {
                    sycl::vec<half, 8> pv;
                    const float mc = m_new[c];
                    for_rows(sg, st[kt][c], [&](float& x, int i) {
                        const float p = mc == kNegInf ? 0.0f : sycl::native::exp2(x - mc);
                        ls[c] += p;
                        pv[i] = static_cast<half>(p);
                    });
                    const int row = c * 16 + lane;
                    const int col = g * kKeys + kt * kTm;
                    *reinterpret_cast<sycl::vec<half, 8>*>(pbuf + ((row / kTm) * kPk + col / kTk) * 128 +
                                                           (row % kTm) * kTk + col % kTk) = pv;
                }
            }
            // Issue the first V tile load before rescale + barrier so it overlaps them.
            TileV vb[2][kDt];
            const auto load_v = [&](int kt, int buf) {
                #pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    const int64_t row = kb + kt * kTk;
                    const int64_t col = g * kCols + dt * kTn;
                    mxi::joint_matrix_load_checked(sg, vb[buf][dt], vg, kD, static_cast<size_t>(n), kD,
                                                   static_cast<size_t>(row), static_cast<size_t>(col));
                }
            };
            load_v(0, 0);
            if (sycl::any_of_group(sg, rescale)) {
                #pragma unroll
                for (int mt = 0; mt < kMt; ++mt) {
                    float al[kTm];
                    #pragma unroll
                    for (int i = 0; i < kTm; ++i)
                        al[i] = sycl::select_from_group(sg, alpha[mt / 2], (mt % 2) * kTm + i);
                    #pragma unroll
                    for (int dt = 0; dt < kDt; ++dt)
                        for_rows(sg, o[mt][dt], [&](float& x, int i) { x *= al[i]; });
                }
            }
            wg_barrier(it);
            // O [32 x 64 columns] += P [32 x 64 keys] V [64 keys x 64 columns].
            {
                TileA pa[kMt];
                #pragma unroll
                for (int kt = 0; kt < kPk; ++kt) {
                    if (kt + 1 < kPk) load_v(kt + 1, (kt + 1) & 1);
                    #pragma unroll
                    for (int mt = 0; mt < kMt; ++mt) {
                        mx::joint_matrix_load(sg, pa[mt], local_ptr(pbuf + (mt * kPk + kt) * 128), kTk);
                    }
                    #pragma unroll
                    for (int mt = 0; mt < kMt; ++mt) {
                        #pragma unroll
                        for (int dt = 0; dt < kDt; ++dt) {
                            mx::joint_matrix_mad(sg, o[mt][dt], pa[mt], vb[kt & 1][dt], o[mt][dt]);
                        }
                    }
                }
            }
        }
        // the rows' denominators: the four sub-groups' sums (the maxima buffer, once every sub-group has read it)
        wg_barrier(it);
        #pragma unroll
        for (int c = 0; c < kLt; ++c)
            smax[g * kRows + c * 16 + lane] = ls[c];
        wg_barrier(it);
        float l[kLt];
        #pragma unroll
        for (int c = 0; c < kLt; ++c) {
            l[c] = 0.0f;
            #pragma unroll
            for (int s = 0; s < kSgs; ++s)
                l[c] += smax[s * kRows + c * 16 + lane];
        }
        if (nsplit == 1) {
            #pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
                const int64_t row0 = r0 + mt * kTm;
                if (row0 >= a.rows) break;
                float inv[kTm];
                #pragma unroll
                for (int i = 0; i < kTm; ++i) {
                    const float li = sycl::select_from_group(sg, l[mt / 2], (mt % 2) * kTm + i);
                    inv[i] = li > 0.0f ? 1.0f / li : 0.0f;
                }
                #pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    OT* dst = a.out + row0 * kD + g * kCols + dt * kTn;
                    if constexpr (std::is_same_v<OT, float>) {
                        for_rows(sg, o[mt][dt], [&](float& x, int i) { x *= inv[i]; });
                        mx::joint_matrix_store(sg, o[mt][dt], global_ptr(dst), kD, mx::layout::row_major);
                    } else {  // element i of lane l: row i, column l
                        for_rows(sg, o[mt][dt],
                                 [&](float& x, int i) { dst[i * kD + lane] = static_cast<OT>(x * inv[i]); });
                    }
                }
            }
            return;
        }
        const int64_t trow0 = r0 - a.tail_row0;
        float* dst = a.part + (sp * a.tail_rows + trow0) * kD + g * kCols;
        #pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
            const int64_t row0 = r0 + mt * kTm;
            if (row0 >= a.rows) break;
            #pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                mx::joint_matrix_store(sg, o[mt][dt], global_ptr(dst + mt * kTm * kD + dt * kTn), kD,
                                       mx::layout::row_major);
            }
        }
        if (g == 0) {
            #pragma unroll
            for (int c = 0; c < kLt; ++c) {
                const int64_t r = r0 + c * 16 + lane;
                if (r < a.rows) {
                    const int64_t tr = r - a.tail_row0;
                    a.ml[(sp * a.tail_rows + tr) * 2] = m_old[c];
                    a.ml[(sp * a.tail_rows + tr) * 2 + 1] = l[c];
                }
            }
        }
    }
};

// out[r] = sum_s w_s part[s, r] / sum_s w_s l_s with w_s = exp2(m_s - max_s m_s); a row no key reaches is zero.
// One online pass over the splits, loads batched four at a time.
template <typename OT>
void mqa_combine(sycl::queue& q, const float* part, const float* ml, OT* out, int64_t rows, int64_t split) {
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * 64, 64), [=](sycl::nd_item<1> it) {
        const auto r = static_cast<int64_t>(it.get_group(0));
        const int d = static_cast<int>(it.get_local_id(0)) * 4;
        float mm = kNegInf;
        float den = 0.0f;
        sycl::float4 acc(0.0f);
        for (int64_t s0 = 0; s0 < split; s0 += 4) {
            sycl::float2 mlv[4];
            sycl::float4 pv[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t s = std::min<int64_t>(s0 + j, split - 1);
                mlv[j] = *reinterpret_cast<const sycl::float2*>(ml + (s * rows + r) * 2);
                pv[j] = *reinterpret_cast<const sycl::float4*>(part + (s * rows + r) * kD + d);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (s0 + j < split) {
                    const float mj = mlv[j].x();
                    const float mn = sycl::fmax(mm, mj);
                    if (mn != kNegInf) {
                        const float ca = mm == kNegInf ? 0.0f : sycl::native::exp2(mm - mn);
                        const float cw = mj == kNegInf ? 0.0f : sycl::native::exp2(mj - mn);
                        acc = ca * acc + cw * pv[j];
                        den = den * ca + cw * mlv[j].y();
                        mm = mn;
                    }
                }
            }
        }
        const sycl::float4 o = den > 0.0f ? acc / den : sycl::float4(0.0f);
        if constexpr (std::is_same_v<OT, float>) {
            *reinterpret_cast<sycl::float4*>(out + r * kD + d) = o;
        } else {
            *reinterpret_cast<sycl::vec<half, 4>*>(out + r * kD + d) = o.convert<half>();
        }
    });
}

// ---- Discrete-GPU Xe2 fast path: 2x4 sub-group layout (32 query rows/WG, Bc=128 keys/block, 9 KB conflict-free
// stride-17 SLM, LSC 2D m32k16 + transpose_u32_k8 + vnni_k16n16v2 double-buffered loads) ----

namespace dgpu_mqa {

constexpr int kBc = 128;
constexpr int kSgRows = 2;
constexpr int kSgCols = 4;
constexpr int kSgs = kSgRows * kSgCols;                // 8 sub-groups (128 work-items / WG)
constexpr int kRowsPerSg = 16;                         // 1 lane-tile per sub-group
constexpr int kRows = kSgRows * kRowsPerSg;            // 32 query rows / WG
constexpr int kMt = kRowsPerSg / 8;                    // 2 (8-row DPAS A tiles per SG)
constexpr int kKeys = kBc / kSgCols;                   // 32 keys per SG in QK^T
constexpr int kKt = kKeys / 8;                         // 4 (8-key DPAS A tiles of K)
constexpr int kCols = kD / kSgCols;                    // 64 output cols per SG in PV
constexpr int kDt = kCols / 16;                        // 4 (16-col DPAS B tiles of V)
constexpr int kPk = kBc / 16;                          // 8 (16-key steps in PV)
constexpr int kPRowPairs = kRowsPerSg / 2;             // 8 row-pairs per SG row-group
constexpr int kPStride = 17;                           // 16 keys + 1 dword pad (0 bank conflicts)
constexpr int kPUintsPerRowGrp = kPk * kPRowPairs * kPStride;  // 1088 uint32
constexpr int kPUints = kSgRows * kPUintsPerRowGrp;            // 2176 uint32 = 8704 bytes
constexpr int kSmaxFloats = kSgRows * kSgCols * kSg;           // 128 floats = 512 bytes
constexpr int kSlmFloats = kPUints + kSmaxFloats;              // 2304 floats = 9216 bytes (9 KB)

struct Int8x2 {
    int8_v lo;
    int8_v hi;
};

struct Short8x4 {
    short8_v v0;
    short8_v v1;
    short8_v v2;
    short8_v v3;
};

inline float8_v dpas_8_8(float8_v acc, short8_v a, int8_v b) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc, a, b);
#else
    (void)a;
    (void)b;
    return acc;
#endif
}

inline ushort32_v block_load_m32k16(long base, int width_m1, int height_m1, int pitch_m1, int x, int y) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(base, width_m1, height_m1, pitch_m1, int2_v{x, y});
#else
    (void)base;
    (void)width_m1;
    (void)height_m1;
    (void)pitch_m1;
    (void)x;
    (void)y;
    return ushort32_v(0);
#endif
}

inline int8_v block_load_transpose_u32_k8(long base, int width_m1, int height_m1, int pitch_m1, int x_u32, int y) {
#ifdef __SYCL_DEVICE_ONLY__
    const uint8_v raw = __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(base, width_m1, height_m1, pitch_m1,
                                                                               int2_v{x_u32, y});
    return sycl::bit_cast<int8_v>(raw);
#else
    (void)base;
    (void)width_m1;
    (void)height_m1;
    (void)pitch_m1;
    (void)x_u32;
    (void)y;
    return int8_v(0);
#endif
}

inline uint16_v block_load_vnni_k16n16v2(long base, int width_m1, int height_m1, int pitch_m1, int x_u16, int y) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_subgroup_block_read_cacheopts_transform_u16_k16n16v2(base, width_m1, height_m1, pitch_m1,
                                                                             int2_v{x_u16, y}, 4);
#else
    (void)base;
    (void)width_m1;
    (void)height_m1;
    (void)pitch_m1;
    (void)x_u16;
    (void)y;
    return uint16_v(0);
#endif
}

inline uint32_t pack_h2(float a, float b) {
    const h2_v h2{static_cast<_Float16>(a), static_cast<_Float16>(b)};
    return sycl::bit_cast<uint32_t>(h2);
}

template <typename OT>
struct Args {
    const half* q;
    const half* k1;
    const half* v1;
    int64_t n1;
    const half* k2;
    const half* v2;
    int64_t n2;
    const float* bias;
    OT* out;
    float* part;   // [split, rows, 256]
    float* ml;     // [split, rows, 2]: (m_log2, l_sum)
    int64_t rows;  // T * Hq
    int64_t row_blocks;
    int64_t split;
    int64_t blocks1;
    int64_t blocks;
    float qk2;  // scale * log2(e)
};

template <typename OT>
struct Kernel {
    Args<OT> a;
    sycl::local_accessor<float, 1> slm;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int g = static_cast<int>(sg.get_group_linear_id());
        const int sg_r = g >> 2;
        const int sg_c = g & 3;

        const auto wg = static_cast<int64_t>(it.get_group(0));
        const int64_t rb = wg % a.row_blocks;
        const int64_t sp = wg / a.row_blocks;
        const int64_t r0 = rb * kRows;
        const int64_t r_sg = r0 + sg_r * kRowsPerSg;
        const bool sg_has_rows = (r_sg < a.rows);

        float* slm_base = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        uint32_t* p_slm_r = reinterpret_cast<uint32_t*>(slm_base) + sg_r * kPUintsPerRowGrp;
        float* smax_r = slm_base + kPUints + sg_r * (kSgCols * kSg);

        const long q_base = reinterpret_cast<long>(a.q);
        const int q_h_m1 = static_cast<int>(a.rows - 1);
        constexpr int kRowBytesM1 = kD * 2 - 1;  // 511

        const int64_t base_per = a.blocks / a.split;
        const int64_t rem = a.blocks % a.split;
        const int64_t first_big = a.split - rem;
        const int64_t b_begin = (sp < first_big) ? (sp * base_per)
                                                 : (first_big * base_per + (sp - first_big) * (base_per + 1));
        const int64_t b_end = b_begin + base_per + (sp >= first_big ? 1 : 0);

        float m_old = kNegInf;
        float ls = 0.0f;

        float8_v o[kMt][kDt];
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) o[mt][dt] = float8_v(0.0f);
        }

        const bool is_odd = (lane & 1) != 0;
        const int col_base = (lane & 1) * 8;
        const int lane_half = lane >> 1;
        const int v_col0 = sg_c * kCols;
        const int v_col1 = v_col0 + 32;

        for (int64_t b = b_begin; b < b_end; ++b) {
            const bool first = b < a.blocks1;
            const half* kp = first ? a.k1 : a.k2;
            const half* vp = first ? a.v1 : a.v2;
            const int64_t n = first ? a.n1 : a.n2;
            const int64_t kb = first ? b * kBc : (b - a.blocks1) * kBc;
            const int64_t jb = first ? kb : a.n1 + kb;
            const int64_t k0 = kb + sg_c * kKeys;
            const long k_base = reinterpret_cast<long>(kp);
            const long v_base = reinterpret_cast<long>(vp);
            const int kv_h_m1 = static_cast<int>(n - 1);

            float8_v st[kKt];
            float mloc = kNegInf;

            const bool do_qkt = sg_has_rows && (k0 < n);
            if (do_qkt) {
#pragma unroll
                for (int kt = 0; kt < kKt; ++kt) st[kt] = float8_v(0.0f);

                ushort32_v k_cur = block_load_m32k16(k_base, kRowBytesM1, kv_h_m1, kRowBytesM1, 0, static_cast<int>(k0));
                int8_v q_cur =
                    block_load_transpose_u32_k8(q_base, kRowBytesM1, q_h_m1, kRowBytesM1, 0, static_cast<int>(r_sg));

#pragma unroll 1
                for (int kk = 0; kk < kD / 16; kk += 2) {
                    const ushort32_v k_nxt = block_load_m32k16(k_base, kRowBytesM1, kv_h_m1, kRowBytesM1, (kk + 1) * 16,
                                                               static_cast<int>(k0));
                    const int8_v q_nxt = block_load_transpose_u32_k8(q_base, kRowBytesM1, q_h_m1, kRowBytesM1,
                                                                     (kk + 1) * 8, static_cast<int>(r_sg));

                    const Short8x4 ka0 = sycl::bit_cast<Short8x4>(k_cur);
                    st[0] = dpas_8_8(st[0], ka0.v0, q_cur);
                    st[1] = dpas_8_8(st[1], ka0.v1, q_cur);
                    st[2] = dpas_8_8(st[2], ka0.v2, q_cur);
                    st[3] = dpas_8_8(st[3], ka0.v3, q_cur);

                    if (kk + 2 < kD / 16) {
                        k_cur = block_load_m32k16(k_base, kRowBytesM1, kv_h_m1, kRowBytesM1, (kk + 2) * 16,
                                                  static_cast<int>(k0));
                        q_cur = block_load_transpose_u32_k8(q_base, kRowBytesM1, q_h_m1, kRowBytesM1, (kk + 2) * 8,
                                                            static_cast<int>(r_sg));
                    }

                    const Short8x4 ka1 = sycl::bit_cast<Short8x4>(k_nxt);
                    st[0] = dpas_8_8(st[0], ka1.v0, q_nxt);
                    st[1] = dpas_8_8(st[1], ka1.v1, q_nxt);
                    st[2] = dpas_8_8(st[2], ka1.v2, q_nxt);
                    st[3] = dpas_8_8(st[3], ka1.v3, q_nxt);
                }

                if (a.bias == nullptr && k0 + kKeys <= n) {
#pragma unroll
                    for (int kt = 0; kt < kKt; ++kt) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float x = st[kt][i] * a.qk2;
                            st[kt][i] = x;
                            mloc = sycl::fmax(mloc, x);
                        }
                    }
                } else {
                    const int64_t key_lo = k0 + lane;
                    const int64_t key_hi = k0 + 16 + lane;
                    const float b_lo =
                        (key_lo < n) ? (a.bias != nullptr ? a.bias[jb + sg_c * kKeys + lane] * kLog2e : 0.0f) : kNegInf;
                    const float b_hi = (key_hi < n)
                                           ? (a.bias != nullptr ? a.bias[jb + sg_c * kKeys + 16 + lane] * kLog2e : 0.0f)
                                           : kNegInf;

#pragma unroll
                    for (int kt = 0; kt < kKt; ++kt) {
                        const float b_src = (kt < 2) ? b_lo : b_hi;
                        const int base_idx = (kt & 1) * 8;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float bk = sycl::select_from_group(sg, b_src, base_idx + i);
                            const float x = st[kt][i] * a.qk2 + bk;
                            st[kt][i] = x;
                            mloc = sycl::fmax(mloc, x);
                        }
                    }
                }
            }

            smax_r[sg_c * kSg + lane] = mloc;
            sycl::group_barrier(it.get_group());

            float m_new = m_old;
            float alpha = 1.0f;
            if (sg_has_rows) {
                float mb = smax_r[lane];
                mb = sycl::fmax(mb, smax_r[16 + lane]);
                mb = sycl::fmax(mb, smax_r[32 + lane]);
                mb = sycl::fmax(mb, smax_r[48 + lane]);
                m_new = sycl::fmax(m_old, mb);
                alpha = (m_old == kNegInf || m_new == kNegInf) ? 1.0f : sycl::native::exp2(m_old - m_new);
                m_old = m_new;
                ls *= alpha;
            }

            if (do_qkt) {
                const bool valid_m = (m_new != kNegInf);
#pragma unroll
                for (int kt_pair = 0; kt_pair < 2; ++kt_pair) {
                    const int kstep = sg_c * 2 + kt_pair;
                    if (kb + kstep * 16 >= n) break;
                    const int kt_lo = kt_pair * 2;
                    const int kt_hi = kt_lo + 1;

                    uint32_t my_lo[4];
                    uint32_t my_hi[4];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float p0 = valid_m ? sycl::native::exp2(st[kt_lo][2 * p] - m_new) : 0.0f;
                        const float p1 = valid_m ? sycl::native::exp2(st[kt_lo][2 * p + 1] - m_new) : 0.0f;
                        ls += p0 + p1;
                        my_lo[p] = pack_h2(p0, p1);
                    }
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float p0 = valid_m ? sycl::native::exp2(st[kt_hi][2 * p] - m_new) : 0.0f;
                        const float p1 = valid_m ? sycl::native::exp2(st[kt_hi][2 * p + 1] - m_new) : 0.0f;
                        ls += p0 + p1;
                        my_hi[p] = pack_h2(p0, p1);
                    }

                    uint32_t* dst_row = p_slm_r + (kstep * kPRowPairs + lane_half) * kPStride + col_base;
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t send = is_odd ? my_lo[p] : my_hi[p];
                        const uint32_t recv = sycl::permute_group_by_xor(sg, send, 1u);
                        const uint32_t ra = is_odd ? recv : my_lo[p];
                        const uint32_t rb = is_odd ? my_hi[p] : recv;
                        dst_row[2 * p] = (ra & 0xFFFFu) | (rb << 16);
                        dst_row[2 * p + 1] = (ra >> 16) | (rb & 0xFFFF0000u);
                    }
                }
            }

            if (sg_has_rows && sycl::any_of_group(sg, alpha != 1.0f)) {
#pragma unroll
                for (int mt = 0; mt < kMt; ++mt) {
                    const int base_idx = mt * 8;
                    float al[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) al[i] = sycl::select_from_group(sg, alpha, base_idx + i);
#pragma unroll
                    for (int dt = 0; dt < kDt; ++dt) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) o[mt][dt][i] *= al[i];
                    }
                }
            }

            sycl::group_barrier(it.get_group());

            if (sg_has_rows) {
                if (kb + kBc <= n) {
                    uint16_v vA01 =
                        block_load_vnni_k16n16v2(v_base, kRowBytesM1, kv_h_m1, kRowBytesM1, v_col0, static_cast<int>(kb));
                    uint16_v vA23 =
                        block_load_vnni_k16n16v2(v_base, kRowBytesM1, kv_h_m1, kRowBytesM1, v_col1, static_cast<int>(kb));

#pragma unroll 1
                    for (int ks = 0; ks < kPk; ks += 2) {
                        const int64_t row_nxt = kb + (ks + 1) * 16;
                        const uint16_v vB01 = block_load_vnni_k16n16v2(v_base, kRowBytesM1, kv_h_m1, kRowBytesM1, v_col0,
                                                                       static_cast<int>(row_nxt));
                        const uint16_v vB23 = block_load_vnni_k16n16v2(v_base, kRowBytesM1, kv_h_m1, kRowBytesM1, v_col1,
                                                                       static_cast<int>(row_nxt));

                        {
                            const uint32_t* p0 = p_slm_r + ks * kPRowPairs * kPStride + lane;
                            const uint32_t* p1 = p0 + 4 * kPStride;
                            const short8_v pa0 =
                                sycl::bit_cast<short8_v>(uint4_v{p0[0], p0[kPStride], p0[2 * kPStride], p0[3 * kPStride]});
                            const short8_v pa1 =
                                sycl::bit_cast<short8_v>(uint4_v{p1[0], p1[kPStride], p1[2 * kPStride], p1[3 * kPStride]});
                            const Int8x2 vb01 = sycl::bit_cast<Int8x2>(vA01);
                            const Int8x2 vb23 = sycl::bit_cast<Int8x2>(vA23);

                            o[0][0] = dpas_8_8(o[0][0], pa0, vb01.lo);
                            o[0][1] = dpas_8_8(o[0][1], pa0, vb01.hi);
                            o[0][2] = dpas_8_8(o[0][2], pa0, vb23.lo);
                            o[0][3] = dpas_8_8(o[0][3], pa0, vb23.hi);
                            o[1][0] = dpas_8_8(o[1][0], pa1, vb01.lo);
                            o[1][1] = dpas_8_8(o[1][1], pa1, vb01.hi);
                            o[1][2] = dpas_8_8(o[1][2], pa1, vb23.lo);
                            o[1][3] = dpas_8_8(o[1][3], pa1, vb23.hi);
                        }

                        if (ks + 2 < kPk) {
                            const int64_t row_nxt2 = kb + (ks + 2) * 16;
                            vA01 = block_load_vnni_k16n16v2(v_base, kRowBytesM1, kv_h_m1, kRowBytesM1, v_col0,
                                                            static_cast<int>(row_nxt2));
                            vA23 = block_load_vnni_k16n16v2(v_base, kRowBytesM1, kv_h_m1, kRowBytesM1, v_col1,
                                                            static_cast<int>(row_nxt2));
                        }

                        {
                            const uint32_t* p0 = p_slm_r + (ks + 1) * kPRowPairs * kPStride + lane;
                            const uint32_t* p1 = p0 + 4 * kPStride;
                            const short8_v pa0 =
                                sycl::bit_cast<short8_v>(uint4_v{p0[0], p0[kPStride], p0[2 * kPStride], p0[3 * kPStride]});
                            const short8_v pa1 =
                                sycl::bit_cast<short8_v>(uint4_v{p1[0], p1[kPStride], p1[2 * kPStride], p1[3 * kPStride]});
                            const Int8x2 vb01 = sycl::bit_cast<Int8x2>(vB01);
                            const Int8x2 vb23 = sycl::bit_cast<Int8x2>(vB23);

                            o[0][0] = dpas_8_8(o[0][0], pa0, vb01.lo);
                            o[0][1] = dpas_8_8(o[0][1], pa0, vb01.hi);
                            o[0][2] = dpas_8_8(o[0][2], pa0, vb23.lo);
                            o[0][3] = dpas_8_8(o[0][3], pa0, vb23.hi);
                            o[1][0] = dpas_8_8(o[1][0], pa1, vb01.lo);
                            o[1][1] = dpas_8_8(o[1][1], pa1, vb01.hi);
                            o[1][2] = dpas_8_8(o[1][2], pa1, vb23.lo);
                            o[1][3] = dpas_8_8(o[1][3], pa1, vb23.hi);
                        }
                    }
                } else {
                    const int kstep_end = static_cast<int>(ceil_div(n - kb, 16));
                    for (int ks = 0; ks < kstep_end; ++ks) {
                        const int64_t row_base = kb + ks * 16;
                        int8_v vb0, vb1, vb2, vb3;
                        if (row_base + 16 <= n) {
                            const Int8x2 v01 = sycl::bit_cast<Int8x2>(block_load_vnni_k16n16v2(
                                v_base, kRowBytesM1, kv_h_m1, kRowBytesM1, v_col0, static_cast<int>(row_base)));
                            const Int8x2 v23 = sycl::bit_cast<Int8x2>(block_load_vnni_k16n16v2(
                                v_base, kRowBytesM1, kv_h_m1, kRowBytesM1, v_col1, static_cast<int>(row_base)));
                            vb0 = v01.lo;
                            vb1 = v01.hi;
                            vb2 = v23.lo;
                            vb3 = v23.hi;
                        } else {
                            auto pack_col = [&](int col) {
                                int8_v v;
#pragma unroll
                                for (int p = 0; p < 8; ++p) {
                                    const int64_t r_even = row_base + 2 * p;
                                    const int64_t r_odd = r_even + 1;
                                    const uint16_t h0 =
                                        (r_even < n) ? *reinterpret_cast<const uint16_t*>(vp + r_even * kD + col) : 0u;
                                    const uint16_t h1 =
                                        (r_odd < n) ? *reinterpret_cast<const uint16_t*>(vp + r_odd * kD + col) : 0u;
                                    v[p] = static_cast<int>(static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16));
                                }
                                return v;
                            };
                            vb0 = pack_col(v_col0 + lane);
                            vb1 = pack_col(v_col0 + 16 + lane);
                            vb2 = pack_col(v_col1 + lane);
                            vb3 = pack_col(v_col1 + 16 + lane);
                        }

                        const uint32_t* p0 = p_slm_r + ks * kPRowPairs * kPStride + lane;
                        const uint32_t* p1 = p0 + 4 * kPStride;
                        const short8_v pa0 =
                            sycl::bit_cast<short8_v>(uint4_v{p0[0], p0[kPStride], p0[2 * kPStride], p0[3 * kPStride]});
                        const short8_v pa1 =
                            sycl::bit_cast<short8_v>(uint4_v{p1[0], p1[kPStride], p1[2 * kPStride], p1[3 * kPStride]});

                        o[0][0] = dpas_8_8(o[0][0], pa0, vb0);
                        o[0][1] = dpas_8_8(o[0][1], pa0, vb1);
                        o[0][2] = dpas_8_8(o[0][2], pa0, vb2);
                        o[0][3] = dpas_8_8(o[0][3], pa0, vb3);
                        o[1][0] = dpas_8_8(o[1][0], pa1, vb0);
                        o[1][1] = dpas_8_8(o[1][1], pa1, vb1);
                        o[1][2] = dpas_8_8(o[1][2], pa1, vb2);
                        o[1][3] = dpas_8_8(o[1][3], pa1, vb3);
                    }
                }
            }
        }

        smax_r[sg_c * kSg + lane] = ls;
        sycl::group_barrier(it.get_group());

        if (!sg_has_rows) return;

        const float l_tot = smax_r[lane] + smax_r[16 + lane] + smax_r[32 + lane] + smax_r[48 + lane];

        if (a.split == 1) {
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
                const int64_t row_base = r_sg + mt * 8;
                if (row_base >= a.rows) break;
                const int base_idx = mt * 8;
                float inv[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float li = sycl::select_from_group(sg, l_tot, base_idx + i);
                    inv[i] = (li > 0.0f) ? (1.0f / li) : 0.0f;
                }
                const bool full_tile = (row_base + 8 <= a.rows);
#pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    OT* dst = a.out + row_base * kD + sg_c * kCols + dt * 16 + lane;
                    if (full_tile) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) dst[i * kD] = static_cast<OT>(o[mt][dt][i] * inv[i]);
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            if (row_base + i < a.rows) dst[i * kD] = static_cast<OT>(o[mt][dt][i] * inv[i]);
                        }
                    }
                }
            }
            return;
        }

        float* part_base = a.part + (sp * a.rows + r_sg) * kD + sg_c * kCols + lane;
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
            const int64_t row_base = r_sg + mt * 8;
            if (row_base >= a.rows) break;
            const bool full_tile = (row_base + 8 <= a.rows);
#pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                float* dst = part_base + mt * 8 * kD + dt * 16;
                if (full_tile) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) dst[i * kD] = o[mt][dt][i];
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (row_base + i < a.rows) dst[i * kD] = o[mt][dt][i];
                    }
                }
            }
        }

        if (sg_c == 0) {
            const int64_t r = r_sg + lane;
            if (r < a.rows) {
                a.ml[(sp * a.rows + r) * 2] = m_old;
                a.ml[(sp * a.rows + r) * 2 + 1] = l_tot;
            }
        }
    }
};

}  // namespace dgpu_mqa

}  // namespace

bool mqa_attention_shape_fits(const AttentionShape& s) {
    const bool plain = !s.causal && s.window == 0 && s.block == 0 && !s.anchored && s.softcap == 0.0f &&
                       s.rel == nullptr && s.sink == nullptr && s.reach == nullptr && s.groups == nullptr;
    // whole 8-row tiles of the T * Hq query rows (the accumulators are stored whole)
    return plain && s.kv_heads == 1 && s.head_dim == kD && s.kv_len > 0 && s.kv_len < (int64_t{1} << 24) &&
           (s.tokens * s.q_heads) % kTm == 0;
}

bool mqa_attention_fits(const AttentionShape& s, const void* q, const void* k, const void* v, const void* k2,
                        const void* v2) {
    const auto aligned = [](const void* p, uintptr_t to) { return reinterpret_cast<uintptr_t>(p) % to == 0; };
    return mqa_attention_shape_fits(s) && aligned(q, 32) && aligned(k, 64) && aligned(v, 64) &&
           (k2 == nullptr || (aligned(k2, 64) && aligned(v2, 64)));
}

int64_t mqa_wave_slots(int64_t compute_units, int64_t local_bytes) {
    const int64_t per_core = std::clamp<int64_t>(local_bytes / (MqaKernel<float>::kSlmFloats * 4), 1, 8);
    return std::max<int64_t>(1, compute_units / 8) * per_core;
}

int64_t mqa_attention_split(const AttentionShape& s, int64_t first_len, int64_t compute_units, int64_t local_bytes) {
    const int64_t row_blocks = ceil_div(s.tokens * s.q_heads, MqaKernel<float>::kRows);
    const int64_t blocks = ceil_div(first_len, kBc) + ceil_div(s.kv_len - first_len, kBc);
    const int64_t slots = mqa_wave_slots(compute_units, local_bytes);
    int64_t t = 1;
    if (row_blocks <= slots) {
        t = std::min<int64_t>(blocks, std::max<int64_t>(1, slots / row_blocks));
    } else {
        const int64_t rem = row_blocks % slots;
        if (rem != 0 && 2 * rem <= slots) {
            t = std::min<int64_t>(blocks, slots / rem);
        }
    }
    if (t >= 2) {
        const int64_t per = ceil_div(blocks, t);
        t = ceil_div(blocks, per);
    }
    return t;
}

size_t mqa_attention_scratch_bytes(const AttentionShape& s, int64_t split) {
    return split > 1 ? static_cast<size_t>(split * s.tokens * s.q_heads * (kD + 2)) * sizeof(float) : 0;
}

struct DevProps {
    sycl::device dev;
    bool discrete = false;
    int64_t cu = 1;
    int64_t local_bytes = 128 * 1024;
    bool valid = false;
};

inline void query_mqa_dev(const sycl::device& d, bool& discrete, int64_t& cu, int64_t& local_bytes) {
    thread_local DevProps cache{};
    if (!cache.valid || cache.dev != d) {
        cache.dev = d;
        cache.discrete = !d.get_info<sycl::info::device::host_unified_memory>();
        cache.cu = static_cast<int64_t>(d.get_info<sycl::info::device::max_compute_units>());
        cache.local_bytes = static_cast<int64_t>(d.get_info<sycl::info::device::local_mem_size>());
        cache.valid = true;
    }
    discrete = cache.discrete;
    cu = cache.cu;
    local_bytes = cache.local_bytes;
}

template <typename OT>
void mqa_attention(sycl::queue& q, const half* qp, const half* k1, const half* v1, int64_t n1, const half* k2,
                   const half* v2, OT* out, const AttentionShape& s, int64_t split, float* scratch) {
    const int64_t n2 = s.kv_len - n1;
    const int64_t rows = s.tokens * s.q_heads;
    bool discrete = false;
    int64_t cu = 1;
    int64_t local_bytes = 128 * 1024;
    query_mqa_dev(q.get_device(), discrete, cu, local_bytes);
    if (discrete && rows > 0) {
        const int64_t blocks1 = n1 > 0 ? ceil_div(n1, dgpu_mqa::kBc) : 0;
        const int64_t blocks2 = n2 > 0 ? ceil_div(n2, dgpu_mqa::kBc) : 0;
        const int64_t blocks = blocks1 + blocks2;
        const int64_t eff_blocks = ceil_div(n1 + n2, dgpu_mqa::kBc);
        const int64_t row_blocks = ceil_div(rows, dgpu_mqa::kRows);
        const int64_t xe_cores = std::max<int64_t>(1, cu / 8);
        const int64_t wave = xe_cores * 4;
        int64_t sp = 1;
        if (row_blocks < wave && blocks > 1 && split > 1 && scratch != nullptr) {
            const int64_t max_split_1wave = std::max<int64_t>(1, wave / row_blocks);
            sp = std::min(eff_blocks, max_split_1wave);
            sp = std::clamp<int64_t>(sp, 1, std::min(blocks, split));
        }
        dgpu_mqa::Args<OT> a{};
        a.q = qp;
        a.k1 = n1 > 0 ? k1 : k2;
        a.v1 = n1 > 0 ? v1 : v2;
        a.n1 = n1;
        a.k2 = n2 > 0 ? k2 : a.k1;
        a.v2 = n2 > 0 ? v2 : a.v1;
        a.n2 = n2;
        a.bias = s.key_bias;
        a.out = out;
        a.part = scratch;
        a.ml = scratch != nullptr ? scratch + sp * rows * kD : nullptr;
        a.rows = rows;
        a.row_blocks = row_blocks;
        a.split = sp;
        a.blocks1 = blocks1;
        a.blocks = blocks;
        a.qk2 = s.scale * kLog2e;
        const auto wgs = static_cast<size_t>(row_blocks * sp);
        syclex::submit(q, [&](sycl::handler& h) {
            dgpu_mqa::Kernel<OT> kernel{a, sycl::local_accessor<float, 1>(sycl::range<1>(dgpu_mqa::kSlmFloats), h)};
            syclex::nd_launch(h, sycl::nd_range<1>(wgs * dgpu_mqa::kSgs * kSg, dgpu_mqa::kSgs * kSg), kernel);
        });
        if (sp > 1) mqa_combine(q, a.part, a.ml, out, rows, sp);
        return;
    }

    using K = MqaKernel<OT>;
    MqaArgs<OT> a{};
    a.q = qp;
    a.k1 = k1;
    a.v1 = v1;
    a.n1 = n1;
    a.k2 = n2 > 0 ? k2 : k1;
    a.v2 = n2 > 0 ? v2 : v1;
    a.n2 = n2;
    a.bias = s.key_bias;
    a.out = out;
    a.rows = rows;
    a.blocks1 = ceil_div(n1, kBc);
    a.blocks = a.blocks1 + ceil_div(n2, kBc);
    a.qk2 = s.scale * kLog2e;

    // Remainder-wave key splitting: when row_blocks fit one wave, split all row blocks;
    // otherwise split only the partial tail wave (rem <= slots / 2) so full waves write Out directly.
    const int64_t row_blocks = ceil_div(rows, K::kRows);
    const int64_t slots = mqa_wave_slots(cu, local_bytes);
    int64_t tail_rb = row_blocks;
    if (row_blocks > slots) {
        const int64_t rem = row_blocks % slots;
        tail_rb = (rem != 0 && 2 * rem <= slots) ? rem : 0;
    }
    int64_t sp = (tail_rb > 0 && scratch != nullptr) ? std::clamp<int64_t>(split, 1, a.blocks) : 1;
    if (sp >= 2) {
        const int64_t per = ceil_div(a.blocks, sp);
        sp = ceil_div(a.blocks, per);
    }
    const int64_t unsplit = (sp >= 2) ? (row_blocks - tail_rb) : row_blocks;
    a.unsplit = unsplit;
    a.split = sp;
    a.tail_row0 = sp > 1 ? unsplit * K::kRows : rows;
    a.tail_rows = sp > 1 ? rows - a.tail_row0 : 0;
    a.part = sp > 1 ? scratch : nullptr;
    a.ml = sp > 1 ? scratch + sp * a.tail_rows * kD : nullptr;
    XS_CHECK(sp == 1 || scratch != nullptr, "mqa_attention: a split needs scratch");

    const auto wgs = static_cast<size_t>(unsplit + (row_blocks - unsplit) * sp);
    syclex::submit(q, [&](sycl::handler& h) {
        K kernel{a, sycl::local_accessor<float, 1>(sycl::range<1>(K::kSlmFloats), h)};
        syclex::nd_launch(h, sycl::nd_range<1>(wgs * K::kSgs * kSg, K::kSgs * kSg), kernel);
    });
    if (sp > 1) mqa_combine(q, a.part, a.ml, out + a.tail_row0 * kD, a.tail_rows, sp);
}

template void mqa_attention<float>(sycl::queue&, const half*, const half*, const half*, int64_t, const half*,
                                   const half*, float*, const AttentionShape&, int64_t, float*);
template void mqa_attention<half>(sycl::queue&, const half*, const half*, const half*, int64_t, const half*,
                                  const half*, half*, const AttentionShape&, int64_t, float*);

}  // namespace xs::sycl_be
