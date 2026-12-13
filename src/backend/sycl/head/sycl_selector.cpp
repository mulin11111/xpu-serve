// Fused block-drafter candidate selector and pairwise dot product (models/drafters/dflash.cpp):
//   dflash_selector  computes scores[i][j][c] = unary[i][c] + sum_d pred[sender(i, j)][d] * hidden[i][d] *
//                    succ[cand[i][c]][d] in one launch from the codebooks directly (f32, f16, q8 or q4), replacing the
//                    concat, two gathers, broadcast products (the materialized [n, k, k, r] tensor), reduce_sum and
//                    add.
//   pair_dot         computes out[i][j][c] = sum_d a[i][j][d] * b[i][c][d] in one launch without materializing
//                    [n, k, k, r] (used by DSpine's last-write refinement).

#include "backend/sycl/head/sycl_head.h"

#include <algorithm>
#include <cstdint>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/core/sycl_xmx.h"
#include "backend/sycl/gemm/sycl_gemv_rows.h"
#include "util/error.h"

namespace xs::sycl_be {
namespace {

constexpr int64_t kSelectorMaxK = 32;
constexpr int64_t kSelectorMaxSlm = 98304;  // 96 KiB cap (128 KiB SLM on Xe2)

// Cooperative load of one row of `t` (width `r`) across a 16-lane sub-group into `dst` (multiplied by `scale` when
// non-null). The dtype branch sits outside the loop.
inline void load_table_row(const SelectorTable& t, int64_t row, int64_t r, int lane, float* dst, const float* scale) {
    if (t.dtype == DType::F32) {
        const float* src = static_cast<const float*>(t.data) + row * r;
        for (int64_t d = lane; d < r; d += kSubGroup) {
            const float v = src[d];
            dst[d] = scale != nullptr ? v * scale[d] : v;
        }
        return;
    }
    if (t.dtype == DType::F16) {
        const half* src = static_cast<const half*>(t.data) + row * r;
        for (int64_t d = lane; d < r; d += kSubGroup) {
            const float v = static_cast<float>(src[d]);
            dst[d] = scale != nullptr ? v * scale[d] : v;
        }
        return;
    }
    const QuantWeight& w = t.quant;
    const int64_t groups = r / w.group;
    if (!w.q4) {
        const uint8_t* codes = w.codes + row * r;
        const half* scales = w.scales + row * groups;
        for (int64_t d = lane; d < r; d += kSubGroup) {
            const float s = static_cast<float>(scales[d / w.group]);
            const float in = w.input_scales != nullptr ? w.input_scales[d] : 1.0f;
            const float v = s * static_cast<float>(static_cast<int8_t>(codes[d])) * in;
            dst[d] = scale != nullptr ? v * scale[d] : v;
        }
        return;
    }
    const uint8_t* codes = w.codes + (row * r) / 2;
    const half* scales = w.scales + row * groups;
    const half* biases = w.biases != nullptr ? w.biases + row * groups : nullptr;
    for (int64_t d = lane; d < r; d += kSubGroup) {
        const int64_t g = d / w.group;
        const float s = static_cast<float>(scales[g]);
        const float in = w.input_scales != nullptr ? w.input_scales[d] : 1.0f;
        const uint8_t byte = codes[d / 2];
        const int code = (d & 1) == 0 ? (byte & 0x0F) : (byte >> 4);
        const float v = biases == nullptr ? s * static_cast<float>(code - 8) * in
                                          : (s * static_cast<float>(code) + static_cast<float>(biases[g])) * in;
        dst[d] = scale != nullptr ? v * scale[d] : v;
    }
}

// One sub-group computes out_row[0..k-1] = dot(a_row, b_mat[c]) + bias[c] (bias optional) from SLM rows of width `r`.
inline void dot_rows(const sycl::sub_group& sg, int lane, const float* a_row, const float* b_mat, const float* bias,
                     float* out_row, int64_t k, int64_t r) {
    int64_t c = 0;
    for (; c + 4 <= k; c += 4) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const float* b0 = b_mat + (c + 0) * r;
        const float* b1 = b_mat + (c + 1) * r;
        const float* b2 = b_mat + (c + 2) * r;
        const float* b3 = b_mat + (c + 3) * r;
        for (int64_t d = lane; d < r; d += kSubGroup) {
            const float a = a_row[d];
            acc0 += a * b0[d];
            acc1 += a * b1[d];
            acc2 += a * b2[d];
            acc3 += a * b3[d];
        }
        const float s0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
        const float s1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
        const float s2 = sycl::reduce_over_group(sg, acc2, sycl::plus<float>());
        const float s3 = sycl::reduce_over_group(sg, acc3, sycl::plus<float>());
        if (lane == 0) {
            out_row[c + 0] = bias != nullptr ? s0 + bias[c + 0] : s0;
            out_row[c + 1] = bias != nullptr ? s1 + bias[c + 1] : s1;
            out_row[c + 2] = bias != nullptr ? s2 + bias[c + 2] : s2;
            out_row[c + 3] = bias != nullptr ? s3 + bias[c + 3] : s3;
        }
    }
    for (; c < k; ++c) {
        float acc = 0.0f;
        const float* bc = b_mat + c * r;
        for (int64_t d = lane; d < r; d += kSubGroup) acc += a_row[d] * bc[d];
        const float s = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) out_row[c] = bias != nullptr ? s + bias[c] : s;
    }
}

// Zero-a_slm, 1D-block-read XMX kernel (BK = 32) for FP16 pred/succ codebooks:
// - Eliminates a_slm completely via even/odd d-permutation across DPAS steps: each lane loads (d = 2*l, 2*l+1) of
//   pred directly into registers via uniform 64B 1D subgroup block reads, feeding lo16/hi16 straight into fdpas_8_8.
// - Only succ * hidden is transposed through a conflict-free XOR-swizzled b_slm (halving SLM footprint and eliminating
//   all A SLM writes and 16-bit SLM reads).
// - Issues succ loads before pred loads so succ scaling + b_slm transpose overlap with pred DRAM return latency.
// - Supports SG_K up to 16 (512 elements/step) with SINGLE_STEP specialization to remove K-loop control and extra
//   subgroup barriers when r <= SG_K * 32.
constexpr int kSelectorBk = 32;

inline uint32_t pack_scaled_u1_hf(uint32_t raw, h2_v h2_hf) {
    const h2_v s0 = sycl::bit_cast<h2_v>(raw) * h2_hf;
    return sycl::bit_cast<uint32_t>(s0);
}

inline uint32_t selector_block_load_u32(const half* p, int lane) {
#ifdef __SYCL_DEVICE_ONLY__
    (void)lane;
    return __builtin_IB_simd_block_read_1_global(reinterpret_cast<const unsigned*>(p));
#else
    return reinterpret_cast<const uint32_t*>(p)[lane];
#endif
}

template <int TILE_M, int TILE_N, int SG_K, bool SINGLE_STEP>
void launch_dflash_selector_xmx(sycl::queue& q, const float* unary, const int32_t* cand, const int32_t* anchor,
                                const float* hidden, const half* pred, const half* succ, float* scores, int n, int k,
                                int r, bool aligned_block_32) {
    static_assert(TILE_M == 8 || TILE_M == 16);
    static_assert(TILE_N == 8 || TILE_N == 16);
    static_assert(SG_K == 1 || SG_K == 4 || SG_K == 8 || SG_K == 16);

    constexpr int M_TILES = TILE_M / 8;
    constexpr int ROW_U2 = kSelectorBk / 4;  // 8 uint2 = 64 bytes per row
    constexpr int SLICE_U2 = TILE_N * ROW_U2;

    const int wg_m = (k + TILE_M - 1) / TILE_M;
    const int wg_n = (k + TILE_N - 1) / TILE_N;
    const int tiles_per_i = wg_m * wg_n;

    const size_t total_wgs = static_cast<size_t>(n) * static_cast<size_t>(tiles_per_i);
    const size_t wg_size = static_cast<size_t>(SG_K) * kSubGroup;

    const size_t b_slm_u2_count = static_cast<size_t>(SG_K) * SLICE_U2;
    const size_t red_slm_u2_count =
        (SG_K > 1) ? (static_cast<size_t>(SG_K) * static_cast<size_t>(TILE_M) * 8u) : size_t(0);
    const size_t slm_u2_count = b_slm_u2_count + red_slm_u2_count;

    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<sycl::uint2, 1> slm(sycl::range<1>(slm_u2_count), h);
        syclex::nd_launch(h, sycl::nd_range<1>(total_wgs * wg_size, wg_size),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sg_k = static_cast<int>(sg.get_group_linear_id());
            const int wg_id = static_cast<int>(it.get_group(0));

            int i = 0, tm = 0, tn = 0;
            if (tiles_per_i == 1) {
                i = wg_id;
            } else if (tiles_per_i == 2) {
                i = wg_id >> 1;
                if (wg_n == 1) {
                    tm = wg_id & 1;
                } else {
                    tn = wg_id & 1;
                }
            } else {
                i = wg_id >> 2;
                tm = (wg_id >> 1) & 1;
                tn = wg_id & 1;
            }

            const int j_base = tm * TILE_M;
            const int c_base = tn * TILE_N;
            const int c_col = c_base + lane;

            const int32_t* sender_row = (i == 0) ? anchor : (cand + static_cast<size_t>(i - 1) * k);
            const int32_t* cand_row = cand + static_cast<size_t>(i) * k;
            const float* hr = hidden + static_cast<size_t>(i) * r;

            const int my_j = j_base + lane;
            const size_t my_pred_off = (lane < TILE_M && my_j < k)
                                           ? static_cast<size_t>(sender_row[my_j]) * static_cast<size_t>(r)
                                           : size_t(0);
            const int my_c = c_base + lane;
            const size_t my_succ_off = (lane < TILE_N && my_c < k)
                                           ? static_cast<size_t>(cand_row[my_c]) * static_cast<size_t>(r)
                                           : size_t(0);

            const size_t d0_init = static_cast<size_t>(sg_k * kSelectorBk);
            const uintptr_t my_pred_addr =
                reinterpret_cast<uintptr_t>(pred) + (my_pred_off + d0_init) * sizeof(half);
            const uintptr_t my_succ_addr =
                reinterpret_cast<uintptr_t>(succ) + (my_succ_off + d0_init) * sizeof(half);

            sycl::uint2* slm_base = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
            sycl::uint2* b_slm_u2 = slm_base + sg_k * SLICE_U2;
            uint32_t* b_slm_u1 = reinterpret_cast<uint32_t*>(b_slm_u2);

            float8_v acc[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                acc[mt] = float8_v{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }

            constexpr int k_stride = SG_K * kSelectorBk;
            using lid_t = sycl::sub_group::linear_id_type;

            auto process_k_slice = [&](int d0, int d0_delta) {
                uint32_t p_buf[TILE_M];

                if (aligned_block_32 && (d0 + kSelectorBk <= r)) {
                    const sycl::float2 h2 = reinterpret_cast<const sycl::float2*>(hr + d0)[lane];
                    const h2_v h2_hf = {static_cast<_Float16>(h2.x()), static_cast<_Float16>(h2.y())};

                    uint32_t s_buf[TILE_N];

                    if (c_base + TILE_N <= k) {
                        #pragma unroll
                        for (int m = 0; m < TILE_N; ++m) {
                            const uintptr_t addr = sycl::group_broadcast(sg, my_succ_addr, static_cast<lid_t>(m));
                            s_buf[m] = selector_block_load_u32(reinterpret_cast<const half*>(addr) + d0_delta, lane);
                        }
                    } else {
                        #pragma unroll
                        for (int m = 0; m < TILE_N; ++m) {
                            if (c_base + m < k) {
                                const uintptr_t addr = sycl::group_broadcast(sg, my_succ_addr, static_cast<lid_t>(m));
                                s_buf[m] =
                                    selector_block_load_u32(reinterpret_cast<const half*>(addr) + d0_delta, lane);
                            }
                        }
                    }

                    if (j_base + TILE_M <= k) {
                        #pragma unroll
                        for (int m = 0; m < TILE_M; ++m) {
                            const uintptr_t addr = sycl::group_broadcast(sg, my_pred_addr, static_cast<lid_t>(m));
                            p_buf[m] = selector_block_load_u32(reinterpret_cast<const half*>(addr) + d0_delta, lane);
                        }
                    } else {
                        #pragma unroll
                        for (int m = 0; m < TILE_M; ++m) {
                            if (j_base + m < k) {
                                const uintptr_t addr = sycl::group_broadcast(sg, my_pred_addr, static_cast<lid_t>(m));
                                p_buf[m] =
                                    selector_block_load_u32(reinterpret_cast<const half*>(addr) + d0_delta, lane);
                            } else {
                                p_buf[m] = 0u;
                            }
                        }
                    }

                    if (c_base + TILE_N <= k) {
                        #pragma unroll
                        for (int m = 0; m < TILE_N; ++m) {
                            const int sw = ((m >> 1) & 7) << 1;
                            b_slm_u1[m * 16 + (lane ^ sw)] = pack_scaled_u1_hf(s_buf[m], h2_hf);
                        }
                    } else {
                        #pragma unroll
                        for (int m = 0; m < TILE_N; ++m) {
                            if (c_base + m < k) {
                                const int sw = ((m >> 1) & 7) << 1;
                                b_slm_u1[m * 16 + (lane ^ sw)] = pack_scaled_u1_hf(s_buf[m], h2_hf);
                            }
                        }
                    }
                } else {
                    const int d_q = d0 + 2 * lane;
                    const float h0 = (d_q + 0 < r) ? hr[d_q + 0] : 0.0f;
                    const float h1 = (d_q + 1 < r) ? hr[d_q + 1] : 0.0f;

                    #pragma unroll
                    for (int m = 0; m < TILE_N; ++m) {
                        if (c_base + m < k) {
                            const size_t off = sycl::group_broadcast(sg, my_succ_off, static_cast<lid_t>(m));
                            const half* sr = succ + off;
                            h2_v b0;
                            b0[0] = (d_q + 0 < r) ? static_cast<_Float16>(static_cast<float>(sr[d_q + 0]) * h0)
                                                  : static_cast<_Float16>(0.0f);
                            b0[1] = (d_q + 1 < r) ? static_cast<_Float16>(static_cast<float>(sr[d_q + 1]) * h1)
                                                  : static_cast<_Float16>(0.0f);
                            const int sw = ((m >> 1) & 7) << 1;
                            b_slm_u1[m * 16 + (lane ^ sw)] = sycl::bit_cast<uint32_t>(b0);
                        }
                    }

                    #pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        if (j_base + m < k) {
                            const size_t off = sycl::group_broadcast(sg, my_pred_off, static_cast<lid_t>(m));
                            const half* pr = pred + off;
                            const uint32_t a0 = (d_q + 0 < r) ? sycl::bit_cast<uint16_t>(pr[d_q + 0]) : 0u;
                            const uint32_t a1 = (d_q + 1 < r) ? sycl::bit_cast<uint16_t>(pr[d_q + 1]) : 0u;
                            p_buf[m] = a0 | (a1 << 16);
                        } else {
                            p_buf[m] = 0u;
                        }
                    }
                }

                sycl::group_barrier(sg);

                int8_v b_even, b_odd;
                if (c_col < k) {
                    const sycl::uint2* b_row = b_slm_u2 + lane * ROW_U2;
                    const int sw2 = (lane >> 1) & 7;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const sycl::uint2 v = b_row[u ^ sw2];
                        const uint32_t vx = v.x();
                        const uint32_t vy = v.y();
                        b_even[u] = static_cast<int32_t>((vx & 0xFFFFu) | (vy << 16));
                        b_odd[u] = static_cast<int32_t>((vx >> 16) | (vy & 0xFFFF0000u));
                    }
                } else {
                    b_even = int8_v{0, 0, 0, 0, 0, 0, 0, 0};
                    b_odd = int8_v{0, 0, 0, 0, 0, 0, 0, 0};
                }

                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int j_loc = mt * 8;
                    if (j_base + j_loc < k) {
                        short8_v a_even;
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) a_even[m] = static_cast<short>(p_buf[j_loc + m]);
                        acc[mt] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[mt], a_even, b_even);
                    }
                }
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int j_loc = mt * 8;
                    if (j_base + j_loc < k) {
                        short8_v a_odd;
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) a_odd[m] = static_cast<short>(p_buf[j_loc + m] >> 16);
                        acc[mt] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[mt], a_odd, b_odd);
                    }
                }
            };

            if constexpr (SINGLE_STEP) {
                const int d0 = sg_k * kSelectorBk;
                if (d0 < r) process_k_slice(d0, 0);
            } else {
                for (int d0 = sg_k * kSelectorBk, d0_delta = 0; d0 < r; d0 += k_stride, d0_delta += k_stride) {
                    process_k_slice(d0, d0_delta);
                    if (d0 + k_stride < r) sycl::group_barrier(sg);
                }
            }

            const float* un = unary + static_cast<size_t>(i) * k;
            float* out_base = scores + static_cast<size_t>(i) * k * k;

            if constexpr (SG_K == 1) {
                if (c_col < k) {
                    const float u = un[c_col];
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int j_loc = mt * 8;
                        if (j_base + j_loc < k) {
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                if (j_base + j_loc + m < k) {
                                    out_base[(j_base + j_loc + m) * k + c_col] = u + acc[mt][m];
                                }
                            }
                        }
                    }
                }
            } else {
                float* red_slm = reinterpret_cast<float*>(slm_base + b_slm_u2_count);
                constexpr int MAT_ELEMS = TILE_M * 16;

                if (c_col < k) {
                    float* my_red = red_slm + sg_k * MAT_ELEMS;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int j_loc = mt * 8;
                        if (j_base + j_loc < k) {
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                if (j_base + j_loc + m < k) my_red[(j_loc + m) * 16 + lane] = acc[mt][m];
                            }
                        }
                    }
                }

                sycl::group_barrier(it.get_group());

                const int rows_in_tile = sycl::min(TILE_M, k - j_base);
                if (sg_k < rows_in_tile && c_col < k) {
                    const float u = un[c_col];
                    for (int j_loc = sg_k; j_loc < rows_in_tile; j_loc += SG_K) {
                        const int red_off = j_loc * 16 + lane;
                        float sum = 0.0f;
                        if constexpr (SG_K == 16) {
                            float v[16];
                            #pragma unroll
                            for (int s = 0; s < 16; ++s) v[s] = red_slm[s * MAT_ELEMS + red_off];
                            const float a0 = (v[0] + v[1]) + (v[2] + v[3]);
                            const float a1 = (v[4] + v[5]) + (v[6] + v[7]);
                            const float a2 = (v[8] + v[9]) + (v[10] + v[11]);
                            const float a3 = (v[12] + v[13]) + (v[14] + v[15]);
                            sum = (a0 + a1) + (a2 + a3);
                        } else if constexpr (SG_K == 8) {
                            float v[8];
                            #pragma unroll
                            for (int s = 0; s < 8; ++s) v[s] = red_slm[s * MAT_ELEMS + red_off];
                            sum = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
                        } else {
                            float v[4];
                            #pragma unroll
                            for (int s = 0; s < 4; ++s) v[s] = red_slm[s * MAT_ELEMS + red_off];
                            sum = (v[0] + v[1]) + (v[2] + v[3]);
                        }
                        out_base[(j_base + j_loc) * k + c_col] = u + sum;
                    }
                }
            }
        });
    });
}

template <int TILE_M, int TILE_N>
void dispatch_selector_xmx_r(sycl::queue& q, const float* unary, const int32_t* cand, const int32_t* anchor,
                             const float* hidden, const half* pred, const half* succ, float* scores, int n, int k,
                             int r, bool aligned_block_32) {
    if (r <= 32) {
        launch_dflash_selector_xmx<TILE_M, TILE_N, 1, true>(q, unary, cand, anchor, hidden, pred, succ, scores, n, k,
                                                            r, aligned_block_32);
    } else if (r <= 128) {
        launch_dflash_selector_xmx<TILE_M, TILE_N, 4, true>(q, unary, cand, anchor, hidden, pred, succ, scores, n, k,
                                                            r, aligned_block_32);
    } else if (r <= 256) {
        launch_dflash_selector_xmx<TILE_M, TILE_N, 8, true>(q, unary, cand, anchor, hidden, pred, succ, scores, n, k,
                                                            r, aligned_block_32);
    } else if (r <= 512) {
        launch_dflash_selector_xmx<TILE_M, TILE_N, 16, true>(q, unary, cand, anchor, hidden, pred, succ, scores, n, k,
                                                             r, aligned_block_32);
    } else {
        launch_dflash_selector_xmx<TILE_M, TILE_N, 16, false>(q, unary, cand, anchor, hidden, pred, succ, scores, n, k,
                                                              r, aligned_block_32);
    }
}

void dflash_selector_f16_xmx(sycl::queue& q, const float* unary, const int32_t* cand, const int32_t* anchor,
                             const float* hidden, const half* pred, const half* succ, float* scores, int n, int k,
                             int r) {
    const bool aligned_block_32 = ((r & 7) == 0) && ((reinterpret_cast<uintptr_t>(pred) & 15u) == 0u) &&
                                  ((reinterpret_cast<uintptr_t>(succ) & 15u) == 0u) &&
                                  ((reinterpret_cast<uintptr_t>(hidden) & 7u) == 0u);
    if (k <= 8) {
        dispatch_selector_xmx_r<8, 8>(q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_block_32);
    } else if (k <= 16) {
        if (n <= 40) {
            dispatch_selector_xmx_r<8, 16>(q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r,
                                           aligned_block_32);
        } else {
            dispatch_selector_xmx_r<16, 16>(q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r,
                                            aligned_block_32);
        }
    } else {
        dispatch_selector_xmx_r<16, 16>(q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_block_32);
    }
}

}  // namespace

bool dflash_selector_fits(int64_t k, int64_t r, int64_t local_bytes) {
    if (k < 1 || k > kSelectorMaxK || r < 1) return false;
    const int64_t slm = 2 * k * r * static_cast<int64_t>(sizeof(float));
    return slm <= std::min(local_bytes, kSelectorMaxSlm);
}

void dflash_selector(sycl::queue& q, const float* unary, const int32_t* cand, const int32_t* anchor,
                     const float* hidden, const SelectorTable& pred, const SelectorTable& succ, float* scores,
                     int64_t n, int64_t k, int64_t r, bool xmx) {
    XS_CHECK(n >= 1 && k >= 1 && k <= kSelectorMaxK && r >= 1, "dflash_selector: bad shape n=", n, " k=", k, " r=", r);
    if (xmx && pred.dtype == DType::F16 && succ.dtype == DType::F16) {
        dflash_selector_f16_xmx(q, unary, cand, anchor, hidden, static_cast<const half*>(pred.data),
                                static_cast<const half*>(succ.data), scores, static_cast<int>(n), static_cast<int>(k),
                                static_cast<int>(r));
        return;
    }
    const size_t wg = static_cast<size_t>(k * kSubGroup);
    const size_t slm_floats = static_cast<size_t>(2 * k * r);
    const SelectorTable p_tbl = pred;
    const SelectorTable s_tbl = succ;
    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_floats), h);
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(n) * wg, wg),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const auto j = static_cast<int64_t>(sg.get_group_linear_id());
            const auto i = static_cast<int64_t>(it.get_group(0));
            float* pred_s = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
            float* succ_s = pred_s + k * r;
            const int32_t sender_id = i == 0 ? anchor[j] : cand[(i - 1) * k + j];
            const int32_t cand_id = cand[i * k + j];
            load_table_row(p_tbl, sender_id, r, lane, pred_s + j * r, nullptr);
            load_table_row(s_tbl, cand_id, r, lane, succ_s + j * r, hidden + i * r);
            sycl::group_barrier(it.get_group());
            dot_rows(sg, lane, pred_s + j * r, succ_s, unary + i * k, scores + (i * k + j) * k, k, r);
        });
    });
}

bool pair_dot_fits(int64_t k, int64_t r, int64_t local_bytes) { return dflash_selector_fits(k, r, local_bytes); }

void pair_dot(sycl::queue& q, const float* a, const float* b, float* out, int64_t n, int64_t k, int64_t r) {
    XS_CHECK(n >= 1 && k >= 1 && k <= kSelectorMaxK && r >= 1, "pair_dot: bad shape n=", n, " k=", k, " r=", r);
    const size_t wg = static_cast<size_t>(k * kSubGroup);
    const size_t slm_floats = static_cast<size_t>(2 * k * r);
    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_floats), h);
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(n) * wg, wg),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const auto j = static_cast<int64_t>(sg.get_group_linear_id());
            const auto i = static_cast<int64_t>(it.get_group(0));
            float* a_s = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
            float* b_s = a_s + k * r;
            const float* a_src = a + (i * k + j) * r;
            const float* b_src = b + (i * k + j) * r;
            for (int64_t d = lane; d < r; d += kSubGroup) {
                a_s[j * r + d] = a_src[d];
                b_s[j * r + d] = b_src[d];
            }
            sycl::group_barrier(it.get_group());
            dot_rows(sg, lane, a_s + j * r, b_s, nullptr, out + (i * k + j) * k, k, r);
        });
    });
}

namespace {

template <QuantCode QC, bool AWQ>
void gather_dot_quant_t(sycl::queue& q, const float* x, const QuantWeight& w, const int32_t* ids, float* out,
                        int64_t m, int64_t s, int64_t k) {
    using Shape = QuantGemvShape<quant_nibbles(QC), 1, AWQ>;
    constexpr int R = Shape::kRows;
    const int64_t units = ceil_div(s, R);
    const int64_t wgs = ceil_div(units, kQSgPerWg);
    syclex::nd_launch(q, sycl::nd_range<2>({static_cast<size_t>(m), static_cast<size_t>(wgs * kQSgPerWg * kSubGroup)},
                                           {1, static_cast<size_t>(kQSgPerWg * kSubGroup)}),
                      [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const auto mm = static_cast<int64_t>(it.get_group(0));
        const int64_t c0 = (static_cast<int64_t>(it.get_group(1)) * kQSgPerWg + sg.get_group_linear_id()) * R;
        if (c0 >= s) return;
        int64_t rows[R];
        for (int r = 0; r < R; ++r) rows[r] = ids[mm * s + sycl::min<int64_t>(c0 + r, s - 1)];
        const float* xs[1] = {x + mm * k};
        float acc[R][1] = {};
        quant_rows_dot<QC, AWQ, 1, R, Shape::kBytes>(w, rows, xs, lane, k, 0, k, acc);
        for (int r = 0; r < R; ++r) {
            const float sum = sycl::reduce_over_group(sg, acc[r][0], sycl::plus<float>());
            if (lane == 0 && c0 + r < s) out[mm * s + c0 + r] = sum;
        }
    });
}

template <typename T>
void gather_dot_float_t(sycl::queue& q, const float* x, const T* w, const int32_t* ids, float* out, int64_t m,
                        int64_t s, int64_t k) {
    const int64_t wgs = ceil_div(s, kQSgPerWg);
    syclex::nd_launch(q, sycl::nd_range<2>({static_cast<size_t>(m), static_cast<size_t>(wgs * kQSgPerWg * kSubGroup)},
                                           {1, static_cast<size_t>(kQSgPerWg * kSubGroup)}),
                      [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const auto mm = static_cast<int64_t>(it.get_group(0));
        const int64_t c = static_cast<int64_t>(it.get_group(1)) * kQSgPerWg + sg.get_group_linear_id();
        if (c >= s) return;
        const float* xr = x + mm * k;
        const T* wr = w + static_cast<int64_t>(ids[mm * s + c]) * k;
        float acc = 0.0f;
        for (int64_t d = lane; d < k; d += kSubGroup) acc += xr[d] * static_cast<float>(wr[d]);
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) out[mm * s + c] = sum;
    });
}

}  // namespace

void gather_dot(sycl::queue& q, const float* x, const SelectorTable& w, const int32_t* ids, float* out, int64_t m,
                int64_t s, int64_t k) {
    XS_CHECK(m >= 1 && s >= 1 && k >= 1, "gather_dot: bad shape m=", m, " s=", s, " k=", k);
    if (w.dtype == DType::F32) {
        gather_dot_float_t<float>(q, x, static_cast<const float*>(w.data), ids, out, m, s, k);
        return;
    }
    if (w.dtype == DType::F16) {
        gather_dot_float_t<half>(q, x, static_cast<const half*>(w.data), ids, out, m, s, k);
        return;
    }
    const QuantWeight& qw = w.quant;
    XS_CHECK(qw.block == nullptr && k % 32 == 0 && qw.group >= 32 && k % qw.group == 0,
             "gather_dot: unsupported quantized weight group=", qw.group, " k=", k);
    const bool awq = qw.input_scales != nullptr;
    if (!qw.q4) {
        awq ? gather_dot_quant_t<QuantCode::Q8, true>(q, x, qw, ids, out, m, s, k)
            : gather_dot_quant_t<QuantCode::Q8, false>(q, x, qw, ids, out, m, s, k);
    } else if (qw.biases != nullptr) {
        awq ? gather_dot_quant_t<QuantCode::Q4, true>(q, x, qw, ids, out, m, s, k)
            : gather_dot_quant_t<QuantCode::Q4, false>(q, x, qw, ids, out, m, s, k);
    } else {
        awq ? gather_dot_quant_t<QuantCode::Q4Sym, true>(q, x, qw, ids, out, m, s, k)
            : gather_dot_quant_t<QuantCode::Q4Sym, false>(q, x, qw, ids, out, m, s, k);
    }
}

void mtp_prep(sycl::queue& q, const SelectorTable& embed, const int32_t* ids, const float* w_e, float eps_e,
              const float* hidden_buf, int64_t buf_rows, const int32_t* hidden_at, const float* w_h, float eps_h,
              float* out, int64_t rows, int64_t width) {
    XS_CHECK(rows >= 1 && width >= 1, "mtp_prep: bad shape rows=", rows, " width=", width);
    constexpr int kWg = 256;
    const SelectorTable e_tbl = embed;
    const size_t total_wgs = static_cast<size_t>(rows * 2);
    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> tmp(sycl::range<1>(static_cast<size_t>(width)), h);
        syclex::nd_launch(h, sycl::nd_range<1>(total_wgs * kWg, kWg),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
            const auto group = it.get_group();
            const auto wg = static_cast<int64_t>(it.get_group(0));
            const auto lid = static_cast<int64_t>(it.get_local_id(0));
            const int64_t t = wg >> 1;
            const bool is_hidden = (wg & 1) != 0;
            float* buf = tmp.template get_multi_ptr<sycl::access::decorated::no>().get();

            float sq = 0.0f;
            if (!is_hidden) {
                const int64_t row = static_cast<int64_t>(ids[t]);
                if (e_tbl.dtype == DType::F32) {
                    const float* src = static_cast<const float*>(e_tbl.data) + row * width;
                    for (int64_t d = lid; d < width; d += kWg) {
                        const float v = src[d];
                        buf[d] = v;
                        sq += v * v;
                    }
                } else if (e_tbl.dtype == DType::F16) {
                    const half* src = static_cast<const half*>(e_tbl.data) + row * width;
                    for (int64_t d = lid; d < width; d += kWg) {
                        const float v = static_cast<float>(src[d]);
                        buf[d] = v;
                        sq += v * v;
                    }
                } else {
                    const QuantWeight& qw = e_tbl.quant;
                    const int64_t groups = width / qw.group;
                    if (!qw.q4) {
                        const uint8_t* codes = qw.codes + row * width;
                        const half* scales = qw.scales + row * groups;
                        for (int64_t d = lid; d < width; d += kWg) {
                            const float s = static_cast<float>(scales[d / qw.group]);
                            const float in = qw.input_scales != nullptr ? qw.input_scales[d] : 1.0f;
                            const float v = s * static_cast<float>(static_cast<int8_t>(codes[d])) * in;
                            buf[d] = v;
                            sq += v * v;
                        }
                    } else {
                        const uint8_t* codes = qw.codes + (row * width) / 2;
                        const half* scales = qw.scales + row * groups;
                        const half* biases = qw.biases != nullptr ? qw.biases + row * groups : nullptr;
                        for (int64_t d = lid; d < width; d += kWg) {
                            const int64_t g = d / qw.group;
                            const float s = static_cast<float>(scales[g]);
                            const float in = qw.input_scales != nullptr ? qw.input_scales[d] : 1.0f;
                            const uint8_t byte = codes[d / 2];
                            const int code = (d & 1) == 0 ? (byte & 0x0F) : (byte >> 4);
                            const float v = biases == nullptr
                                                ? s * static_cast<float>(code - 8) * in
                                                : (s * static_cast<float>(code) + static_cast<float>(biases[g])) * in;
                            buf[d] = v;
                            sq += v * v;
                        }
                    }
                }
            } else {
                const int64_t slot = static_cast<int64_t>(hidden_at[t]);
                const bool valid = slot >= 0 && slot < buf_rows;
                const float* src = valid ? hidden_buf + slot * width : nullptr;
                for (int64_t d = lid; d < width; d += kWg) {
                    const float v = valid ? src[d] : 0.0f;
                    buf[d] = v;
                    sq += v * v;
                }
            }

            const float sum_sq = sycl::reduce_over_group(group, sq, sycl::plus<float>());
            const float inv = sycl::rsqrt(sum_sq / static_cast<float>(width) + (is_hidden ? eps_h : eps_e));
            const float* w = is_hidden ? w_h : w_e;
            float* dst = out + t * (2 * width) + (is_hidden ? width : 0);
            for (int64_t d = lid; d < width; d += kWg) {
                dst[d] = buf[d] * inv * w[d];
            }
        });
    });
}

}  // namespace xs::sycl_be
