#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "kernel_api.hpp"
#include "xmx_intrinsics.hpp"

namespace {

constexpr int kSg = 16;
constexpr int kBK = 64;  // 64 FP16s = 128B per row = 1 uint2 load per lane

inline sycl::uint2 pack_scaled_u2(sycl::uint2 raw, sycl::float4 h4) {
    klab_xmx::h2_v s0 = sycl::bit_cast<klab_xmx::h2_v>(raw.x());
    klab_xmx::h2_v s1 = sycl::bit_cast<klab_xmx::h2_v>(raw.y());
    klab_xmx::h2_v o0, o1;
    o0[0] = static_cast<_Float16>(static_cast<float>(s0[0]) * h4.x());
    o0[1] = static_cast<_Float16>(static_cast<float>(s0[1]) * h4.y());
    o1[0] = static_cast<_Float16>(static_cast<float>(s1[0]) * h4.z());
    o1[1] = static_cast<_Float16>(static_cast<float>(s1[1]) * h4.w());
    return sycl::uint2(sycl::bit_cast<uint32_t>(o0), sycl::bit_cast<uint32_t>(o1));
}

// Cooperative 2D-sub-group + Split-K XMX kernel (1 WG per token position i):
// - Each K-slice sg_k in [0, SG_K) is shared by TEAM_SG = SG_M * SG_N subgroups.
// - Each subgroup in the team cooperatively loads 8 rows of pred and 8 rows of succ
//   using 128B coalesced uint2 loads (16 back-to-back loads issued in one burst).
// - pred is staged in a_slm (linear), hidden*succ in XOR-swizzled b_slm (0 bank conflicts
//   on both uint2 write and transposed uint2 DPAS read).
// - Each subgroup computes an (M_TILES*8) x 16 output tile (<= 16 GRFs of accumulators),
//   guaranteeing small-GRF mode, zero spills, and 100% Xe-core occupancy.
template <int SG_M, int SG_N, int SG_K, int M_TILES>
void launch_coop_xmx(
    sycl::queue& q,
    const float* unary,
    const int32_t* cand,
    const int32_t* anchor,
    const float* hidden,
    const sycl::half* pred,
    const sycl::half* succ,
    float* scores,
    int n,
    int k,
    int r,
    bool aligned_fast) {
    constexpr int TEAM_SG = SG_M * SG_N;
    constexpr int TOTAL_SG = SG_K * TEAM_SG;
    constexpr int K_PAD = TEAM_SG * 8;       // 8, 16, or 32 (>= k)
    constexpr int N_PAD = SG_N * 16;         // 16 or 32 (>= k)
    constexpr int ROW_U2 = kBK / 4;          // 16 uint2s (128B) per row
    constexpr int SLICE_U2 = 2 * K_PAD * ROW_U2;

    const size_t total_wgs = static_cast<size_t>(n);
    const size_t wg_size = static_cast<size_t>(TOTAL_SG) * kSg;

    const size_t ab_slm_u2 = static_cast<size_t>(SG_K) * SLICE_U2;
    const size_t red_slm_u2 =
        (SG_K > 1)
            ? (static_cast<size_t>(SG_K) * static_cast<size_t>(k) * (N_PAD / 2))
            : size_t(1);
    const size_t slm_u2_count = std::max(ab_slm_u2, red_slm_u2);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::uint2, 1> slm(sycl::range<1>(slm_u2_count), h);
        h.parallel_for(
            sycl::nd_range<1>(total_wgs * wg_size, wg_size),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int i = static_cast<int>(it.get_group(0));

                const int sg_k = sg_id / TEAM_SG;
                const int tid = sg_id - sg_k * TEAM_SG;
                const int sg_m = tid / SG_N;
                const int sg_n = tid - sg_m * SG_N;

                const int32_t* sender_row =
                    (i == 0) ? anchor : (cand + static_cast<size_t>(i - 1) * k);
                const int32_t* cand_row = cand + static_cast<size_t>(i) * k;
                const float* hr = hidden + static_cast<size_t>(i) * r;

                const int row_base = tid * 8;
                const sycl::half* my_pred_ptr[8];
                const sycl::half* my_succ_ptr[8];
                if (row_base + 8 <= k) {
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        my_pred_ptr[m] =
                            pred + static_cast<size_t>(sender_row[row_base + m]) * r;
                        my_succ_ptr[m] =
                            succ + static_cast<size_t>(cand_row[row_base + m]) * r;
                    }
                } else {
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const int row = row_base + m;
                        if (row < k) {
                            my_pred_ptr[m] =
                                pred + static_cast<size_t>(sender_row[row]) * r;
                            my_succ_ptr[m] =
                                succ + static_cast<size_t>(cand_row[row]) * r;
                        } else {
                            my_pred_ptr[m] = nullptr;
                            my_succ_ptr[m] = nullptr;
                        }
                    }
                }

                sycl::uint2* slm_base =
                    slm.template get_multi_ptr<sycl::access::decorated::no>().get();
                sycl::uint2* a_slm_u2 = slm_base + sg_k * SLICE_U2;
                sycl::uint2* b_slm_u2 = a_slm_u2 + K_PAD * ROW_U2;
                const short* a_slm_h = reinterpret_cast<const short*>(a_slm_u2);

                klab_xmx::float8_v acc[M_TILES];
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    acc[mt] = klab_xmx::float8_v{
                        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                }

                const int c_col = sg_n * 16 + lane;
                const int j_sg_base = sg_m * (M_TILES * 8);
                const int k_stride = SG_K * kBK;

                // Uniform loop over K so all subgroups execute barriers identically.
                for (int d_base = 0; d_base < r; d_base += k_stride) {
                    const int d0 = d_base + sg_k * kBK;
                    if (d0 < r) {
                        if (aligned_fast && (d0 + kBK <= r)) {
                            const sycl::float4 h4 =
                                reinterpret_cast<const sycl::float4*>(hr + d0)[lane];

                            sycl::uint2 p_buf[8];
                            sycl::uint2 s_buf[8];

                            if (row_base + 8 <= k) {
                                // Issue all 16 128B global loads back-to-back for max MLP.
                                #pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    p_buf[m] = reinterpret_cast<const sycl::uint2*>(
                                        my_pred_ptr[m] + d0)[lane];
                                }
                                #pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    s_buf[m] = reinterpret_cast<const sycl::uint2*>(
                                        my_succ_ptr[m] + d0)[lane];
                                }

                                // Store pred to a_slm first (independent of h4 & s_buf).
                                #pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    a_slm_u2[(row_base + m) * ROW_U2 + lane] = p_buf[m];
                                }
                                // Scale succ by h4 and store to XOR-swizzled b_slm.
                                #pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    const int row = row_base + m;
                                    b_slm_u2[row * ROW_U2 + (lane ^ (row & 15))] =
                                        pack_scaled_u2(s_buf[m], h4);
                                }
                            } else {
                                #pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    if (row_base + m < k) {
                                        p_buf[m] = reinterpret_cast<const sycl::uint2*>(
                                            my_pred_ptr[m] + d0)[lane];
                                    }
                                }
                                #pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    if (row_base + m < k) {
                                        s_buf[m] = reinterpret_cast<const sycl::uint2*>(
                                            my_succ_ptr[m] + d0)[lane];
                                    }
                                }
                                #pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    const int row = row_base + m;
                                    if (row < k) {
                                        a_slm_u2[row * ROW_U2 + lane] = p_buf[m];
                                    }
                                }
                                #pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    const int row = row_base + m;
                                    if (row < k) {
                                        b_slm_u2[row * ROW_U2 + (lane ^ (row & 15))] =
                                            pack_scaled_u2(s_buf[m], h4);
                                    }
                                }
                            }
                        } else {
                            // Safe tail / unaligned path (handles odd r and any alignment).
                            const int d_q = d0 + 4 * lane;
                            const float h0 = (d_q + 0 < r) ? hr[d_q + 0] : 0.0f;
                            const float h1 = (d_q + 1 < r) ? hr[d_q + 1] : 0.0f;
                            const float h2 = (d_q + 2 < r) ? hr[d_q + 2] : 0.0f;
                            const float h3 = (d_q + 3 < r) ? hr[d_q + 3] : 0.0f;

                            #pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                const int row = row_base + m;
                                if (row < k) {
                                    const sycl::half* pr = my_pred_ptr[m];
                                    const sycl::half* sr = my_succ_ptr[m];

                                    const uint32_t a0_lo =
                                        (d_q + 0 < r) ? sycl::bit_cast<uint16_t>(pr[d_q + 0]) : 0u;
                                    const uint32_t a0_hi =
                                        (d_q + 1 < r) ? sycl::bit_cast<uint16_t>(pr[d_q + 1]) : 0u;
                                    const uint32_t a1_lo =
                                        (d_q + 2 < r) ? sycl::bit_cast<uint16_t>(pr[d_q + 2]) : 0u;
                                    const uint32_t a1_hi =
                                        (d_q + 3 < r) ? sycl::bit_cast<uint16_t>(pr[d_q + 3]) : 0u;
                                    a_slm_u2[row * ROW_U2 + lane] = sycl::uint2(
                                        a0_lo | (a0_hi << 16), a1_lo | (a1_hi << 16));

                                    klab_xmx::h2_v b0, b1;
                                    b0[0] = (d_q + 0 < r)
                                                ? static_cast<_Float16>(static_cast<float>(sr[d_q + 0]) * h0)
                                                : static_cast<_Float16>(0.0f);
                                    b0[1] = (d_q + 1 < r)
                                                ? static_cast<_Float16>(static_cast<float>(sr[d_q + 1]) * h1)
                                                : static_cast<_Float16>(0.0f);
                                    b1[0] = (d_q + 2 < r)
                                                ? static_cast<_Float16>(static_cast<float>(sr[d_q + 2]) * h2)
                                                : static_cast<_Float16>(0.0f);
                                    b1[1] = (d_q + 3 < r)
                                                ? static_cast<_Float16>(static_cast<float>(sr[d_q + 3]) * h3)
                                                : static_cast<_Float16>(0.0f);
                                    b_slm_u2[row * ROW_U2 + (lane ^ (row & 15))] = sycl::uint2(
                                        sycl::bit_cast<uint32_t>(b0), sycl::bit_cast<uint32_t>(b1));
                                }
                            }
                        }
                    }

                    if constexpr (TEAM_SG > 1) {
                        sycl::group_barrier(it.get_group());
                    } else {
                        sycl::group_barrier(sg);
                    }

                    if (d0 < r) {
                        #pragma unroll
                        for (int step = 0; step < 4; ++step) {
                            klab_xmx::int8_v b_reg;
                            if (c_col < k) {
                                const sycl::uint2* b_row = b_slm_u2 + c_col * ROW_U2;
                                #pragma unroll
                                for (int u = 0; u < 4; ++u) {
                                    const sycl::uint2 v = b_row[(step * 4 + u) ^ lane];
                                    b_reg[2 * u + 0] = static_cast<int32_t>(v.x());
                                    b_reg[2 * u + 1] = static_cast<int32_t>(v.y());
                                }
                            } else {
                                b_reg = klab_xmx::int8_v{0, 0, 0, 0, 0, 0, 0, 0};
                            }

                            #pragma unroll
                            for (int mt = 0; mt < M_TILES; ++mt) {
                                const int j_base = j_sg_base + mt * 8;
                                if (j_base < k) {
                                    klab_xmx::short8_v a_reg;
                                    if (j_base + 8 <= k) {
                                        #pragma unroll
                                        for (int m = 0; m < 8; ++m) {
                                            a_reg[m] = a_slm_h[(j_base + m) * kBK + step * 16 + lane];
                                        }
                                    } else {
                                        #pragma unroll
                                        for (int m = 0; m < 8; ++m) {
                                            a_reg[m] = (j_base + m < k)
                                                           ? a_slm_h[(j_base + m) * kBK + step * 16 + lane]
                                                           : static_cast<short>(0);
                                        }
                                    }
                                    #ifdef __SYCL_DEVICE_ONLY__
                                    acc[mt] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(
                                        acc[mt], a_reg, b_reg);
                                    #endif
                                }
                            }
                        }
                    }

                    if (d_base + k_stride < r) {
                        if constexpr (TEAM_SG > 1) {
                            sycl::group_barrier(it.get_group());
                        } else {
                            sycl::group_barrier(sg);
                        }
                    }
                }

                const float* un = unary + static_cast<size_t>(i) * k;
                float* out_base = scores + static_cast<size_t>(i) * k * k;

                if constexpr (SG_K == 1) {
                    if (c_col < k) {
                        const float u = un[c_col];
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            const int j_base = j_sg_base + mt * 8;
                            if (j_base < k) {
                                #pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    if (j_base + m < k) {
                                        out_base[(j_base + m) * k + c_col] = u + acc[mt][m];
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // Reuse SLM for bank-conflict-free cross-SG_K reduction.
                    sycl::group_barrier(it.get_group());
                    float* red_slm = reinterpret_cast<float*>(slm_base);
                    const int mat_elems = k * N_PAD;

                    if (c_col < k) {
                        float* my_red = red_slm + sg_k * mat_elems;
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            const int j_base = j_sg_base + mt * 8;
                            if (j_base < k) {
                                #pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    if (j_base + m < k) {
                                        my_red[(j_base + m) * N_PAD + c_col] = acc[mt][m];
                                    }
                                }
                            }
                        }
                    }

                    sycl::group_barrier(it.get_group());

                    const int total_chunks = k * SG_N;
                    if constexpr (SG_N == 1) {
                        if (lane < k) {
                            const float u = un[lane];
                            for (int j = sg_id; j < k; j += TOTAL_SG) {
                                float sum = 0.0f;
                                const int red_off = j * N_PAD + lane;
                                #pragma unroll
                                for (int s = 0; s < SG_K; ++s) {
                                    sum += red_slm[s * mat_elems + red_off];
                                }
                                out_base[j * k + lane] = u + sum;
                            }
                        }
                    } else {
                        for (int chunk = sg_id; chunk < total_chunks; chunk += TOTAL_SG) {
                            const int j = chunk / SG_N;
                            const int nt = chunk - j * SG_N;
                            const int col = nt * 16 + lane;
                            if (col < k) {
                                float sum = 0.0f;
                                const int red_off = j * N_PAD + col;
                                #pragma unroll
                                for (int s = 0; s < SG_K; ++s) {
                                    sum += red_slm[s * mat_elems + red_off];
                                }
                                out_base[j * k + col] = un[col] + sum;
                            }
                        }
                    }
                }
            });
    });
}

}  // namespace

void launch_dflash_selector(
    sycl::queue& q,
    const float* unary,
    const int32_t* cand,
    const int32_t* anchor,
    const float* hidden,
    const sycl::half* pred,
    const sycl::half* succ,
    float* scores,
    int n,
    int k,
    int r,
    int /*V*/) {
    if (n <= 0 || k <= 0 || r <= 0) {
        return;
    }

    const bool aligned_fast =
        ((r & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(pred) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(succ) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(hidden) & 15u) == 0u);

    const int num_k64 = (r + kBK - 1) / kBK;

    if (k <= 8) {
        if (num_k64 <= 1) {
            launch_coop_xmx<1, 1, 1, 1>(
                q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_fast);
        } else if (num_k64 <= 2) {
            launch_coop_xmx<1, 1, 2, 1>(
                q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_fast);
        } else if (num_k64 <= 4) {
            launch_coop_xmx<1, 1, 4, 1>(
                q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_fast);
        } else {
            launch_coop_xmx<1, 1, 8, 1>(
                q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_fast);
        }
    } else if (k <= 16) {
        if (num_k64 <= 1) {
            launch_coop_xmx<2, 1, 1, 1>(
                q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_fast);
        } else if (num_k64 <= 2) {
            launch_coop_xmx<2, 1, 2, 1>(
                q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_fast);
        } else if (num_k64 <= 4) {
            launch_coop_xmx<2, 1, 4, 1>(
                q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_fast);
        } else {
            launch_coop_xmx<2, 1, 8, 1>(
                q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_fast);
        }
    } else {
        if (num_k64 <= 1) {
            launch_coop_xmx<2, 2, 1, 2>(
                q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_fast);
        } else if (num_k64 <= 2) {
            launch_coop_xmx<2, 2, 2, 2>(
                q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_fast);
        } else {
            launch_coop_xmx<2, 2, 4, 2>(
                q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_fast);
        }
    }
}
