#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "kernel_api.hpp"
#include "xmx_intrinsics.hpp"

namespace {

constexpr int kSg = 16;
constexpr int kBk = 32;

inline uint32_t pack_scaled_u1_hf(uint32_t raw, klab_xmx::h2_v h2_hf) {
    klab_xmx::h2_v s0 = sycl::bit_cast<klab_xmx::h2_v>(raw) * h2_hf;
    return sycl::bit_cast<uint32_t>(s0);
}

inline uint32_t block_load_u32(const sycl::half* p, int lane) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_simd_block_read_1_global(
        reinterpret_cast<const unsigned*>(p));
#else
    return reinterpret_cast<const uint32_t*>(p)[lane];
#endif
}

// Zero-a_slm, 1D-block-read XMX kernel (BK = 32):
// - Eliminates a_slm completely via even/odd d-permutation across DPAS steps:
//   each lane loads (d = 2*l, 2*l+1) of pred directly into registers via uniform
//   64B 1D subgroup block reads, and feeds lo16/hi16 straight into fdpas_8_8.
// - Only succ * hidden is transposed through a conflict-free XOR-swizzled b_slm
//   (halving SLM footprint and eliminating all A SLM writes and 16-bit SLM reads).
// - Issues succ loads before pred loads so succ scaling + b_slm transpose overlap
//   with pred DRAM return latency.
// - Supports SG_K up to 16 (512 elements/step) to double active subgroups and
//   eliminate serialized multi-burst stalls on r = 512 shapes.
// - SINGLE_STEP specialization removes K-loop control and extra subgroup barriers
//   for all r <= SG_K * 32 shapes.
template <int TILE_M, int TILE_N, int SG_K, bool SINGLE_STEP>
void launch_zero_aslm_xmx(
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
    bool aligned_block_32) {
    static_assert(TILE_M == 8 || TILE_M == 16);
    static_assert(TILE_N == 8 || TILE_N == 16);
    static_assert(SG_K == 1 || SG_K == 4 || SG_K == 8 || SG_K == 16);

    constexpr int M_TILES = TILE_M / 8;
    constexpr int ROW_U2 = kBk / 4;         // 8 uint2 = 64 bytes per row
    constexpr int SLICE_U2 = TILE_N * ROW_U2;

    const int wg_m = (k + TILE_M - 1) / TILE_M;
    const int wg_n = (k + TILE_N - 1) / TILE_N;
    const int tiles_per_i = wg_m * wg_n;

    const size_t total_wgs = static_cast<size_t>(n) * static_cast<size_t>(tiles_per_i);
    const size_t wg_size = static_cast<size_t>(SG_K) * kSg;

    const size_t b_slm_u2_count = static_cast<size_t>(SG_K) * SLICE_U2;
    const size_t red_slm_u2_count =
        (SG_K > 1) ? (static_cast<size_t>(SG_K) * static_cast<size_t>(TILE_M) * 8u) : size_t(0);
    const size_t slm_u2_count = b_slm_u2_count + red_slm_u2_count;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::uint2, 1> slm(sycl::range<1>(slm_u2_count), h);
        h.parallel_for(
            sycl::nd_range<1>(total_wgs * wg_size, wg_size),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int sg_k = static_cast<int>(sg.get_group_linear_id());
                const int wg_id = static_cast<int>(it.get_group(0));

                int i, tm, tn;
                if (tiles_per_i == 1) {
                    i = wg_id;
                    tm = 0;
                    tn = 0;
                } else if (tiles_per_i == 2) {
                    i = wg_id >> 1;
                    if (wg_n == 1) {
                        tm = wg_id & 1;
                        tn = 0;
                    } else {
                        tm = 0;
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

                const int32_t* sender_row =
                    (i == 0) ? anchor : (cand + static_cast<size_t>(i - 1) * k);
                const int32_t* cand_row = cand + static_cast<size_t>(i) * k;
                const float* hr = hidden + static_cast<size_t>(i) * r;

                const int my_j = j_base + lane;
                const size_t my_pred_off =
                    (lane < TILE_M && my_j < k)
                        ? static_cast<size_t>(sender_row[my_j]) * static_cast<size_t>(r)
                        : size_t(0);
                const int my_c = c_base + lane;
                const size_t my_succ_off =
                    (lane < TILE_N && my_c < k)
                        ? static_cast<size_t>(cand_row[my_c]) * static_cast<size_t>(r)
                        : size_t(0);

                // Precompute row byte addresses at this subgroup's starting d0 = sg_k * 32.
                const size_t d0_init = static_cast<size_t>(sg_k * kBk);
                const uintptr_t my_pred_addr =
                    reinterpret_cast<uintptr_t>(pred) +
                    (my_pred_off + d0_init) * sizeof(sycl::half);
                const uintptr_t my_succ_addr =
                    reinterpret_cast<uintptr_t>(succ) +
                    (my_succ_off + d0_init) * sizeof(sycl::half);

                sycl::uint2* slm_base =
                    slm.template get_multi_ptr<sycl::access::decorated::no>().get();
                sycl::uint2* b_slm_u2 = slm_base + sg_k * SLICE_U2;
                uint32_t* b_slm_u1 = reinterpret_cast<uint32_t*>(b_slm_u2);

                klab_xmx::float8_v acc[M_TILES];
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    acc[mt] = klab_xmx::float8_v{
                        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                }

                constexpr int k_stride = SG_K * kBk;
                using lid_t = sycl::sub_group::linear_id_type;

                auto process_k_slice = [&](int d0, int d0_delta) {
                    uint32_t p_buf[TILE_M];

                    if (aligned_block_32 && (d0 + kBk <= r)) {
                        const sycl::float2 h2 =
                            reinterpret_cast<const sycl::float2*>(hr + d0)[lane];
                        const klab_xmx::h2_v h2_hf = {
                            static_cast<_Float16>(h2.x()),
                            static_cast<_Float16>(h2.y())};

                        uint32_t s_buf[TILE_N];

                        // Issue succ 1D block reads first so scaling & b_slm write overlap with pred return.
                        if (c_base + TILE_N <= k) {
                            #pragma unroll
                            for (int m = 0; m < TILE_N; ++m) {
                                const uintptr_t addr = sycl::group_broadcast(
                                    sg, my_succ_addr, static_cast<lid_t>(m));
                                s_buf[m] = block_load_u32(
                                    reinterpret_cast<const sycl::half*>(addr) + d0_delta, lane);
                            }
                        } else {
                            #pragma unroll
                            for (int m = 0; m < TILE_N; ++m) {
                                if (c_base + m < k) {
                                    const uintptr_t addr = sycl::group_broadcast(
                                        sg, my_succ_addr, static_cast<lid_t>(m));
                                    s_buf[m] = block_load_u32(
                                        reinterpret_cast<const sycl::half*>(addr) + d0_delta, lane);
                                }
                            }
                        }

                        // Issue pred 1D block reads directly into registers (zero a_slm!).
                        if (j_base + TILE_M <= k) {
                            #pragma unroll
                            for (int m = 0; m < TILE_M; ++m) {
                                const uintptr_t addr = sycl::group_broadcast(
                                    sg, my_pred_addr, static_cast<lid_t>(m));
                                p_buf[m] = block_load_u32(
                                    reinterpret_cast<const sycl::half*>(addr) + d0_delta, lane);
                            }
                        } else {
                            #pragma unroll
                            for (int m = 0; m < TILE_M; ++m) {
                                if (j_base + m < k) {
                                    const uintptr_t addr = sycl::group_broadcast(
                                        sg, my_pred_addr, static_cast<lid_t>(m));
                                    p_buf[m] = block_load_u32(
                                        reinterpret_cast<const sycl::half*>(addr) + d0_delta, lane);
                                } else {
                                    p_buf[m] = 0u;
                                }
                            }
                        }

                        // Scale succ by hidden and write conflict-free XOR-swizzled b_slm.
                        if (c_base + TILE_N <= k) {
                            #pragma unroll
                            for (int m = 0; m < TILE_N; ++m) {
                                const int sw = ((m >> 1) & 7) << 1;
                                b_slm_u1[m * 16 + (lane ^ sw)] =
                                    pack_scaled_u1_hf(s_buf[m], h2_hf);
                            }
                        } else {
                            #pragma unroll
                            for (int m = 0; m < TILE_N; ++m) {
                                if (c_base + m < k) {
                                    const int sw = ((m >> 1) & 7) << 1;
                                    b_slm_u1[m * 16 + (lane ^ sw)] =
                                        pack_scaled_u1_hf(s_buf[m], h2_hf);
                                }
                            }
                        }
                    } else {
                        // Safe tail / unaligned path (handles odd r and arbitrary pointer alignment).
                        const int d_q = d0 + 2 * lane;
                        const float h0 = (d_q + 0 < r) ? hr[d_q + 0] : 0.0f;
                        const float h1 = (d_q + 1 < r) ? hr[d_q + 1] : 0.0f;

                        #pragma unroll
                        for (int m = 0; m < TILE_N; ++m) {
                            if (c_base + m < k) {
                                const size_t off = sycl::group_broadcast(
                                    sg, my_succ_off, static_cast<lid_t>(m));
                                const sycl::half* sr = succ + off;
                                klab_xmx::h2_v b0;
                                b0[0] = (d_q + 0 < r)
                                            ? static_cast<_Float16>(
                                                  static_cast<float>(sr[d_q + 0]) * h0)
                                            : static_cast<_Float16>(0.0f);
                                b0[1] = (d_q + 1 < r)
                                            ? static_cast<_Float16>(
                                                  static_cast<float>(sr[d_q + 1]) * h1)
                                            : static_cast<_Float16>(0.0f);
                                const int sw = ((m >> 1) & 7) << 1;
                                b_slm_u1[m * 16 + (lane ^ sw)] = sycl::bit_cast<uint32_t>(b0);
                            }
                        }

                        #pragma unroll
                        for (int m = 0; m < TILE_M; ++m) {
                            if (j_base + m < k) {
                                const size_t off = sycl::group_broadcast(
                                    sg, my_pred_off, static_cast<lid_t>(m));
                                const sycl::half* pr = pred + off;
                                const uint32_t a0 =
                                    (d_q + 0 < r) ? sycl::bit_cast<uint16_t>(pr[d_q + 0]) : 0u;
                                const uint32_t a1 =
                                    (d_q + 1 < r) ? sycl::bit_cast<uint16_t>(pr[d_q + 1]) : 0u;
                                p_buf[m] = a0 | (a1 << 16);
                            } else {
                                p_buf[m] = 0u;
                            }
                        }
                    }

                    // Subgroup-only SLM fence (zero hardware WG barrier!).
                    sycl::group_barrier(sg);

                    // Read b_slm once (8 conflict-free uint2 reads) and unpack even/odd d pairs.
                    klab_xmx::int8_v b_even, b_odd;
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
                        b_even = klab_xmx::int8_v{0, 0, 0, 0, 0, 0, 0, 0};
                        b_odd = klab_xmx::int8_v{0, 0, 0, 0, 0, 0, 0, 0};
                    }

                    // Interleave even-d DPAS across M_TILES, then odd-d DPAS across M_TILES
                    // to hide DPAS accumulator RAW latency.
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int j_loc = mt * 8;
                        if (j_base + j_loc < k) {
                            klab_xmx::short8_v a_even;
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                a_even[m] = static_cast<short>(p_buf[j_loc + m]);
                            }
                            #ifdef __SYCL_DEVICE_ONLY__
                            acc[mt] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(
                                acc[mt], a_even, b_even);
                            #endif
                        }
                    }
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int j_loc = mt * 8;
                        if (j_base + j_loc < k) {
                            klab_xmx::short8_v a_odd;
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                a_odd[m] = static_cast<short>(p_buf[j_loc + m] >> 16);
                            }
                            #ifdef __SYCL_DEVICE_ONLY__
                            acc[mt] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(
                                acc[mt], a_odd, b_odd);
                            #endif
                        }
                    }
                };

                if constexpr (SINGLE_STEP) {
                    const int d0 = sg_k * kBk;
                    if (d0 < r) {
                        process_k_slice(d0, 0);
                    }
                } else {
                    for (int d0 = sg_k * kBk, d0_delta = 0; d0 < r;
                         d0 += k_stride, d0_delta += k_stride) {
                        process_k_slice(d0, d0_delta);
                        if (d0 + k_stride < r) {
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
                            const int j_loc = mt * 8;
                            if (j_base + j_loc < k) {
                                #pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    if (j_base + j_loc + m < k) {
                                        out_base[(j_base + j_loc + m) * k + c_col] =
                                            u + acc[mt][m];
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // Non-aliased red_slm: write immediately with zero pre-barrier!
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
                                    if (j_base + j_loc + m < k) {
                                        my_red[(j_loc + m) * 16 + lane] = acc[mt][m];
                                    }
                                }
                            }
                        }
                    }

                    // The ONLY work-group barrier in the entire kernel.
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
                                for (int s = 0; s < 16; ++s) {
                                    v[s] = red_slm[s * MAT_ELEMS + red_off];
                                }
                                const float a0 = (v[0] + v[1]) + (v[2] + v[3]);
                                const float a1 = (v[4] + v[5]) + (v[6] + v[7]);
                                const float a2 = (v[8] + v[9]) + (v[10] + v[11]);
                                const float a3 = (v[12] + v[13]) + (v[14] + v[15]);
                                sum = (a0 + a1) + (a2 + a3);
                            } else if constexpr (SG_K == 8) {
                                float v[8];
                                #pragma unroll
                                for (int s = 0; s < 8; ++s) {
                                    v[s] = red_slm[s * MAT_ELEMS + red_off];
                                }
                                sum = ((v[0] + v[1]) + (v[2] + v[3])) +
                                      ((v[4] + v[5]) + (v[6] + v[7]));
                            } else {
                                float v[4];
                                #pragma unroll
                                for (int s = 0; s < 4; ++s) {
                                    v[s] = red_slm[s * MAT_ELEMS + red_off];
                                }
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
void dispatch_r(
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
    bool aligned_block_32) {
    if (r <= 32) {
        launch_zero_aslm_xmx<TILE_M, TILE_N, 1, true>(
            q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_block_32);
    } else if (r <= 128) {
        launch_zero_aslm_xmx<TILE_M, TILE_N, 4, true>(
            q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_block_32);
    } else if (r <= 256) {
        launch_zero_aslm_xmx<TILE_M, TILE_N, 8, true>(
            q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_block_32);
    } else if (r <= 512) {
        launch_zero_aslm_xmx<TILE_M, TILE_N, 16, true>(
            q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_block_32);
    } else {
        launch_zero_aslm_xmx<TILE_M, TILE_N, 16, false>(
            q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_block_32);
    }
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

    // 16-byte alignment guarantees safe uniform 64B 1D subgroup block reads on every row.
    const bool aligned_block_32 =
        ((r & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(pred) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(succ) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(hidden) & 7u) == 0u);

    if (k <= 8) {
        dispatch_r<8, 8>(
            q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_block_32);
    } else if (k <= 16) {
        if (n <= 40) {
            // Split M into 2 WGs per position to avoid wave imbalance on 20 Xe2 cores
            // and raise active subgroup occupancy (64 WGs / 1024 SGs for n=32, r=512).
            dispatch_r<8, 16>(
                q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_block_32);
        } else {
            // 64+ WGs / 1024+ SGs already saturate all 20 Xe2 cores with zero duplicate loads.
            dispatch_r<16, 16>(
                q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_block_32);
        }
    } else {
        // 17 <= k <= 32: 2x2 output tiles (4 WGs per position), each 16x16 with 0 K-loop barriers.
        dispatch_r<16, 16>(
            q, unary, cand, anchor, hidden, pred, succ, scores, n, k, r, aligned_block_32);
    }
}
