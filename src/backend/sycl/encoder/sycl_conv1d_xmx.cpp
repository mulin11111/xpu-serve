// Direct implicit-GEMM 1D convolutions on the matrix engines (DPAS, 2D block weight loads; sycl_xmx.h):
// N=1, H=1, stride_w=1, groups=1, same-length (pad_left + pad_right == dilation * (kw - 1) <= 128), C and O multiples
// of 16, x [1, C, 1, L] f32 and w [O, C, 1, kw] f16 packed once (conv1d_xmx_pack), out [1, O, 1, L] f32, bias [O] or
// null. Works for any L (even or odd, e.g. Kokoro's 120*F + 1) and any dilation (1, 3, 5, ...) with zero im2col memory.
//
// Same DPAS + 3-buffer split-barrier ring + 1 KB SLM output transpose design as sycl_conv_xmx.cpp:
//  - One work-group owns 128 output positions (SC=8 sub-groups x 16 positions = two 8x16 DPAS A tiles) and SO * NO * 16
//    output channels (SO=2, NO=4 -> 128 output channels for O % 128 == 0).
//  - Per 16-channel input block cb, the work-group stages [128 + halo][16] halves into SLM (at most 256 x 16 = 8 KB per
//    ring slot; 24 KB for 3 slots). Because adjacent output positions step by 1 even when dilation > 1, every tap's 16
//    positions starting at (sc * 16 + tap * dilation) are 512 contiguous bytes read in one slm_read2.

#include <algorithm>
#include <cstdint>

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>

#include "backend/sycl/core/sycl_xmx.h"
#include "backend/sycl/encoder/sycl_conv.h"
#include "util/error.h"

namespace xs::sycl_be {
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

inline float8_v dpas(float8_v acc, short8_v a, int8_v b) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc, a, b);
#else
    (void)a, (void)b;
    return acc;
#endif
}

inline short16_v slm_read2(const half* p) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_bit_cast(short16_v, __builtin_IB_simd_block_read_16_local_h((const XS_SLM unsigned short*)p));
#else
    (void)p;
    return short16_v{};
#endif
}
inline short8_v lo8(short16_v x) { return __builtin_shufflevector(x, x, 0, 1, 2, 3, 4, 5, 6, 7); }
inline short8_v hi8(short16_v x) { return __builtin_shufflevector(x, x, 8, 9, 10, 11, 12, 13, 14, 15); }

inline uint8_v slm_read_u8(const float* p) {
#ifdef __SYCL_DEVICE_ONLY__
    return __spirv_SubgroupBlockReadINTEL<uint8_v>((const XS_SLM uint32_t*)p);
#else
    (void)p;
    return uint8_v{};
#endif
}

inline void slm_store_u8(void* p, uint8_v v) {
#ifdef __SYCL_DEVICE_ONLY__
    *(XS_SLM uint8_v*)p = v;
#else
    (void)p, (void)v;
#endif
}

inline uint16_v load_16x16(long base, int width_m1, int height_m1, int pitch_m1, int x, int y) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_subgroup_block_read_flat_u32_m16k16v1(base, width_m1, height_m1, pitch_m1, int2_v{x, y});
#else
    (void)base, (void)width_m1, (void)height_m1, (void)pitch_m1, (void)x, (void)y;
    return uint16_v{};
#endif
}

inline uint8_v load_8x16(long base, int width_m1, int height_m1, int pitch_m1, int x, int y) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(base, width_m1, height_m1, pitch_m1, int2_v{x, y});
#else
    (void)base, (void)width_m1, (void)height_m1, (void)pitch_m1, (void)x, (void)y;
    return uint8_v{};
#endif
}

inline void prefetch_16x16(long base, int width_m1, int height_m1, int pitch_m1, int x, int y) {
#ifdef __SYCL_DEVICE_ONLY__
    __builtin_IB_subgroup_block_read_prefetch_u32_m16k16v1(base, width_m1, height_m1, pitch_m1, int2_v{x, y}, 4);
#else
    (void)base, (void)width_m1, (void)height_m1, (void)pitch_m1, (void)x, (void)y;
#endif
}

inline void wg_barrier() {
#ifdef __SYCL_DEVICE_ONLY__
    __spirv_ControlBarrier(__spv::Scope::Workgroup, __spv::Scope::Workgroup, 0x110);
#endif
}
inline void wg_arrive() {
#ifdef __SYCL_DEVICE_ONLY__
    __spirv_MemoryBarrier(__spv::Scope::Workgroup, 0x104);
    __builtin_IB_thread_group_barrier_signal();
#endif
}
inline void wg_wait() {
#ifdef __SYCL_DEVICE_ONLY__
    __builtin_IB_thread_group_barrier_wait();
    __spirv_MemoryBarrier(__spv::Scope::Workgroup, 0x102);
#endif
}

inline int conv1d_no(int64_t O) { return O % 64 == 0 ? 4 : (O % 32 == 0 ? 2 : 1); }
inline int conv1d_so(int64_t O) { return O % 128 == 0 ? 2 : 1; }

struct Conv1dArgs {
    int C = 0, L = 0, O = 0;
    int kw = 0, dilation = 1, pad_left = 0, n_cols = 0, n_groups = 0;
    int col_blocks = 0, o_groups = 0, og_chunk = 1;
};

template <int NO, int SO>
struct Conv1dXmxKernel {
    static constexpr int kSC = 8;
    static constexpr int kBW = kSC * 16;   // 128 output positions per work-group
    static constexpr int kSgs = kSC * SO;  // 16 (SO=2) or 8 (SO=1) sub-groups per work-group
    static constexpr int kMaxCols = 256;   // 128 + max halo (<= 128)
    static constexpr int kNBuf = 3;
    static constexpr int kBufHalves = kMaxCols * 16;  // 8 KB per ring slot
    static constexpr int kSlmHalves = std::max(kNBuf * kBufHalves, kSgs * 512);  // 24 KB ring / 16 KB output staging

    const float* x;
    const uint32_t* wp;
    const float* bias;
    float* out;
    Conv1dArgs a;
    sycl::local_accessor<half, 1> slm;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<16>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int so = sgi / kSC, sc = sgi % kSC;

        const int wg = static_cast<int>(it.get_group(0));
        const int per_chunk = a.col_blocks * a.og_chunk;
        const int rem = wg % per_chunk;
        const int og = ((wg / per_chunk) * a.og_chunk + rem % a.og_chunk) * SO + so;
        const int cbk = rem / a.og_chunk;
        const int j0 = cbk * kBW;
        half* slm0 = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        const int ncb = a.C / 16;
        const int64_t L64 = a.L;

        // Stage 16 input channels x a.n_cols positions into ring slot cb % 3 as [pos][16 halves].
        const auto stage = [&](int cb) {
            half* buf = slm0 + (cb % kNBuf) * kBufHalves;
            for (int g = sgi; g < a.n_groups; g += kSgs) {
                const int spos = 16 * g + lane;
                const int col = j0 - a.pad_left + spos;
                const bool ok = col >= 0 && col < a.L;
                const float* src = x + static_cast<int64_t>(cb) * 16 * L64 + col;
                sycl::vec<float, 16> fv;
                #pragma unroll
                for (int c = 0; c < 16; ++c) fv[c] = ok ? src[c * L64] : 0.0f;
                if (spos < a.n_cols) slm_store_u8(buf + spos * 16, sycl::bit_cast<uint8_v>(fv.template convert<half>()));
            }
        };

        float8_v acc[2][NO];
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int n = 0; n < NO; ++n) acc[h][n] = 0.0f;

        const long wbase = reinterpret_cast<long>(wp);
        const int wrows_m1 = a.o_groups * SO * ncb * a.kw * NO * 8 - 1;
        const int ot0 = og * NO;
        const int w_pieces = (a.kw * NO * 8 + 15) / 16;

        const auto prefetch_w = [&](int cb) {
            const int y0 = (og * ncb + cb) * a.kw * NO * 8;
            for (int p = sc; p < w_pieces; p += kSC) prefetch_16x16(wbase, 63, wrows_m1, 63, 0, y0 + 16 * p);
        };

        const auto compute = [&](int cb) {
            const half* buf = slm0 + (cb % kNBuf) * kBufHalves;
            const int y_cb = (og * ncb + cb) * a.kw * NO * 8;
            for (int t = 0; t < a.kw; ++t) {
                const short16_v av = slm_read2(buf + (sc * 16 + t * a.dilation) * 16);
                const short8_v a0 = lo8(av), a1 = hi8(av);
                const int y = y_cb + t * NO * 8;
                #pragma unroll
                for (int n = 0; n < NO; n += 2) {
                    int8_v b0, b1;
                    if constexpr (NO >= 2) {
                        const uint16_v w2 = load_16x16(wbase, 63, wrows_m1, 63, 0, y + n * 8);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            b0[j] = static_cast<int>(w2[j]);
                            b1[j] = static_cast<int>(w2[8 + j]);
                        }
                        acc[0][n] = dpas(acc[0][n], a0, b0);
                        acc[1][n] = dpas(acc[1][n], a1, b0);
                        acc[0][n + 1] = dpas(acc[0][n + 1], a0, b1);
                        acc[1][n + 1] = dpas(acc[1][n + 1], a1, b1);
                    } else {
                        const uint8_v w1 = load_8x16(wbase, 63, wrows_m1, 63, 0, y + n * 8);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) b0[j] = static_cast<int>(w1[j]);
                        acc[0][n] = dpas(acc[0][n], a0, b0);
                        acc[1][n] = dpas(acc[1][n], a1, b0);
                    }
                }
            }
        };

        prefetch_w(0);
        if (ncb > 1) prefetch_w(1);
        stage(0);
        if (ncb > 1) stage(1);
        wg_barrier();
        for (int cb = 0; cb < ncb; ++cb) {
            if (cb + 2 < ncb) prefetch_w(cb + 2);
            compute(cb);
            if (cb > 0) wg_wait();
            if (cb + 2 < ncb) stage(cb + 2);
            wg_arrive();
        }
        wg_wait();

        // Output epilogue: transpose [16 oc][16 pos] through each sub-group's 1 KB SLM tile and store coalesced along L.
        float* os = reinterpret_cast<float*>(slm0) + sgi * 256;
        const int col = j0 + sc * 16 + lane;
        const bool col_ok = col < a.L;
        #pragma unroll
        for (int n = 0; n < NO; ++n) {
            const int o = (ot0 + n) * 16 + lane;
            const float bv = bias != nullptr && o < a.O ? bias[o] : 0.0f;
            slm_store_u8(os + lane * 16, sycl::bit_cast<uint8_v>(acc[0][n] + bv));
            slm_store_u8(os + lane * 16 + 8, sycl::bit_cast<uint8_v>(acc[1][n] + bv));
            sycl::group_barrier(sg);
            #pragma unroll
            for (int half8 = 0; half8 < 2; ++half8) {
                const uint8_v v = slm_read_u8(os + half8 * 128);
                const int o8 = (ot0 + n) * 16 + 8 * half8;
                if (col_ok) {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (o8 + k < a.O) out[(o8 + k) * L64 + col] = sycl::bit_cast<float>(v[k]);
                    }
                }
            }
            sycl::group_barrier(sg);
        }
    }
};

template <int NO, int SO>
void launch_1d(sycl::queue& q, const float* x, const void* wp, const float* bias, float* out, int C, int L, int O,
               int kw, int dilation, int pad_left, int pad_right) {
    using K = Conv1dXmxKernel<NO, SO>;
    Conv1dArgs a;
    a.C = C;
    a.L = L;
    a.O = O;
    a.kw = kw;
    a.dilation = dilation;
    a.pad_left = pad_left;
    a.n_cols = K::kBW + pad_left + pad_right;
    a.n_groups = (a.n_cols + 15) / 16;
    a.col_blocks = (L + K::kBW - 1) / K::kBW;
    a.o_groups = (O / 16) / (NO * SO);
    a.og_chunk = 1;
    for (int g = std::min(a.o_groups, 8); g >= 1; --g) {
        if (a.o_groups % g == 0) {
            a.og_chunk = g;
            break;
        }
    }
    const size_t wgs = static_cast<size_t>(a.col_blocks) * a.o_groups;
    syclex::submit(q, [&](sycl::handler& h) {
        K kernel{x, static_cast<const uint32_t*>(wp), bias, out, a,
                 sycl::local_accessor<half, 1>(sycl::range<1>(K::kSlmHalves), h)};
        syclex::nd_launch(h, sycl::nd_range<1>(wgs * K::kSgs * 16, K::kSgs * 16), kernel);
    });
}

}  // namespace

bool conv1d_xmx_fits(int64_t c, int64_t o, int kw, int dilation, int pad_left, int pad_right) {
    return c >= 16 && c % 16 == 0 && o >= 16 && o % 16 == 0 && kw >= 1 && kw <= 15 && dilation >= 1 && pad_left >= 0 &&
           pad_right >= 0 && pad_left + pad_right == dilation * (kw - 1) && pad_left + pad_right <= 128;
}

size_t conv1d_xmx_packed_bytes(int64_t o, int64_t c, int kw) {
    return static_cast<size_t>(o * c * kw) * sizeof(half);
}

void conv1d_xmx_pack(sycl::queue& q, const half* w, void* packed, int64_t o, int64_t c, int kw) {
    const int64_t NO = conv1d_no(o);
    const int64_t ncb = c / 16;
    auto* dst = static_cast<uint32_t*>(packed);
    const size_t n = conv1d_xmx_packed_bytes(o, c, kw) / 4;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        const int64_t l = i % 16, j = (i / 16) % 8, blk = i / 128;  // blk = ((og * ncb + cb) * kw + t) * NO + nt
        const int64_t nt = blk % NO, t = (blk / NO) % kw, cb = (blk / (NO * kw)) % ncb, og = blk / (NO * kw * ncb);
        const int64_t oc = (og * NO + nt) * 16 + l, ic = cb * 16 + 2 * j;
        const auto lo = sycl::bit_cast<uint16_t>(w[(oc * c + ic) * kw + t]);
        const auto hi = sycl::bit_cast<uint16_t>(w[(oc * c + ic + 1) * kw + t]);
        dst[i] = lo | (uint32_t{hi} << 16);
    });
}

void conv1d_xmx(sycl::queue& q, const float* x, const void* packed, const float* bias, float* out, int64_t c, int64_t l,
                int64_t o, int kw, int dilation, int pad_left, int pad_right) {
    XS_CHECK(conv1d_xmx_fits(c, o, kw, dilation, pad_left, pad_right), "sycl conv1d_xmx: unsupported shape C=", c,
             " O=", o, " kw=", kw, " dil=", dilation);
    const int ci = static_cast<int>(c), li = static_cast<int>(l), oi = static_cast<int>(o);
    const int no = conv1d_no(o), so = conv1d_so(o);
    if (no == 4 && so == 2) return launch_1d<4, 2>(q, x, packed, bias, out, ci, li, oi, kw, dilation, pad_left, pad_right);
    if (no == 4 && so == 1) return launch_1d<4, 1>(q, x, packed, bias, out, ci, li, oi, kw, dilation, pad_left, pad_right);
    if (no == 2 && so == 1) return launch_1d<2, 1>(q, x, packed, bias, out, ci, li, oi, kw, dilation, pad_left, pad_right);
    launch_1d<1, 1>(q, x, packed, bias, out, ci, li, oi, kw, dilation, pad_left, pad_right);
}

}  // namespace xs::sycl_be
