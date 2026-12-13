// Norms: RMSNorm by rows or along a strided axis (a map's channels at each pixel), LayerNorm, L2 clipping.

#include "backend/sycl/residual/sycl_residual.h"

#include <cstdint>

#include "backend/sycl/core/sycl_core.h"
#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/core/sycl_unary.h"

namespace xs::sycl_be {

namespace {
// Rows whose lanes take 8 columns as two interleaved runs of 4 (a sub-group's loads and stores 256 contiguous bytes):
// whole sub-groups of 8 columns a lane, at most 1,024 lanes a row.
bool interleaves(int64_t width) {
    return width % (8 * kSubGroup) == 0 && width / 8 <= 1024;
}
// Column j (0 or 1: the lane's first or second run of 4) of lane `local` of a row: 4 l + 64 j past its sub-group's 128.
inline int64_t run_at(int64_t local, int j) {
    return local / kSubGroup * 8 * kSubGroup + local % kSubGroup * 4 + j * 4 * kSubGroup;
}
}  // namespace

template <typename Y>
void rms_norm(sycl::queue& q, const float* x, const float* w, const float* bias, Y* y, int64_t rows, int64_t width,
              float eps, int64_t w_rows) {
    // Rows a load divides, on memory that aligns one (the arena's, a weight's): a lane reads its elements in one
    // load and keeps them from the sum to the scaling, where a lane striding the row reads each twice, one after
    // another. A work-group is a row.
    constexpr int kLoad = 8;
    const auto aligned = [](const void* p, size_t to) { return reinterpret_cast<uintptr_t>(p) % to == 0; };
    if (interleaves(width) && aligned(x, 16) && aligned(y, 4 * sizeof(Y)) && aligned(w, 16) && aligned(bias, 16)) {
        // the lane's 8 as two interleaved runs of 4 (run_at): a sub-group's loads and stores contiguous
        const auto lanes = static_cast<size_t>(width / kLoad);
        syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * lanes, lanes),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
            using V4 = sycl::vec<float, 4>;
            const auto local = static_cast<int64_t>(it.get_local_id(0));
            const auto row = static_cast<int64_t>(it.get_group(0));
            const int64_t c[2] = {run_at(local, 0), run_at(local, 1)};
            V4 v[2];
            float sq = 0.0f;
            for (int j = 0; j < 2; ++j) {
                v[j] = *reinterpret_cast<const V4*>(x + row * width + c[j]);
                const V4 s2 = v[j] * v[j];
                sq += (s2[0] + s2[1]) + (s2[2] + s2[3]);
            }
            const float sum = sycl::reduce_over_group(it.get_group(), sq, sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(sum / static_cast<float>(width) + eps);
            for (int j = 0; j < 2; ++j) {
                V4 out = v[j] * inv;
                if (w != nullptr) out *= *reinterpret_cast<const V4*>(w + row % w_rows * width + c[j]);
                if (bias != nullptr) out += *reinterpret_cast<const V4*>(bias + c[j]);
                *reinterpret_cast<sycl::vec<Y, 4>*>(y + row * width + c[j]) = out.template convert<Y>();
            }
        });
        return;
    }
    if (width % kLoad == 0 && width / kLoad <= 1024 && aligned(x, kLoad * sizeof(float)) &&
        aligned(y, kLoad * sizeof(Y)) && aligned(w, kLoad * sizeof(float)) && aligned(bias, kLoad * sizeof(float))) {
        const auto lanes = static_cast<size_t>(width / kLoad);
        syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * lanes, lanes), [=](sycl::nd_item<1> it) {
            using Load = sycl::vec<float, kLoad>;
            const auto in_row = static_cast<int64_t>(it.get_local_id(0)) * kLoad;
            const auto at = static_cast<int64_t>(it.get_group(0)) * width + in_row;
            const Load v = *reinterpret_cast<const Load*>(x + at);
            const Load sq = v * v;
            const sycl::vec<float, 4> s4 = sq.lo() + sq.hi();
            const sycl::vec<float, 2> s2 = s4.lo() + s4.hi();
            const float sum = sycl::reduce_over_group(it.get_group(), s2[0] + s2[1], sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(sum / static_cast<float>(width) + eps);
            Load out = v * inv;
            if (w != nullptr) {
                const int64_t w_at = static_cast<int64_t>(it.get_group(0)) % w_rows * width + in_row;
                out *= *reinterpret_cast<const Load*>(w + w_at);
            }
            if (bias != nullptr) out += *reinterpret_cast<const Load*>(bias + in_row);
            *reinterpret_cast<sycl::vec<Y, kLoad>*>(y + at) = out.template convert<Y>();
        });
        return;
    }
    const size_t wg = width >= 1024 ? 512 : (width >= 256 ? 256 : 128);
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * wg, wg), [=](sycl::nd_item<1> it) {
        const int64_t r = static_cast<int64_t>(it.get_group(0));
        const float* xr = x + r * width;
        const float* wr = w != nullptr ? w + r % w_rows * width : nullptr;
        Y* yr = y + r * width;
        float sum = 0.0f;
        for (int64_t i = static_cast<int64_t>(it.get_local_id(0)); i < width; i += static_cast<int64_t>(wg))
            sum += xr[i] * xr[i];
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(sum / static_cast<float>(width) + eps);
        for (int64_t i = static_cast<int64_t>(it.get_local_id(0)); i < width; i += static_cast<int64_t>(wg))
            yr[i] = static_cast<Y>((wr != nullptr ? xr[i] * inv * wr[i] : xr[i] * inv) +
                                   (bias != nullptr ? bias[i] : 0.0f));
    });
}

// rms_norm's structure (a work-group a row, a lane's 8 values kept from the sum to the scaling) with the gate in the
// same pass: the bits of rms_norm into f32 and then act_mul. Xenithium's gated norm (gdn_rows.cpp, step 6) is one pass
// too.
template <UnaryOp Act, typename Y>
void rms_norm_gated_t(sycl::queue& q, const float* x, const float* w, const float* z, Y* y, int64_t rows, int64_t width,
                      float eps, int64_t swap_a, int64_t swap_b) {
    // row r of y (a token's head h of a b) reads x's row of the head before the swap: (h % a) b + h / a
    const int64_t heads = swap_a * swap_b;
    const auto x_row = [=](int64_t r) {
        if (heads == 0) return r;
        const int64_t h = r % heads;
        return r - h + (h % swap_a) * swap_b + h / swap_a;
    };
    constexpr int kLoad = 8;
    const auto aligned = [](const void* p, size_t to) { return reinterpret_cast<uintptr_t>(p) % to == 0; };
    if (interleaves(width) && aligned(x, 16) && aligned(z, 16) && aligned(y, 4 * sizeof(Y)) && aligned(w, 16)) {
        // the lane's 8 as two interleaved runs of 4 (run_at): a sub-group's loads and stores contiguous
        const auto lanes = static_cast<size_t>(width / kLoad);
        syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * lanes, lanes),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
            using V4 = sycl::vec<float, 4>;
            const auto local = static_cast<int64_t>(it.get_local_id(0));
            const auto r = static_cast<int64_t>(it.get_group(0));
            const int64_t xr = x_row(r);
            const int64_t c[2] = {run_at(local, 0), run_at(local, 1)};
            V4 v[2];
            float sq = 0.0f;
            for (int j = 0; j < 2; ++j) {
                v[j] = *reinterpret_cast<const V4*>(x + xr * width + c[j]);
                const V4 s2 = v[j] * v[j];
                sq += (s2[0] + s2[1]) + (s2[2] + s2[3]);
            }
            const float sum = sycl::reduce_over_group(it.get_group(), sq, sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(sum / static_cast<float>(width) + eps);
            for (int j = 0; j < 2; ++j) {
                V4 out = v[j] * inv;
                out *= *reinterpret_cast<const V4*>(w + c[j]);
                const V4 g = *reinterpret_cast<const V4*>(z + r * width + c[j]);
                V4 gated;
                for (int i = 0; i < 4; ++i) gated[i] = apply_unary<Act>(g[i], 0.0f, 0.0f) * out[i];
                *reinterpret_cast<sycl::vec<Y, 4>*>(y + r * width + c[j]) = gated.template convert<Y>();
            }
        });
        return;
    }
    if (width % kLoad == 0 && width / kLoad <= 1024 && aligned(x, kLoad * sizeof(float)) &&
        aligned(z, kLoad * sizeof(float)) && aligned(y, kLoad * sizeof(Y)) && aligned(w, kLoad * sizeof(float))) {
        const auto lanes = static_cast<size_t>(width / kLoad);
        syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * lanes, lanes), [=](sycl::nd_item<1> it) {
            using Load = sycl::vec<float, kLoad>;
            const auto in_row = static_cast<int64_t>(it.get_local_id(0)) * kLoad;
            const auto at = static_cast<int64_t>(it.get_group(0)) * width + in_row;
            const int64_t row = x_row(static_cast<int64_t>(it.get_group(0)));
            const Load v = *reinterpret_cast<const Load*>(x + row * width + in_row);
            const Load sq = v * v;
            const sycl::vec<float, 4> s4 = sq.lo() + sq.hi();
            const sycl::vec<float, 2> s2 = s4.lo() + s4.hi();
            const float sum = sycl::reduce_over_group(it.get_group(), s2[0] + s2[1], sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(sum / static_cast<float>(width) + eps);
            Load out = v * inv;
            out *= *reinterpret_cast<const Load*>(w + in_row);
            const Load g = *reinterpret_cast<const Load*>(z + at);
            Load gated;
            #pragma unroll
            for (int i = 0; i < kLoad; ++i) gated[i] = apply_unary<Act>(g[i], 0.0f, 0.0f) * out[i];
            *reinterpret_cast<sycl::vec<Y, kLoad>*>(y + at) = gated.template convert<Y>();
        });
        return;
    }
    const size_t wg = width >= 1024 ? 512 : (width >= 256 ? 256 : 128);
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * wg, wg), [=](sycl::nd_item<1> it) {
        const int64_t r = static_cast<int64_t>(it.get_group(0));
        const float* xr = x + x_row(r) * width;
        const float* zr = z + r * width;
        Y* yr = y + r * width;
        float sum = 0.0f;
        for (int64_t i = static_cast<int64_t>(it.get_local_id(0)); i < width; i += static_cast<int64_t>(wg))
            sum += xr[i] * xr[i];
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(sum / static_cast<float>(width) + eps);
        for (int64_t i = static_cast<int64_t>(it.get_local_id(0)); i < width; i += static_cast<int64_t>(wg))
            yr[i] = static_cast<Y>(apply_unary<Act>(zr[i], 0.0f, 0.0f) * (xr[i] * inv * w[i]));
    });
}

template <typename Y>
void rms_norm_gated(sycl::queue& q, const float* x, const float* w, const float* z, UnaryOp act, Y* y, int64_t rows,
                    int64_t width, float eps, int64_t swap_a, int64_t swap_b) {
    if (act == UnaryOp::Silu) return rms_norm_gated_t<UnaryOp::Silu>(q, x, w, z, y, rows, width, eps, swap_a, swap_b);
    rms_norm_gated_t<UnaryOp::Sigmoid>(q, x, w, z, y, rows, width, eps, swap_a, swap_b);
}

namespace {

// A work-group a row, a lane's 8 columns as two interleaved runs of 4 (run_at), so each load and store of a sub-group
// is 256 contiguous bytes: runs of 8 a lane streamed the B60's f32 stores at two thirds of the rate
// (sycl_gated_residual.cpp), rms_norm's rows at 59 % of the bandwidth where this reaches 89 %.
template <typename Y>
void add_rms_norm_t(sycl::queue& q, const float* a, const float* b, const float* w, float* sum, Y* y, int64_t rows,
                    int64_t width, float eps) {
    using V4 = sycl::vec<float, 4>;
    const auto items = static_cast<size_t>(width / 8);
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * items, items),
                      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        const auto local = static_cast<int64_t>(it.get_local_id(0));
        const auto row = static_cast<int64_t>(it.get_group(0));
        const int64_t c[2] = {run_at(local, 0), run_at(local, 1)};
        V4 v[2];
        float sq = 0.0f;
        for (int j = 0; j < 2; ++j) {
            const int64_t o = row * width + c[j];
            v[j] = *reinterpret_cast<const V4*>(a + o) + *reinterpret_cast<const V4*>(b + o);
            *reinterpret_cast<V4*>(sum + o) = v[j];
            const V4 s2 = v[j] * v[j];
            sq += (s2[0] + s2[1]) + (s2[2] + s2[3]);
        }
        const float total = sycl::reduce_over_group(it.get_group(), sq, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(total / static_cast<float>(width) + eps);
        for (int j = 0; j < 2; ++j) {
            const V4 out = v[j] * inv * *reinterpret_cast<const V4*>(w + c[j]);
            *reinterpret_cast<sycl::vec<Y, 4>*>(y + row * width + c[j]) = out.template convert<Y>();
        }
    });
}

}  // namespace

bool add_rms_norm_fits(const void* a, const void* b, const void* w, const void* sum, const void* y, int64_t width) {
    const auto aligned = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
    return interleaves(width) && aligned(a) && aligned(b) && aligned(w) && aligned(sum) && aligned(y);
}

template <typename Y>
void add_rms_norm(sycl::queue& q, const float* a, const float* b, const float* w, float* sum, Y* y, int64_t rows,
                  int64_t width, float eps) {
    add_rms_norm_t(q, a, b, w, sum, y, rows, width, eps);
}

namespace {

template <int VEC>
struct alignas(4 * VEC) AdaFV {
    float v[VEC];
};

template <typename Y, int VEC>
struct alignas(sizeof(Y) * VEC) AdaYV {
    Y v[VEC];
};

template <typename Y, int VEC, int K>
struct AdaRmsGatedKernel {
    const float* h;
    const float* o;
    const float* gate;
    const float* scale;
    const float* shift;
    float* h_out;
    Y* y;
    int width;
    float eps;
    bool add_one;
    sycl::local_accessor<float, 1> slm;

    static constexpr bool PRE = (K <= 4);

    inline void compute(int64_t base, int idx, float (&v)[VEC], bool store) const {
        const int64_t off = base + static_cast<int64_t>(idx) * VEC;
        const int c = idx * VEC;
        const AdaFV<VEC> hv = *reinterpret_cast<const AdaFV<VEC>*>(h + off);
        const AdaFV<VEC> ov = *reinterpret_cast<const AdaFV<VEC>*>(o + off);
        AdaFV<VEC> r;
        if (gate != nullptr) {
            const AdaFV<VEC> gv = *reinterpret_cast<const AdaFV<VEC>*>(gate + c);
            #pragma unroll
            for (int j = 0; j < VEC; ++j) {
                r.v[j] = hv.v[j] + ov.v[j] * gv.v[j];
                v[j] = r.v[j];
            }
        } else {
            #pragma unroll
            for (int j = 0; j < VEC; ++j) {
                r.v[j] = hv.v[j] + ov.v[j];
                v[j] = r.v[j];
            }
        }
        if (store) *reinterpret_cast<AdaFV<VEC>*>(h_out + off) = r;
    }

    inline void finish_regs(int64_t base, int idx, const float (&v)[VEC], const float (&sc)[VEC],
                            const float (&sh)[VEC], float rstd) const {
        const int64_t off = base + static_cast<int64_t>(idx) * VEC;
        AdaYV<Y, VEC> out;
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            const float mult = add_one ? (1.0f + sc[j]) : sc[j];
            const float r = (v[j] * rstd) * mult + sh[j];
            out.v[j] = static_cast<Y>(r);
        }
        *reinterpret_cast<AdaYV<Y, VEC>*>(y + off) = out;
    }

    inline void finish(int64_t base, int idx, const float (&v)[VEC], float rstd) const {
        const int c = idx * VEC;
        AdaFV<VEC> sc, sh;
        if (scale != nullptr) {
            sc = *reinterpret_cast<const AdaFV<VEC>*>(scale + c);
        } else {
            #pragma unroll
            for (int j = 0; j < VEC; ++j) sc.v[j] = add_one ? 0.0f : 1.0f;
        }
        if (shift != nullptr) {
            sh = *reinterpret_cast<const AdaFV<VEC>*>(shift + c);
        } else {
            #pragma unroll
            for (int j = 0; j < VEC; ++j) sh.v[j] = 0.0f;
        }
        finish_regs(base, idx, v, sc.v, sh.v, rstd);
    }

    [[sycl::reqd_sub_group_size(kSubGroup)]] void operator()(sycl::nd_item<1> it) const {
        const int row = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int wg = static_cast<int>(it.get_local_range(0));
        const int nvec = width / VEC;
        const int64_t base = static_cast<int64_t>(row) * width;

        float cache[K][VEC];
        float scr[PRE ? K : 1][VEC];
        float shr[PRE ? K : 1][VEC];
        float ss = 0.0f;

        #pragma unroll
        for (int k = 0; k < K; ++k) {
            const int idx = lid + k * wg;
            if (idx < nvec) {
                compute(base, idx, cache[k], true);
                if constexpr (PRE) {
                    const int c = idx * VEC;
                    const AdaFV<VEC> sc =
                        scale != nullptr ? *reinterpret_cast<const AdaFV<VEC>*>(scale + c) : AdaFV<VEC>{};
                    const AdaFV<VEC> sh =
                        shift != nullptr ? *reinterpret_cast<const AdaFV<VEC>*>(shift + c) : AdaFV<VEC>{};
                    #pragma unroll
                    for (int j = 0; j < VEC; ++j) {
                        scr[k][j] = scale != nullptr ? sc.v[j] : (add_one ? 0.0f : 1.0f);
                        shr[k][j] = shift != nullptr ? sh.v[j] : 0.0f;
                    }
                }
                #pragma unroll
                for (int j = 0; j < VEC; ++j) ss += cache[k][j] * cache[k][j];
            } else {
                #pragma unroll
                for (int j = 0; j < VEC; ++j) cache[k][j] = 0.0f;
                if constexpr (PRE) {
                    #pragma unroll
                    for (int j = 0; j < VEC; ++j) {
                        scr[k][j] = 0.0f;
                        shr[k][j] = 0.0f;
                    }
                }
            }
        }
        for (int idx = lid + K * wg; idx < nvec; idx += wg) {
            float v[VEC];
            compute(base, idx, v, true);
            #pragma unroll
            for (int j = 0; j < VEC; ++j) ss += v[j] * v[j];
        }

        const sycl::sub_group sg = it.get_sub_group();
        const float s = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int nsg = static_cast<int>(sg.get_group_linear_range());
        if (sg.get_local_linear_id() == 0) slm[sgid] = s;
        sycl::group_barrier(it.get_group());
        float total = 0.0f;
        for (int i = 0; i < nsg; ++i) total += slm[i];

        const float rstd = 1.0f / sycl::sqrt(total / static_cast<float>(width) + eps);

        #pragma unroll
        for (int k = 0; k < K; ++k) {
            const int idx = lid + k * wg;
            if (idx < nvec) {
                if constexpr (PRE)
                    finish_regs(base, idx, cache[k], scr[k], shr[k], rstd);
                else
                    finish(base, idx, cache[k], rstd);
            }
        }
        for (int idx = lid + K * wg; idx < nvec; idx += wg) {
            float v[VEC];
            compute(base, idx, v, false);
            finish(base, idx, v, rstd);
        }
    }
};

template <typename Y, int VEC, int K>
void launch_adarms_k(sycl::queue& q, const float* h, const float* o, const float* gate, const float* scale,
                     const float* shift, float* h_out, Y* y, int rows, int width, float eps, bool add_one, int wg) {
    syclex::submit(q, [&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(32), cgh);
        AdaRmsGatedKernel<Y, VEC, K> k{h, o, gate, scale, shift, h_out, y, width, eps, add_one, slm};
        syclex::nd_launch(cgh, sycl::nd_range<1>(static_cast<size_t>(rows) * wg, wg), k);
    });
}

template <typename Y, int VEC>
void run_adarms_vec(sycl::queue& q, const float* h, const float* o, const float* gate, const float* scale,
                    const float* shift, float* h_out, Y* y, int rows, int width, float eps, bool add_one) {
    const int nvec = width / VEC;
    int wg = ((nvec + 3) / 4 + kSubGroup - 1) / kSubGroup * kSubGroup;
    if (wg > 256) wg = 256;
    if (wg < kSubGroup) wg = kSubGroup;
    const int need = (nvec + wg - 1) / wg;
    if (need <= 1)
        launch_adarms_k<Y, VEC, 1>(q, h, o, gate, scale, shift, h_out, y, rows, width, eps, add_one, wg);
    else if (need <= 2)
        launch_adarms_k<Y, VEC, 2>(q, h, o, gate, scale, shift, h_out, y, rows, width, eps, add_one, wg);
    else if (need <= 4)
        launch_adarms_k<Y, VEC, 4>(q, h, o, gate, scale, shift, h_out, y, rows, width, eps, add_one, wg);
    else if (need <= 8)
        launch_adarms_k<Y, VEC, 8>(q, h, o, gate, scale, shift, h_out, y, rows, width, eps, add_one, wg);
    else
        launch_adarms_k<Y, VEC, 12>(q, h, o, gate, scale, shift, h_out, y, rows, width, eps, add_one, wg);
}

}  // namespace

template <typename Y>
void adarmsnorm_gated_residual(sycl::queue& q, const float* h, const float* o, const float* gate, const float* scale,
                               const float* shift, float* h_out, Y* y, int64_t rows, int64_t width, float eps,
                               bool add_one) {
    if (rows <= 0 || width <= 0) return;
    const auto aligned = [](const void* p, uintptr_t a) {
        return p == nullptr || (reinterpret_cast<uintptr_t>(p) % a) == 0;
    };
    const int r = static_cast<int>(rows);
    const int w = static_cast<int>(width);
    const bool v4 = (w % 4 == 0) && aligned(h, 16) && aligned(o, 16) && aligned(gate, 16) && aligned(scale, 16) &&
                    aligned(shift, 16) && aligned(h_out, 16) && aligned(y, sizeof(Y) * 4);
    const bool v2 = (w % 2 == 0) && aligned(h, 8) && aligned(o, 8) && aligned(gate, 8) && aligned(scale, 8) &&
                    aligned(shift, 8) && aligned(h_out, 8) && aligned(y, sizeof(Y) * 2);
    if (v4)
        run_adarms_vec<Y, 4>(q, h, o, gate, scale, shift, h_out, y, r, w, eps, add_one);
    else if (v2)
        run_adarms_vec<Y, 2>(q, h, o, gate, scale, shift, h_out, y, r, w, eps, add_one);
    else
        run_adarms_vec<Y, 1>(q, h, o, gate, scale, shift, h_out, y, r, w, eps, add_one);
}

template <typename Y>
void layer_norm(sycl::queue& q, const float* x, const float* shift, const float* w, const float* b, Y* y, int64_t rows,
                int64_t width, float eps) {
    const size_t wg = width >= 1024 ? 512 : (width >= 256 ? 256 : 128);
    // no shift: a row that is always there (x), times zero
    const float* sp = shift != nullptr ? shift : x;
    const float on = shift != nullptr ? 1.0f : 0.0f;
    const bool affine = w != nullptr && b != nullptr;
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * wg, wg), [=](sycl::nd_item<1> it) {
        const int64_t r = static_cast<int64_t>(it.get_group(0));
        const float* xr = x + r * width;
        Y* yr = y + r * width;
        const auto lid = static_cast<int64_t>(it.get_local_id(0));
        float sum = 0.0f;
        for (int64_t i = lid; i < width; i += static_cast<int64_t>(wg))
            sum += xr[i] + on * sp[i];
        const float mean =
            sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / static_cast<float>(width);
        float sq = 0.0f;
        for (int64_t i = lid; i < width; i += static_cast<int64_t>(wg)) {
            const float d = xr[i] + on * sp[i] - mean;
            sq += d * d;
        }
        const float var = sycl::reduce_over_group(it.get_group(), sq, sycl::plus<float>()) / static_cast<float>(width);
        const float inv = 1.0f / sycl::sqrt(var + eps);
        for (int64_t i = lid; i < width; i += static_cast<int64_t>(wg)) {
            float v = (xr[i] + on * sp[i] - mean) * inv;
            if (affine) v = v * w[i] + b[i];
            yr[i] = static_cast<Y>(v);
        }
    });
}

template <typename Y>
void rms_norm_strided(sycl::queue& q, const float* x, const float* w, Y* y, int64_t outer, int64_t width,
                      int64_t inner, float eps) {
    // A work-item a vector, consecutive ones at consecutive inner positions: each step over the width reads and
    // writes a contiguous run across the work-items.
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(outer * inner)), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        const int64_t base = i / inner * width * inner + i % inner;
        const float* xv = x + base;
        float sum = 0.0f;
        for (int64_t c = 0; c < width; ++c) {
            const float v = xv[c * inner];
            sum += v * v;
        }
        const float inv = 1.0f / sycl::sqrt(sum / static_cast<float>(width) + eps);
        Y* yv = y + base;
        for (int64_t c = 0; c < width; ++c)
            yv[c * inner] = static_cast<Y>(w != nullptr ? xv[c * inner] * inv * w[c] : xv[c * inner] * inv);
    });
}

#define XS_INSTANTIATE_OUT(Y)                                                                                          \
    template void rms_norm<Y>(sycl::queue&, const float*, const float*, const float*, Y*, int64_t, int64_t, float,     \
                              int64_t);                                                                                \
    template void rms_norm_strided<Y>(sycl::queue&, const float*, const float*, Y*, int64_t, int64_t, int64_t, float); \
    template void rms_norm_gated<Y>(sycl::queue&, const float*, const float*, const float*, UnaryOp, Y*, int64_t,      \
                                    int64_t, float, int64_t, int64_t);                                                 \
    template void add_rms_norm<Y>(sycl::queue&, const float*, const float*, const float*, float*, Y*, int64_t,         \
                                  int64_t, float);                                                                     \
    template void adarmsnorm_gated_residual<Y>(sycl::queue&, const float*, const float*, const float*, const float*,   \
                                               const float*, float*, Y*, int64_t, int64_t, float, bool);               \
    template void layer_norm<Y>(sycl::queue&, const float*, const float*, const float*, const float*, Y*, int64_t,     \
                                int64_t, float);
XS_INSTANTIATE_OUT(float)
XS_INSTANTIATE_OUT(half)
#undef XS_INSTANTIATE_OUT

void instance_norm_adain(sycl::queue& q, const float* x, const float* scale, const float* bias, const float* alpha,
                         const float* beta, float leaky_slope, int act_kind, float* y, int64_t rows, int64_t width,
                         float eps) {
    if (rows <= 0 || width <= 0) return;
    const size_t wg = width >= 1024 ? 512 : (width >= 256 ? 256 : 128);
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * wg, wg), [=](sycl::nd_item<1> it) {
        const auto r = static_cast<int64_t>(it.get_group(0));
        const auto lid = static_cast<int64_t>(it.get_local_id(0));
        const auto stride = static_cast<int64_t>(wg);
        const float* xr = x + r * width;
        float* yr = y + r * width;
        float sum = 0.0f;
        for (int64_t i = lid; i < width; i += stride) sum += xr[i];
        const float mean =
            sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / static_cast<float>(width);
        float sq = 0.0f;
        for (int64_t i = lid; i < width; i += stride) {
            const float d = xr[i] - mean;
            sq += d * d;
        }
        const float var = sycl::reduce_over_group(it.get_group(), sq, sycl::plus<float>()) / static_cast<float>(width);
        const float a_mul = (1.0f / sycl::sqrt(var + eps)) * scale[r];
        const float b_add = bias[r] - mean * a_mul;
        if (act_kind == 1) {
            const float al = alpha[r];
            const float be = beta[r];
            for (int64_t i = lid; i < width; i += stride) {
                const float u = xr[i] * a_mul + b_add;
                const float s = sycl::sin(al * u);
                yr[i] = u + be * (s * s);
            }
        } else if (act_kind == 2) {
            for (int64_t i = lid; i < width; i += stride) {
                const float u = xr[i] * a_mul + b_add;
                yr[i] = u > 0.0f ? u : u * leaky_slope;
            }
        } else {
            for (int64_t i = lid; i < width; i += stride) {
                yr[i] = xr[i] * a_mul + b_add;
            }
        }
    });
}

void group_norm(sycl::queue& q, const float* x, const float* w, const float* b, float* y, int64_t n, int64_t c,
                int64_t spatial, int64_t groups, float eps) {
    if (n <= 0 || c <= 0 || spatial <= 0 || groups <= 0) return;
    const int64_t c_per_g = c / groups;
    const int64_t group_elems = c_per_g * spatial;
    const size_t wg = group_elems >= 1024 ? 512 : (group_elems >= 256 ? 256 : 128);
    const size_t total_groups = static_cast<size_t>(n * groups);
    syclex::nd_launch(q, sycl::nd_range<1>(total_groups * wg, wg), [=](sycl::nd_item<1> it) {
        const auto ng = static_cast<int64_t>(it.get_group(0));
        const int64_t batch = ng / groups;
        const int64_t g = ng % groups;
        const int64_t c0 = g * c_per_g;
        const auto lid = static_cast<int64_t>(it.get_local_id(0));
        const auto stride = static_cast<int64_t>(wg);
        const float* gx = x + (batch * c + c0) * spatial;
        float* gy = y + (batch * c + c0) * spatial;
        float sum = 0.0f;
        for (int64_t i = lid; i < group_elems; i += stride) sum += gx[i];
        const float mean =
            sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / static_cast<float>(group_elems);
        float sq = 0.0f;
        for (int64_t i = lid; i < group_elems; i += stride) {
            const float d = gx[i] - mean;
            sq += d * d;
        }
        const float var =
            sycl::reduce_over_group(it.get_group(), sq, sycl::plus<float>()) / static_cast<float>(group_elems);
        const float inv = 1.0f / sycl::sqrt(var + eps);
        for (int64_t i = lid; i < group_elems; i += stride) {
            const int64_t ch = c0 + i / spatial;
            gy[i] = (gx[i] - mean) * inv * w[ch] + b[ch];
        }
    });
}

void l2_clip(sycl::queue& q, const float* x, float* y, int64_t rows, int64_t width, float threshold, float eps) {
    const size_t wg = width >= 1024 ? 512 : (width >= 256 ? 256 : (width >= 128 ? 128 : (width >= 32 ? 32 : 16)));
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * wg, wg), [=](sycl::nd_item<1> it) {
        const int64_t r = static_cast<int64_t>(it.get_group(0));
        const float* xr = x + r * width;
        float* yr = y + r * width;
        float sum = 0.0f;
        for (int64_t i = static_cast<int64_t>(it.get_local_id(0)); i < width; i += static_cast<int64_t>(wg))
            sum += xr[i] * xr[i];
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        const float factor = sycl::fmin(1.0f, threshold / (sycl::sqrt(sum) + eps));
        for (int64_t i = static_cast<int64_t>(it.get_local_id(0)); i < width; i += static_cast<int64_t>(wg))
            yr[i] = xr[i] * factor;
    });
}

}  // namespace xs::sycl_be
