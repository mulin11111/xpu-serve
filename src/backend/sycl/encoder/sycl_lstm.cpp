// 1-layer bidirectional LSTM (graph.h BiLstm):
//   1) Two batched XMX/oneMKL GEMMs compute input projections ih_fwd, ih_bwd [T, 4H] for all timesteps at once.
//   2) One single SYCL launch of 2 work-groups (WG 0 = forward 0..T-1, WG 1 = backward T-1..0 concurrently) runs
//      the recurrent step with double-buffered h[2][H] in SLM (only 1 barrier per timestep), fused biases in SLM,
//      and vectorized 128-bit coalesced subgroup dot products over w_hh [4H, H].

#include "backend/sycl/encoder/sycl_encoder.h"

#include <cstdint>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/gemm/sycl_matmul.h"
#include "util/error.h"

namespace xs::sycl_be {

namespace {

size_t align_up(size_t n) { return (n + 255u) & ~size_t{255u}; }

// Fast vectorized specialization for half weights with hidden % 128 == 0 and hidden <= 512 (e.g. H=256, 512).
// 32 subgroups (512 threads) per direction; each lane caches its hidden/16 elements of h_cur in registers once per
// timestep and reads w_hh via 128-bit vec<half, 8> loads (256 contiguous bytes per subgroup).
void bilstm_recur_half_vec(sycl::queue& q, const float* ih_fwd, const float* ih_bwd, const half* w_hh,
                           const float* b_ih, const float* b_hh, const half* w_hh_r, const float* b_ih_r,
                           const float* b_hh_r, float* out, int64_t t, int64_t hidden) {
    constexpr int kSg = 16;
    constexpr int kWg = 512;
    constexpr int kSgs = kWg / kSg;  // 32 subgroups
    const int64_t h4 = 4 * hidden;
    const int chunks = static_cast<int>(hidden / (kSg * 8));  // 2 for H=256, 4 for H=512
    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> h_buf(sycl::range<1>(static_cast<size_t>(2 * hidden)), h);
        sycl::local_accessor<float, 1> c_st(sycl::range<1>(static_cast<size_t>(hidden)), h);
        sycl::local_accessor<float, 1> bias(sycl::range<1>(static_cast<size_t>(h4)), h);
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(2 * kWg), kWg),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            using H8 = sycl::vec<half, 8>;
            using F8 = sycl::vec<float, 8>;
            const auto g = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int dir = static_cast<int>(it.get_group(0));
            const int lid = static_cast<int>(it.get_local_id(0));
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());

            const float* ih_all = dir == 0 ? ih_fwd : ih_bwd;
            const half* whh = dir == 0 ? w_hh : w_hh_r;
            const float* bih = dir == 0 ? b_ih : b_ih_r;
            const float* bhh = dir == 0 ? b_hh : b_hh_r;

            for (int64_t j = lid; j < hidden; j += kWg) {
                h_buf[j] = 0.0f;
                c_st[j] = 0.0f;
            }
            for (int64_t j = lid; j < h4; j += kWg) bias[j] = bih[j] + bhh[j];
            sycl::group_barrier(g);

            F8 h_reg[4];
            for (int64_t step = 0; step < t; ++step) {
                const int cur_off = static_cast<int>((step & 1) * hidden);
                const int nxt_off = static_cast<int>(((step + 1) & 1) * hidden);
                const int64_t pos = dir == 0 ? step : (t - 1 - step);
                const float* ih_t = ih_all + pos * h4;
                float* out_t = out + pos * (2 * hidden) + dir * hidden;

                // Cache this lane's elements of h_cur in registers once per timestep
                for (int c = 0; c < chunks; ++c) {
                    const int base = (c * kSg + lane) * 8;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) h_reg[c][u] = h_buf[cur_off + base + u];
                }

                for (int64_t j = sg_id; j < hidden; j += kSgs) {
                    const half* wi = whh + j * hidden;
                    const half* wf = whh + (hidden + j) * hidden;
                    const half* wg_p = whh + (2 * hidden + j) * hidden;
                    const half* wo = whh + (3 * hidden + j) * hidden;
                    float si = 0.0f, sf = 0.0f, sg_v = 0.0f, so = 0.0f;
                    for (int c = 0; c < chunks; ++c) {
                        const int base = (c * kSg + lane) * 8;
                        const F8 hv = h_reg[c];
                        const F8 vi = (*reinterpret_cast<const H8*>(wi + base)).template convert<float>() * hv;
                        const F8 vf = (*reinterpret_cast<const H8*>(wf + base)).template convert<float>() * hv;
                        const F8 vg = (*reinterpret_cast<const H8*>(wg_p + base)).template convert<float>() * hv;
                        const F8 vo = (*reinterpret_cast<const H8*>(wo + base)).template convert<float>() * hv;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            si += vi[u];
                            sf += vf[u];
                            sg_v += vg[u];
                            so += vo[u];
                        }
                    }
                    si = sycl::reduce_over_group(sg, si, sycl::plus<float>());
                    sf = sycl::reduce_over_group(sg, sf, sycl::plus<float>());
                    sg_v = sycl::reduce_over_group(sg, sg_v, sycl::plus<float>());
                    so = sycl::reduce_over_group(sg, so, sycl::plus<float>());
                    if (lane == 0) {
                        const float gi = 1.0f / (1.0f + sycl::exp(-(si + ih_t[j] + bias[j])));
                        const float gf = 1.0f / (1.0f + sycl::exp(-(sf + ih_t[hidden + j] + bias[hidden + j])));
                        const float gg = sycl::tanh(sg_v + ih_t[2 * hidden + j] + bias[2 * hidden + j]);
                        const float go = 1.0f / (1.0f + sycl::exp(-(so + ih_t[3 * hidden + j] + bias[3 * hidden + j])));
                        const float cn = gf * c_st[j] + gi * gg;
                        const float hn = go * sycl::tanh(cn);
                        c_st[j] = cn;
                        h_buf[nxt_off + j] = hn;
                        out_t[j] = hn;
                    }
                }
                sycl::group_barrier(g);
            }
        });
    });
}

template <typename W>
void bilstm_recur(sycl::queue& q, const float* ih_fwd, const float* ih_bwd, const W* w_hh, const float* b_ih,
                  const float* b_hh, const W* w_hh_r, const float* b_ih_r, const float* b_hh_r, float* out, int64_t t,
                  int64_t hidden) {
    if constexpr (std::is_same_v<W, half>) {
        if (hidden % 128 == 0 && hidden <= 512) {
            bilstm_recur_half_vec(q, ih_fwd, ih_bwd, w_hh, b_ih, b_hh, w_hh_r, b_ih_r, b_hh_r, out, t, hidden);
            return;
        }
    }
    constexpr int kSg = 16;
    constexpr int kWg = 512;
    constexpr int kSgs = kWg / kSg;
    const int64_t h4 = 4 * hidden;
    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> h_buf(sycl::range<1>(static_cast<size_t>(2 * hidden)), h);
        sycl::local_accessor<float, 1> c_st(sycl::range<1>(static_cast<size_t>(hidden)), h);
        sycl::local_accessor<float, 1> bias(sycl::range<1>(static_cast<size_t>(h4)), h);
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(2 * kWg), kWg),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            const auto g = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int dir = static_cast<int>(it.get_group(0));
            const int lid = static_cast<int>(it.get_local_id(0));
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());

            const float* ih_all = dir == 0 ? ih_fwd : ih_bwd;
            const W* whh = dir == 0 ? w_hh : w_hh_r;
            const float* bih = dir == 0 ? b_ih : b_ih_r;
            const float* bhh = dir == 0 ? b_hh : b_hh_r;

            for (int64_t j = lid; j < hidden; j += kWg) {
                h_buf[j] = 0.0f;
                c_st[j] = 0.0f;
            }
            for (int64_t j = lid; j < h4; j += kWg) bias[j] = bih[j] + bhh[j];
            sycl::group_barrier(g);

            for (int64_t step = 0; step < t; ++step) {
                const int64_t cur_off = (step & 1) * hidden;
                const int64_t nxt_off = ((step + 1) & 1) * hidden;
                const int64_t pos = dir == 0 ? step : (t - 1 - step);
                const float* ih_t = ih_all + pos * h4;
                float* out_t = out + pos * (2 * hidden) + dir * hidden;

                for (int64_t j = sg_id; j < hidden; j += kSgs) {
                    const W* wi = whh + j * hidden;
                    const W* wf = whh + (hidden + j) * hidden;
                    const W* wg_p = whh + (2 * hidden + j) * hidden;
                    const W* wo = whh + (3 * hidden + j) * hidden;
                    float si = 0.0f, sf = 0.0f, sg_v = 0.0f, so = 0.0f;
                    for (int64_t k = lane; k < hidden; k += kSg) {
                        const float hk = h_buf[cur_off + k];
                        si += static_cast<float>(wi[k]) * hk;
                        sf += static_cast<float>(wf[k]) * hk;
                        sg_v += static_cast<float>(wg_p[k]) * hk;
                        so += static_cast<float>(wo[k]) * hk;
                    }
                    si = sycl::reduce_over_group(sg, si, sycl::plus<float>());
                    sf = sycl::reduce_over_group(sg, sf, sycl::plus<float>());
                    sg_v = sycl::reduce_over_group(sg, sg_v, sycl::plus<float>());
                    so = sycl::reduce_over_group(sg, so, sycl::plus<float>());
                    if (lane == 0) {
                        const float gi = 1.0f / (1.0f + sycl::exp(-(si + ih_t[j] + bias[j])));
                        const float gf = 1.0f / (1.0f + sycl::exp(-(sf + ih_t[hidden + j] + bias[hidden + j])));
                        const float gg = sycl::tanh(sg_v + ih_t[2 * hidden + j] + bias[2 * hidden + j]);
                        const float go = 1.0f / (1.0f + sycl::exp(-(so + ih_t[3 * hidden + j] + bias[3 * hidden + j])));
                        const float cn = gf * c_st[j] + gi * gg;
                        const float hn = go * sycl::tanh(cn);
                        c_st[j] = cn;
                        h_buf[nxt_off + j] = hn;
                        out_t[j] = hn;
                    }
                }
                sycl::group_barrier(g);
            }
        });
    });
}

}  // namespace

template <typename W>
void bilstm(sycl::queue& q, Scratch& scratch, const float* x, const W* w_ih, const W* w_hh, const float* b_ih,
            const float* b_hh, const W* w_ih_r, const W* w_hh_r, const float* b_ih_r, const float* b_hh_r, float* out,
            int64_t t, int64_t in_dim, int64_t hidden) {
    XS_CHECK(t >= 1 && hidden >= 1 && hidden <= 2048, "sycl bilstm: bad shape T=", t, " H=", hidden);
    const int64_t h4 = 4 * hidden;
    const size_t ih_bytes = align_up(static_cast<size_t>(t * h4) * sizeof(float));
    const size_t xh_bytes = std::is_same_v<W, half> ? align_up(static_cast<size_t>(t * in_dim) * sizeof(half)) : 0;
    char* base = static_cast<char*>(scratch.get(2 * ih_bytes + xh_bytes));
    auto* ih_fwd = reinterpret_cast<float*>(base);
    auto* ih_bwd = reinterpret_cast<float*>(base + ih_bytes);
    if constexpr (std::is_same_v<W, half>) {
        auto* xh = reinterpret_cast<half*>(base + 2 * ih_bytes);
        to_half(q, x, xh, t * in_dim);
        matmul_half_x(q, xh, w_ih, ih_fwd, t, h4, in_dim);
        matmul_half_x(q, xh, w_ih_r, ih_bwd, t, h4, in_dim);
    } else {
        matmul(q, scratch, x, w_ih, ih_fwd, t, h4, in_dim);
        matmul(q, scratch, x, w_ih_r, ih_bwd, t, h4, in_dim);
    }
    bilstm_recur<W>(q, ih_fwd, ih_bwd, w_hh, b_ih, b_hh, w_hh_r, b_ih_r, b_hh_r, out, t, hidden);
}

template void bilstm<half>(sycl::queue&, Scratch&, const float*, const half*, const half*, const float*, const float*,
                           const half*, const half*, const float*, const float*, float*, int64_t, int64_t, int64_t);
template void bilstm<float>(sycl::queue&, Scratch&, const float*, const float*, const float*, const float*,
                            const float*, const float*, const float*, const float*, const float*, float*, int64_t,
                            int64_t, int64_t);

}  // namespace xs::sycl_be
