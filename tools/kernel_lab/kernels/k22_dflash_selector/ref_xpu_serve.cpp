#include "kernel_api.hpp"
#include "backend/sycl/head/sycl_head.h"

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k22_dflash_selector).
// Calls xs::sycl_be::dflash_selector directly on all 8 shapes.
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
    xs::sycl_be::SelectorTable pt;
    pt.data = pred;
    pt.dtype = xs::DType::F16;
    xs::sycl_be::SelectorTable st;
    st.data = succ;
    st.dtype = xs::DType::F16;
    static const bool has_xmx = [&]() {
        namespace syclex = sycl::ext::oneapi::experimental;
        using syclex::matrix::matrix_type;
        try {
            for (const auto& c : q.get_device().get_info<syclex::info::device::matrix_combinations>()) {
                if (c.atype == matrix_type::fp16 && c.btype == matrix_type::fp16 && c.ctype == matrix_type::fp32 &&
                    c.dtype == matrix_type::fp32 && c.nsize == 16 && c.ksize == 16 &&
                    (c.msize == 8 || c.max_msize >= 8)) {
                    return true;
                }
            }
        } catch (const sycl::exception&) {
        }
        return false;
    }();
    xs::sycl_be::dflash_selector(q, unary, cand, anchor, hidden, pt, st, scores, n, k, r, has_xmx);
}
