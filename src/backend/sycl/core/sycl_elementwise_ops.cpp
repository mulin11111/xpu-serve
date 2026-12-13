// Elementwise ops a launch each: unary ops, an activation times a gate, binary ops with numpy broadcasting and their
// fast paths; and the sum over an axis. Trees of elementwise ops run as one kernel are sycl_elementwise.cpp's.

#include "backend/sycl/core/sycl_core.h"

#include <cstdint>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/core/sycl_unary.h"

namespace xs::sycl_be {

namespace {

template <UnaryOp Op, typename Y>
void unary_t(sycl::queue& q, const float* x, Y* y, int64_t n, float a, float b) {
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(n)),
                   [=](sycl::id<1> i) { y[i] = static_cast<Y>(apply_unary<Op>(x[i], a, b)); });
}

template <UnaryOp Act, typename X, typename Y>
void act_mul_t(sycl::queue& q, const X* x, const X* b, Y* y, int64_t n) {
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> i) {
        y[i] = static_cast<Y>(apply_unary<Act>(static_cast<float>(x[i]), 0.0f, 0.0f) * static_cast<float>(b[i]));
    });
}

template <BinaryOp Op>
inline float apply_binary(float a, float b) {
    if constexpr (Op == BinaryOp::Add) {
        return a + b;
    } else if constexpr (Op == BinaryOp::Mul) {
        return a * b;
    } else {
        return a / b;
    }
}

template <BinaryOp Op, typename Y>
void binary_t(sycl::queue& q, const float* a, const float* b, Y* y, int64_t n, const Broadcast& s) {
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> idx) {
        int64_t i = static_cast<int64_t>(idx[0]);
        int64_t oa = 0;
        int64_t ob = 0;
        for (int d = s.rank - 1; d >= 0; --d) {
            const int64_t c = i % s.out[d];
            i /= s.out[d];
            oa += c * s.stride_a[d];
            ob += c * s.stride_b[d];
        }
        y[idx] = static_cast<Y>(apply_binary<Op>(a[oa], b[ob]));
    });
}

template <BinaryOp Op, typename Y>
void binary_same_t(sycl::queue& q, const float* a, const float* b, Y* y, int64_t n) {
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(n)),
                         [=](sycl::id<1> i) { y[i] = static_cast<Y>(apply_binary<Op>(a[i], b[i])); });
}

template <BinaryOp Op, typename Y>
void binary_period_t(sycl::queue& q, const float* a, const float* b, Y* y, int64_t n, int64_t period) {
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> i) {
        y[i] = static_cast<Y>(apply_binary<Op>(a[i], b[static_cast<int64_t>(i[0]) % period]));
    });
}

template <BinaryOp Op, typename Y>
void binary_block_t(sycl::queue& q, const float* a, const float* b, Y* y, int64_t n, int64_t block) {
    syclex::parallel_for(q, sycl::range<2>(static_cast<size_t>(n / block), static_cast<size_t>(block)),
                         [=](sycl::item<2> it) {
                             const auto i = static_cast<int64_t>(it[0]) * block + static_cast<int64_t>(it[1]);
                             y[i] = static_cast<Y>(apply_binary<Op>(a[i], b[it[0]]));
                         });
}

}  // namespace

template <typename Y>
void unary(sycl::queue& q, UnaryOp op, const float* x, Y* y, int64_t n, float a, float b) {
    switch (op) {
        case UnaryOp::Scale: return unary_t<UnaryOp::Scale, Y>(q, x, y, n, a, b);
        case UnaryOp::Tanh: return unary_t<UnaryOp::Tanh, Y>(q, x, y, n, a, b);
        case UnaryOp::GeluTanh: return unary_t<UnaryOp::GeluTanh, Y>(q, x, y, n, a, b);
        case UnaryOp::Softcap: return unary_t<UnaryOp::Softcap, Y>(q, x, y, n, a, b);
        case UnaryOp::Sigmoid: return unary_t<UnaryOp::Sigmoid, Y>(q, x, y, n, a, b);
        case UnaryOp::Silu: return unary_t<UnaryOp::Silu, Y>(q, x, y, n, a, b);
        case UnaryOp::Softplus: return unary_t<UnaryOp::Softplus, Y>(q, x, y, n, a, b);
        case UnaryOp::LeakyRelu: return unary_t<UnaryOp::LeakyRelu, Y>(q, x, y, n, a, b);
        case UnaryOp::Clamp: return unary_t<UnaryOp::Clamp, Y>(q, x, y, n, a, b);
        case UnaryOp::Gelu: return unary_t<UnaryOp::Gelu, Y>(q, x, y, n, a, b);
        case UnaryOp::SignedSqrt: return unary_t<UnaryOp::SignedSqrt, Y>(q, x, y, n, a, b);
    }
}

template <typename X, typename Y>
void act_mul(sycl::queue& q, UnaryOp act, const X* x, const X* b, Y* y, int64_t n) {
    switch (act) {
        case UnaryOp::Silu: return act_mul_t<UnaryOp::Silu, X, Y>(q, x, b, y, n);
        case UnaryOp::GeluTanh: return act_mul_t<UnaryOp::GeluTanh, X, Y>(q, x, b, y, n);
        default: return act_mul_t<UnaryOp::Sigmoid, X, Y>(q, x, b, y, n);
    }
}

template <typename Y>
void binary(sycl::queue& q, BinaryOp op, const float* a, const float* b, Y* y, int64_t n, const Broadcast& shape) {
    switch (op) {
        case BinaryOp::Add: return binary_t<BinaryOp::Add, Y>(q, a, b, y, n, shape);
        case BinaryOp::Mul: return binary_t<BinaryOp::Mul, Y>(q, a, b, y, n, shape);
        case BinaryOp::Div: return binary_t<BinaryOp::Div, Y>(q, a, b, y, n, shape);
    }
}

template <typename Y>
void binary_same(sycl::queue& q, BinaryOp op, const float* a, const float* b, Y* y, int64_t n) {
    switch (op) {
        case BinaryOp::Add: return binary_same_t<BinaryOp::Add, Y>(q, a, b, y, n);
        case BinaryOp::Mul: return binary_same_t<BinaryOp::Mul, Y>(q, a, b, y, n);
        case BinaryOp::Div: return binary_same_t<BinaryOp::Div, Y>(q, a, b, y, n);
    }
}

template <typename Y>
void binary_period(sycl::queue& q, BinaryOp op, const float* a, const float* b, Y* y, int64_t n, int64_t period) {
    switch (op) {
        case BinaryOp::Add: return binary_period_t<BinaryOp::Add, Y>(q, a, b, y, n, period);
        case BinaryOp::Mul: return binary_period_t<BinaryOp::Mul, Y>(q, a, b, y, n, period);
        case BinaryOp::Div: return binary_period_t<BinaryOp::Div, Y>(q, a, b, y, n, period);
    }
}

template <typename Y>
void binary_block(sycl::queue& q, BinaryOp op, const float* a, const float* b, Y* y, int64_t n, int64_t block) {
    switch (op) {
        case BinaryOp::Add: return binary_block_t<BinaryOp::Add, Y>(q, a, b, y, n, block);
        case BinaryOp::Mul: return binary_block_t<BinaryOp::Mul, Y>(q, a, b, y, n, block);
        case BinaryOp::Div: return binary_block_t<BinaryOp::Div, Y>(q, a, b, y, n, block);
    }
}

void reduce_sum(sycl::queue& q, const float* x, float* y, int64_t outer, int64_t dim, int64_t inner) {
    // A long axis (a row's width): a work-group per output, each lane summing a stride of the axis.
    constexpr int64_t kLongAxis = 256;
    constexpr int64_t kWg = 4 * kSubGroup;
    if (dim >= kLongAxis) {
        syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(outer * inner * kWg), static_cast<size_t>(kWg)),
                          [=](sycl::nd_item<1> it) {
            const int64_t out = static_cast<int64_t>(it.get_group(0));
            const int64_t o = out / inner;
            const int64_t i = out % inner;
            const int64_t lane = static_cast<int64_t>(it.get_local_id(0));
            float sum = 0.0f;
            for (int64_t d = lane; d < dim; d += kWg) sum += x[(o * dim + d) * inner + i];
            const float total = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
            if (lane == 0) y[out] = total;
        });
        return;
    }
    syclex::parallel_for(q, sycl::range<2>(static_cast<size_t>(outer), static_cast<size_t>(inner)),
                         [=](sycl::item<2> it) {
                             const int64_t o = static_cast<int64_t>(it[0]);
                             const int64_t i = static_cast<int64_t>(it[1]);
                             float sum = 0.0f;
                             for (int64_t d = 0; d < dim; ++d)
                                 sum += x[(o * dim + d) * inner + i];
                             y[o * inner + i] = sum;
                         });
}

#define XS_INSTANTIATE_OUT(Y)                                                                                   \
    template void unary<Y>(sycl::queue&, UnaryOp, const float*, Y*, int64_t, float, float);                     \
    template void act_mul<float, Y>(sycl::queue&, UnaryOp, const float*, const float*, Y*, int64_t);            \
    template void act_mul<half, Y>(sycl::queue&, UnaryOp, const half*, const half*, Y*, int64_t);               \
    template void binary<Y>(sycl::queue&, BinaryOp, const float*, const float*, Y*, int64_t, const Broadcast&); \
    template void binary_same<Y>(sycl::queue&, BinaryOp, const float*, const float*, Y*, int64_t);              \
    template void binary_period<Y>(sycl::queue&, BinaryOp, const float*, const float*, Y*, int64_t, int64_t);   \
    template void binary_block<Y>(sycl::queue&, BinaryOp, const float*, const float*, Y*, int64_t, int64_t);
XS_INSTANTIATE_OUT(float)
XS_INSTANTIATE_OUT(half)
#undef XS_INSTANTIATE_OUT

}  // namespace xs::sycl_be
