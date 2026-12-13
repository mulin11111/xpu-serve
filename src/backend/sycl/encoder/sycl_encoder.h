#pragma once

// What only media encoders and codecs use beside their convolutions (sycl_conv.h): DAC's Snake activation and BiLSTM.

#include <cstdint>

#include <sycl/sycl.hpp>

#include "backend/sycl/core/sycl_core.h"
#include "backend/sycl/core/sycl_scratch.h"

namespace xs::sycl_be {

// y = x + beta[c] sin(alpha[c] x)^2 over n values, c = (i / inner) % channels (graph.h Snake).
void snake(sycl::queue& q, const float* x, const float* alpha, const float* beta, float* y, int64_t n,
           int64_t channels, int64_t inner);

// 1-layer bidirectional LSTM: x [T, I], weights [4H, I] / [4H, H] (f32 or f16), biases [4H] -> out [T, 2H].
template <typename W>
void bilstm(sycl::queue& q, Scratch& scratch, const float* x, const W* w_ih, const W* w_hh, const float* b_ih,
            const float* b_hh, const W* w_ih_r, const W* w_hh_r, const float* b_ih_r, const float* b_hh_r, float* out,
            int64_t t, int64_t in_dim, int64_t hidden);

}  // namespace xs::sycl_be
