// CPU reference kernels. These are the ground truth for every CUDA kernel in
// this repository: written for clarity, not speed (single-threaded scalar
// loops, deterministic accumulation order). Every CUDA kernel is checked
// against the matching function below.
#pragma once

#include <cstdint>

#include "axion/quant.h"

namespace axion::cpu {

// y[m,n] = sum_k x[m,k] * W[n,k]
void linear_f32(const float* x, const float* w, const float* bias, int M, int N,
                int K, float* y);

// int8 weights + per-row-quantized activations (see Int8Matrix docs).
// acc is int32; rowsum[m] = sum_k xq[m,k] (computed by quantize_rows_i8).
void linear_int8(const int8_t* xq, const float* sx, const int32_t* rowsum,
                 const Int8Matrix& w, int M, int N, int K, float* y);

// fp16 weights, fp32 accumulation.
void linear_f16(const float* x, const uint16_t* w, int M, int N, int K, float* y);

// y[m,:] = x[m,:] / rms(x[m,:]) * weight
void rmsnorm(const float* x, const float* weight, float eps, int M, int D, float* y);

// Per-row symmetric int8 activation quantization.
void quantize_rows_i8(const float* x, int M, int K, int8_t* xq, float* sx,
                      int32_t* rowsum);

void silu(const float* x, int n, float* y);   // x * sigmoid(x)
void gelu(const float* x, int n, float* y);   // tanh approximation

void softmax_rows(const float* x, int rows, int n, float* y);

// Causal multi-head attention. q/k/v are [T, n_heads*head_dim], out likewise.
void attention_causal(const float* q, const float* k, const float* v, int T,
                      int n_heads, int head_dim, float* out);

// Incremental (KV-cache) form: q holds Tq rows for absolute positions
// [q_offset, q_offset+Tq), while k/v hold all Tk rows. Query row i attends to
// keys 0..q_offset+i. Equivalent to attention_causal when Tq == Tk and
// q_offset == 0.
void attention_causal_range(const float* q, const float* k, const float* v,
                            int Tq, int Tk, int q_offset, int n_heads,
                            int head_dim, float* out);

// dst[i] += src[i]
void residual_add(float* dst, const float* src, int n);

// b[i] *= a[i]
void mul_inplace(float* b, const float* a, int n);

}  // namespace axion::cpu
