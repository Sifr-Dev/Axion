// Hand-written CUDA kernels. Every entry point mirrors a CPU reference
// function in include/axion/kernels_cpu.h and is validated against it by the
// `cuda` test. No cuBLAS, cuDNN or CUTLASS is used anywhere.
#pragma once

#include <cstdint>
#include <string>

namespace axion::cuda {

void quantize_rows_i8(const float* x, int M, int K, int8_t* xq, float* sx,
                      int32_t* rowsum);
void linear_i8(const int8_t* xq, const float* sx, const int32_t* rowsum,
               const int8_t* wq, const float* wscale, const int32_t* wzero,
               int M, int N, int K, float* y);
void linear_f32(const float* x, const float* w, const float* bias, int M, int N,
                int K, float* y);
void linear_f16(const float* x, const uint16_t* w, int M, int N, int K, float* y);
void rmsnorm(const float* x, const float* weight, float eps, int M, int D,
             float* y);
void silu(float* x, int n);
void gelu(float* x, int n);
void mul_inplace(float* b, const float* a, int n);
void residual_add(float* dst, const float* src, int n);
void softmax_rows(float* x, int rows, int cols);
// Appends qkv's K/V rows to the cache and attends causally. qkv is [Tq, 3*D],
// caches are [Tk, D], out is [Tq, D].
void attention(const float* qkv, int Tq, int Tk, float* kcache, float* vcache,
               float* out, int n_heads, int head_dim);
void embed(const float* tok_table, const int32_t* tokens, const float* pos_table,
           float* out, int n, int D, int pos_offset);

}  // namespace axion::cuda
