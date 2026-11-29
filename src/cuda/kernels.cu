// Hand-written CUDA implementations of the Axion reference kernels.
//
// Design notes:
//   * INT8 linear: one warp per output row, int32 accumulation, per-row
//     asymmetric weight scale/zero point and per-row symmetric activation
//     scale. The warp reduction changes accumulation *order* only; because the
//     accumulation is integer the result is bit-identical to the CPU kernel.
//   * Attention: one warp per (query, head). The 32 lanes cooperate on the
//     q.k dot products through a warp shuffle, then thread 0 performs the
//     softmax over the causal prefix and the warp forms the weighted sum.
//   * Everything is plain CUDA C++ with explicit launches: no libraries.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "axion/cuda_kernels.h"

namespace axion::cuda {
namespace {

constexpr int kBlock = 256;
constexpr int kWarps = 8;

void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string("cuda: ") + what + ": " +
                             cudaGetErrorString(e));
  }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ int warp_sum_int(int v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

// ------------------------------------------------------------ int8 linear
__global__ void linear_i8_kernel(const int8_t* __restrict__ xq,
                                 const float* __restrict__ sx,
                                 const int32_t* __restrict__ rowsum,
                                 const int8_t* __restrict__ wq,
                                 const float* __restrict__ wscale,
                                 const int32_t* __restrict__ wzero, int M, int N,
                                 int K, float* __restrict__ y) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n = blockIdx.x * kWarps + warp;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;

  const int8_t* xr = xq + static_cast<size_t>(m) * K;
  const int8_t* wr = wq + static_cast<size_t>(n) * K;
  int acc = 0;
  for (int k = lane; k < K; k += 32) {
    acc += static_cast<int>(xr[k]) *
           static_cast<int>(static_cast<uint8_t>(wr[k]));
  }
  acc = warp_sum_int(acc);
  if (lane == 0) {
    const int32_t corrected = static_cast<int32_t>(acc) - wzero[n] * rowsum[m];
    y[static_cast<size_t>(m) * N + n] =
        static_cast<float>(corrected) * wscale[n] * sx[m];
  }
}

// ------------------------------------------------------------- f32 linear
__global__ void linear_f32_kernel(const float* __restrict__ x,
                                  const float* __restrict__ w,
                                  const float* __restrict__ bias, int M, int N,
                                  int K, float* __restrict__ y) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n = blockIdx.x * kWarps + warp;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;
  const float* xr = x + static_cast<size_t>(m) * K;
  const float* wr = w + static_cast<size_t>(n) * K;
  float acc = 0.f;
  for (int k = lane; k < K; k += 32) acc += xr[k] * wr[k];
  acc = warp_sum(acc);
  if (lane == 0) {
    y[static_cast<size_t>(m) * N + n] = acc + (bias ? bias[n] : 0.f);
  }
}

// ------------------------------------------------------------- f16 linear
__global__ void linear_f16_kernel(const float* __restrict__ x,
                                  const uint16_t* __restrict__ w, int M, int N,
                                  int K, float* __restrict__ y) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n = blockIdx.x * kWarps + warp;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;
  const float* xr = x + static_cast<size_t>(m) * K;
  const uint16_t* wr = w + static_cast<size_t>(n) * K;
  float acc = 0.f;
  for (int k = lane; k < K; k += 32) {
    acc += xr[k] * __half2float(*reinterpret_cast<const __half*>(wr + k));
  }
  acc = warp_sum(acc);
  if (lane == 0) y[static_cast<size_t>(m) * N + n] = acc;
}

// --------------------------------------------------------------- rmsnorm
__global__ void rmsnorm_kernel(const float* __restrict__ x,
                               const float* __restrict__ weight, float eps, int D,
                               float* __restrict__ y) {
  const int m = blockIdx.x;
  const int t = threadIdx.x;
  const float* xr = x + static_cast<size_t>(m) * D;
  float* yr = y + static_cast<size_t>(m) * D;
  __shared__ float red[kBlock];
  float ss = 0.f;
  for (int d = t; d < D; d += blockDim.x) ss += xr[d] * xr[d];
  red[t] = ss;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (t < stride) red[t] += red[t + stride];
    __syncthreads();
  }
  const float r = rsqrtf(red[0] / static_cast<float>(D) + eps);
  for (int d = t; d < D; d += blockDim.x) yr[d] = xr[d] * r * weight[d];
}

// --------------------------------------------------------------- elementwise
__global__ void silu_kernel(float* x, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = x[i] / (1.f + __expf(-x[i]));
}

__global__ void gelu_kernel(float* x, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float v = x[i];
    const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    x[i] = 0.5f * v * (1.f + tanhf(inner));
  }
}

__global__ void mul_kernel(float* b, const float* a, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) b[i] *= a[i];
}

__global__ void add_kernel(float* dst, const float* src, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

// ---------------------------------------------------------------- softmax
__global__ void softmax_kernel(float* x, int cols) {
  const int r = blockIdx.x;
  const int t = threadIdx.x;
  float* row = x + static_cast<size_t>(r) * cols;
  __shared__ float red[kBlock];
  float mx = -INFINITY;
  for (int i = t; i < cols; i += blockDim.x) mx = fmaxf(mx, row[i]);
  red[t] = mx;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (t < stride) red[t] = fmaxf(red[t], red[t + stride]);
    __syncthreads();
  }
  const float m = red[0];
  float sum = 0.f;
  for (int i = t; i < cols; i += blockDim.x) sum += __expf(row[i] - m);
  red[t] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (t < stride) red[t] += red[t + stride];
    __syncthreads();
  }
  const float inv = 1.f / red[0];
  for (int i = t; i < cols; i += blockDim.x) row[i] = __expf(row[i] - m) * inv;
}

// -------------------------------------------------------------- quantize
__global__ void quantize_rows_kernel(const float* __restrict__ x, int K,
                                     int8_t* __restrict__ xq,
                                     float* __restrict__ sx,
                                     int32_t* __restrict__ rowsum) {
  const int m = blockIdx.x;
  const int t = threadIdx.x;
  const float* xr = x + static_cast<size_t>(m) * K;
  int8_t* qr = xq + static_cast<size_t>(m) * K;
  __shared__ float red[kBlock];
  float amax = 0.f;
  for (int k = t; k < K; k += blockDim.x) amax = fmaxf(amax, fabsf(xr[k]));
  red[t] = amax;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (t < stride) red[t] = fmaxf(red[t], red[t + stride]);
    __syncthreads();
  }
  const float s = fmaxf(red[0], 1e-8f) / 127.0f;
  int rs = 0;
  for (int k = t; k < K; k += blockDim.x) {
    int v = __float2int_rn(xr[k] / s);
    v = max(-127, min(127, v));
    qr[k] = static_cast<int8_t>(v);
    rs += v;
  }
  __shared__ int ired[kBlock];
  ired[t] = rs;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (t < stride) ired[t] += ired[t + stride];
    __syncthreads();
  }
  if (t == 0) {
    sx[m] = s;
    rowsum[m] = ired[0];
  }
}

// ---------------------------------------------------------------- attention
__global__ void append_kv_kernel(const float* __restrict__ qkv, int Tq, int Tk,
                                 float* __restrict__ kc, float* __restrict__ vc,
                                 int D) {
  const int t = blockIdx.x;
  const int d = blockIdx.y * blockDim.x + threadIdx.x;
  if (t >= Tq || d >= D) return;
  const int base = Tk - Tq;
  const float* row = qkv + (static_cast<size_t>(t) * 3) * D;
  kc[static_cast<size_t>(base + t) * D + d] = row[D + d];
  vc[static_cast<size_t>(base + t) * D + d] = row[2 * D + d];
}

__global__ void attention_kernel(const float* __restrict__ qkv, int Tq, int Tk,
                                 const float* __restrict__ kc,
                                 const float* __restrict__ vc,
                                 float* __restrict__ out, int H, int hd,
                                 int D) {
  const int qi = blockIdx.x;
  const int h = blockIdx.y;
  if (qi >= Tq || h >= H) return;
  const int lane = threadIdx.x;
  const int abs_t = Tk - Tq + qi;
  extern __shared__ float scores[];
  const float* q = qkv + (static_cast<size_t>(qi) * 3) * D + h * hd;

  for (int s = 0; s <= abs_t; ++s) {
    const float* k = kc + static_cast<size_t>(s) * D + h * hd;
    float dot = 0.f;
    for (int d = lane; d < hd; d += 32) dot += q[d] * k[d];
    dot = warp_sum(dot);
    if (lane == 0) scores[s] = dot * rsqrtf(static_cast<float>(hd));
  }
  __syncwarp();
  if (lane == 0) {
    float mx = -INFINITY;
    for (int s = 0; s <= abs_t; ++s) mx = fmaxf(mx, scores[s]);
    float sum = 0.f;
    for (int s = 0; s <= abs_t; ++s) {
      scores[s] = __expf(scores[s] - mx);
      sum += scores[s];
    }
    const float inv = 1.f / sum;
    for (int s = 0; s <= abs_t; ++s) scores[s] *= inv;
  }
  __syncwarp();
  float* o = out + static_cast<size_t>(qi) * D + h * hd;
  for (int d = lane; d < hd; d += 32) {
    float acc = 0.f;
    for (int s = 0; s <= abs_t; ++s) {
      acc += scores[s] * vc[static_cast<size_t>(s) * D + h * hd + d];
    }
    o[d] = acc;
  }
}

// ------------------------------------------------------------------- embed
__global__ void embed_kernel(const float* __restrict__ tok,
                             const int32_t* __restrict__ ids,
                             const float* __restrict__ pos,
                             float* __restrict__ out, int D, int pos_offset) {
  const int i = blockIdx.x;
  const int d = blockIdx.y * blockDim.x + threadIdx.x;
  if (d >= D) return;
  const size_t src = static_cast<size_t>(ids[i]) * D + d;
  const size_t ps = static_cast<size_t>(pos_offset + i) * D + d;
  out[static_cast<size_t>(i) * D + d] = tok[src] + pos[ps];
}

}  // namespace

void linear_i8(const int8_t* xq, const float* sx, const int32_t* rowsum,
               const int8_t* wq, const float* wscale, const int32_t* wzero,
               int M, int N, int K, float* y) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  dim3 grid((N + kWarps - 1) / kWarps, M);
  linear_i8_kernel<<<grid, kBlock>>>(xq, sx, rowsum, wq, wscale, wzero, M, N, K, y);
  ck(cudaGetLastError(), "linear_i8 launch");
}

void linear_f32(const float* x, const float* w, const float* bias, int M, int N,
                int K, float* y) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  dim3 grid((N + kWarps - 1) / kWarps, M);
  linear_f32_kernel<<<grid, kBlock>>>(x, w, bias, M, N, K, y);
  ck(cudaGetLastError(), "linear_f32 launch");
}

void linear_f16(const float* x, const uint16_t* w, int M, int N, int K, float* y) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  dim3 grid((N + kWarps - 1) / kWarps, M);
  linear_f16_kernel<<<grid, kBlock>>>(x, w, M, N, K, y);
  ck(cudaGetLastError(), "linear_f16 launch");
}

void rmsnorm(const float* x, const float* weight, float eps, int M, int D,
             float* y) {
  if (M <= 0 || D <= 0) return;
  rmsnorm_kernel<<<M, kBlock>>>(x, weight, eps, D, y);
  ck(cudaGetLastError(), "rmsnorm launch");
}

void silu(float* x, int n) {
  if (n <= 0) return;
  silu_kernel<<<(n + kBlock - 1) / kBlock, kBlock>>>(x, n);
  ck(cudaGetLastError(), "silu launch");
}

void gelu(float* x, int n) {
  if (n <= 0) return;
  gelu_kernel<<<(n + kBlock - 1) / kBlock, kBlock>>>(x, n);
  ck(cudaGetLastError(), "gelu launch");
}

void mul_inplace(float* b, const float* a, int n) {
  if (n <= 0) return;
  mul_kernel<<<(n + kBlock - 1) / kBlock, kBlock>>>(b, a, n);
  ck(cudaGetLastError(), "mul launch");
}

void residual_add(float* dst, const float* src, int n) {
  if (n <= 0) return;
  add_kernel<<<(n + kBlock - 1) / kBlock, kBlock>>>(dst, src, n);
  ck(cudaGetLastError(), "add launch");
}

void softmax_rows(float* x, int rows, int cols) {
  if (rows <= 0 || cols <= 0) return;
  softmax_kernel<<<rows, kBlock>>>(x, cols);
  ck(cudaGetLastError(), "softmax launch");
}

void quantize_rows_i8(const float* x, int M, int K, int8_t* xq, float* sx,
                      int32_t* rowsum) {
  if (M <= 0 || K <= 0) return;
  quantize_rows_kernel<<<M, kBlock>>>(x, K, xq, sx, rowsum);
  ck(cudaGetLastError(), "quantize launch");
}

void attention(const float* qkv, int Tq, int Tk, float* kcache, float* vcache,
               float* out, int n_heads, int head_dim) {
  if (Tq <= 0 || Tk <= 0 || n_heads <= 0 || head_dim <= 0) return;
  const int D = n_heads * head_dim;
  dim3 kvgrid(Tq, (D + kBlock - 1) / kBlock);
  append_kv_kernel<<<kvgrid, kBlock>>>(qkv, Tq, Tk, kcache, vcache, D);
  ck(cudaGetLastError(), "append_kv launch");
  dim3 grid(Tq, n_heads);
  const size_t shmem = static_cast<size_t>(Tk) * sizeof(float);
  attention_kernel<<<grid, 32, shmem>>>(qkv, Tq, Tk, kcache, vcache, out, n_heads,
                                        head_dim, D);
  ck(cudaGetLastError(), "attention launch");
}

void embed(const float* tok_table, const int32_t* tokens, const float* pos_table,
           float* out, int n, int D, int pos_offset) {
  if (n <= 0 || D <= 0) return;
  dim3 grid(n, (D + 127) / 128);
  embed_kernel<<<grid, 128>>>(tok_table, tokens, pos_table, out, D, pos_offset);
  ck(cudaGetLastError(), "embed launch");
}

}  // namespace axion::cuda
