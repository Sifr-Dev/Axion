#include "axion/kernels_cpu.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace axion::cpu {

void linear_f32(const float* x, const float* w, const float* bias, int M, int N,
                int K, float* y) {
  for (int m = 0; m < M; ++m) {
    const float* xr = x + static_cast<size_t>(m) * K;
    float* yr = y + static_cast<size_t>(m) * N;
    for (int n = 0; n < N; ++n) {
      const float* wr = w + static_cast<size_t>(n) * K;
      float acc = 0.f;
      for (int k = 0; k < K; ++k) acc += xr[k] * wr[k];
      yr[n] = acc + (bias ? bias[n] : 0.f);
    }
  }
}

void linear_int8(const int8_t* xq, const float* sx, const int32_t* rowsum,
                 const Int8Matrix& w, int M, int N, int K, float* y) {
  if (w.rows != N || w.cols != K) throw std::runtime_error("linear_int8: shape");
  for (int m = 0; m < M; ++m) {
    const int8_t* xr = xq + static_cast<size_t>(m) * K;
    float* yr = y + static_cast<size_t>(m) * N;
    const int32_t rs = rowsum[m];
    const float sxa = sx[m];
    for (int n = 0; n < N; ++n) {
      const int8_t* wr = w.q.data() + static_cast<size_t>(n) * K;
      int32_t acc = 0;
      for (int k = 0; k < K; ++k) {
        acc += static_cast<int32_t>(xr[k]) *
               static_cast<int32_t>(static_cast<uint8_t>(wr[k]));
      }
      acc -= w.zeros[static_cast<size_t>(n)] * rs;
      yr[n] = static_cast<float>(acc) * w.scales[static_cast<size_t>(n)] * sxa;
    }
  }
}

void linear_f16(const float* x, const uint16_t* w, int M, int N, int K,
                float* y) {
  for (int m = 0; m < M; ++m) {
    const float* xr = x + static_cast<size_t>(m) * K;
    float* yr = y + static_cast<size_t>(m) * N;
    for (int n = 0; n < N; ++n) {
      const uint16_t* wr = w + static_cast<size_t>(n) * K;
      float acc = 0.f;
      for (int k = 0; k < K; ++k) acc += xr[k] * half_to_float(wr[k]);
      yr[n] = acc;
    }
  }
}

void rmsnorm(const float* x, const float* weight, float eps, int M, int D,
             float* y) {
  for (int m = 0; m < M; ++m) {
    const float* xr = x + static_cast<size_t>(m) * D;
    float* yr = y + static_cast<size_t>(m) * D;
    double ss = 0.0;
    for (int d = 0; d < D; ++d) ss += static_cast<double>(xr[d]) * xr[d];
    const float r = 1.0f / std::sqrt(static_cast<float>(ss / D) + eps);
    for (int d = 0; d < D; ++d) yr[d] = xr[d] * r * weight[d];
  }
}

void quantize_rows_i8(const float* x, int M, int K, int8_t* xq, float* sx,
                      int32_t* rowsum) {
  for (int m = 0; m < M; ++m) {
    const float* xr = x + static_cast<size_t>(m) * K;
    int8_t* qr = xq + static_cast<size_t>(m) * K;
    float amax = 0.f;
    for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(xr[k]));
    if (amax < 1e-8f) amax = 1e-8f;
    const float s = amax / 127.0f;
    int32_t rs = 0;
    for (int k = 0; k < K; ++k) {
      long v = std::lround(static_cast<double>(xr[k]) / s);
      v = std::clamp(v, -127L, 127L);
      qr[k] = static_cast<int8_t>(v);
      rs += static_cast<int32_t>(v);
    }
    sx[m] = s;
    rowsum[m] = rs;
  }
}

void silu(const float* x, int n, float* y) {
  for (int i = 0; i < n; ++i) {
    const float v = x[i];
    y[i] = v / (1.0f + std::exp(-v));
  }
}

void gelu(const float* x, int n, float* y) {
  constexpr float kAlpha = 0.7978845608028654f;  // sqrt(2/pi)
  for (int i = 0; i < n; ++i) {
    const float v = x[i];
    const float inner = kAlpha * (v + 0.044715f * v * v * v);
    y[i] = 0.5f * v * (1.0f + std::tanh(inner));
  }
}

void softmax_rows(const float* x, int rows, int n, float* y) {
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * n;
    float* yr = y + static_cast<size_t>(r) * n;
    float mx = xr[0];
    for (int i = 1; i < n; ++i) mx = std::max(mx, xr[i]);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
      const float e = std::exp(xr[i] - mx);
      yr[i] = e;
      sum += e;
    }
    const float inv = static_cast<float>(1.0 / sum);
    for (int i = 0; i < n; ++i) yr[i] *= inv;
  }
}

void attention_causal_range(const float* q, const float* k, const float* v,
                            int Tq, int Tk, int q_offset, int n_heads,
                            int head_dim, float* out) {
  const int D = n_heads * head_dim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  std::vector<float> scores(static_cast<size_t>(Tk));
  for (int h = 0; h < n_heads; ++h) {
    for (int t = 0; t < Tq; ++t) {
      const int abs_t = q_offset + t;
      if (abs_t >= Tk) throw std::runtime_error("attention: q position past kv cache");
      const float* qv = q + static_cast<size_t>(t) * D + h * head_dim;
      float mx = -INFINITY;
      for (int s = 0; s <= abs_t; ++s) {
        const float* kv = k + static_cast<size_t>(s) * D + h * head_dim;
        float dot = 0.f;
        for (int d = 0; d < head_dim; ++d) dot += qv[d] * kv[d];
        scores[static_cast<size_t>(s)] = dot * scale;
        mx = std::max(mx, scores[static_cast<size_t>(s)]);
      }
      double sum = 0.0;
      for (int s = 0; s <= abs_t; ++s) {
        const float e = std::exp(scores[static_cast<size_t>(s)] - mx);
        scores[static_cast<size_t>(s)] = e;
        sum += e;
      }
      float* ov = out + static_cast<size_t>(t) * D + h * head_dim;
      for (int d = 0; d < head_dim; ++d) ov[d] = 0.f;
      const float inv = static_cast<float>(1.0 / sum);
      for (int s = 0; s <= abs_t; ++s) {
        const float p = scores[static_cast<size_t>(s)] * inv;
        const float* vv = v + static_cast<size_t>(s) * D + h * head_dim;
        for (int d = 0; d < head_dim; ++d) ov[d] += p * vv[d];
      }
    }
  }
}

void attention_causal(const float* q, const float* k, const float* v, int T,
                      int n_heads, int head_dim, float* out) {
  attention_causal_range(q, k, v, T, T, 0, n_heads, head_dim, out);
}

void residual_add(float* dst, const float* src, int n) {
  for (int i = 0; i < n; ++i) dst[i] += src[i];
}

void mul_inplace(float* b, const float* a, int n) {
  for (int i = 0; i < n; ++i) b[i] *= a[i];
}

}  // namespace axion::cpu
