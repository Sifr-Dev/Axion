// Weight storage formats: int8 (per-output-channel asymmetric) and fp16.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace axion {

// int8 weights stored as unsigned bytes in [-128,127] range: q in [0,255]
// is stored as static_cast<int8_t>(q). The kernel reads them through
// uint8_t so the value round-trips exactly.
//
//   W[n,k] ~= (q[n,k] - zero[n]) * scale[n]
//
// Activation side (documented in docs/DESIGN.md): per-row symmetric
// quantization, xq = round(x / sx), sx = max|x| / 127, no zero point.
struct Int8Matrix {
  int rows = 0;  // output channels (N)
  int cols = 0;  // reduction dim (K)
  std::vector<int8_t> q;      // rows * cols, row-major
  std::vector<float> scales;  // rows
  std::vector<int32_t> zeros; // rows

  size_t bytes() const {
    return q.size() * sizeof(int8_t) + scales.size() * sizeof(float) +
           zeros.size() * sizeof(int32_t);
  }
  void dequantize(std::vector<float>& out) const;

  // Asymmetric per-output-channel quantization, zero point in [0,255].
  static Int8Matrix quantize(const float* w, int rows, int cols);
  // Max |dequant - original| over all entries.
  static double max_quant_error(const float* w, int rows, int cols,
                                const Int8Matrix& m);
};

struct Fp16Matrix {
  int rows = 0;
  int cols = 0;
  std::vector<uint16_t> data;  // IEEE binary16 bit patterns

  size_t bytes() const { return data.size() * sizeof(uint16_t); }
  void dequantize(std::vector<float>& out) const;
  static Fp16Matrix from_fp32(const float* w, int rows, int cols);
  static double max_quant_error(const float* w, int rows, int cols, const Fp16Matrix& m);
};

float half_to_float(uint16_t h);
uint16_t float_to_half(float f);

}  // namespace axion
