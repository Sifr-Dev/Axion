#include "axion/quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace axion {

// IEEE binary16 <-> binary32. Round-to-nearest-even, subnormals honoured.
uint16_t float_to_half(float f) {
  uint32_t x;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((x >> 23) & 0xffu);
  const uint32_t mant = x & 0x7fffffu;

  if (exp == 0xff) {  // Inf / NaN
    return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x0200u : 0u));
  }
  int32_t e = exp - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);  // overflow -> Inf
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);  // underflow -> 0
    // Subnormal: shift the implicit bit into place.
    const uint32_t m = mant | 0x800000u;
    const int shift = 14 - e;
    uint32_t q = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (q & 1u))) ++q;
    return static_cast<uint16_t>(sign | q);
  }
  uint32_t q = mant >> 13;
  const uint32_t rem = mant & 0x1fffu;
  uint16_t out = static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | q);
  if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) ++out;  // may carry to Inf
  return out;
}

float half_to_float(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x3ffu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {  // subnormal
      int e = -1;
      do {
        ++e;
        mant <<= 1;
      } while ((mant & 0x400u) == 0);
      mant &= 0x3ffu;
      bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

void Int8Matrix::dequantize(std::vector<float>& out) const {
  out.resize(q.size());
  for (int r = 0; r < rows; ++r) {
    const float s = scales[static_cast<size_t>(r)];
    const int32_t z = zeros[static_cast<size_t>(r)];
    for (int c = 0; c < cols; ++c) {
      const size_t i = static_cast<size_t>(r) * cols + c;
      const int v = static_cast<int>(static_cast<uint8_t>(q[i]));
      out[i] = static_cast<float>(v - z) * s;
    }
  }
}

Int8Matrix Int8Matrix::quantize(const float* w, int rows, int cols) {
  if (rows <= 0 || cols <= 0) throw std::runtime_error("int8: empty matrix");
  Int8Matrix m;
  m.rows = rows;
  m.cols = cols;
  m.q.resize(static_cast<size_t>(rows) * cols);
  m.scales.resize(rows);
  m.zeros.resize(rows);
  for (int r = 0; r < rows; ++r) {
    const float* row = w + static_cast<size_t>(r) * cols;
    float mn = row[0], mx = row[0];
    for (int c = 1; c < cols; ++c) {
      mn = std::min(mn, row[c]);
      mx = std::max(mx, row[c]);
    }
    float scale = (mx - mn) / 255.0f;
    if (!(scale > 0.0f)) scale = 1e-8f;
    long z = std::lround(-static_cast<double>(mn) / scale);
    z = std::clamp(z, 0L, 255L);
    m.scales[static_cast<size_t>(r)] = scale;
    m.zeros[static_cast<size_t>(r)] = static_cast<int32_t>(z);
    for (int c = 0; c < cols; ++c) {
      long qv = std::lround(static_cast<double>(row[c]) / scale + static_cast<double>(z));
      qv = std::clamp(qv, 0L, 255L);
      m.q[static_cast<size_t>(r) * cols + c] =
          static_cast<int8_t>(static_cast<uint8_t>(qv));
    }
  }
  return m;
}

double Int8Matrix::max_quant_error(const float* w, int rows, int cols,
                                   const Int8Matrix& m) {
  double err = 0.0;
  for (int r = 0; r < rows; ++r) {
    const double s = m.scales[static_cast<size_t>(r)];
    const double z = m.zeros[static_cast<size_t>(r)];
    for (int c = 0; c < cols; ++c) {
      const size_t i = static_cast<size_t>(r) * cols + c;
      const double dq = (static_cast<int>(static_cast<uint8_t>(m.q[i])) - z) * s;
      err = std::max(err, std::fabs(dq - w[i]));
    }
  }
  return err;
}

void Fp16Matrix::dequantize(std::vector<float>& out) const {
  out.resize(data.size());
  for (size_t i = 0; i < data.size(); ++i) out[i] = half_to_float(data[i]);
}

Fp16Matrix Fp16Matrix::from_fp32(const float* w, int rows, int cols) {
  Fp16Matrix m;
  m.rows = rows;
  m.cols = cols;
  m.data.resize(static_cast<size_t>(rows) * cols);
  for (size_t i = 0; i < m.data.size(); ++i) m.data[i] = float_to_half(w[i]);
  return m;
}

double Fp16Matrix::max_quant_error(const float* w, int rows, int cols,
                                   const Fp16Matrix& m) {
  (void)rows;
  (void)cols;
  double err = 0.0;
  for (size_t i = 0; i < m.data.size(); ++i) {
    err = std::max(err, std::fabs(static_cast<double>(half_to_float(m.data[i])) - w[i]));
  }
  return err;
}

}  // namespace axion
