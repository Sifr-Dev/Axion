#include "axion/tensor.h"

#include <algorithm>
#include <cmath>

namespace axion {

namespace {
void require_same_shape(const Tensor& a, const Tensor& b) {
  if (a.rows != b.rows || a.cols != b.cols) {
    throw std::runtime_error("tensor: shape mismatch");
  }
}
}  // namespace

double Tensor::max_abs_diff(const Tensor& a, const Tensor& b) {
  require_same_shape(a, b);
  double m = 0.0;
  for (size_t i = 0; i < a.data.size(); ++i) {
    m = std::max(m, std::fabs(static_cast<double>(a.data[i]) - b.data[i]));
  }
  return m;
}

double Tensor::mean_abs_diff(const Tensor& a, const Tensor& b) {
  require_same_shape(a, b);
  if (a.data.empty()) return 0.0;
  double s = 0.0;
  for (size_t i = 0; i < a.data.size(); ++i) {
    s += std::fabs(static_cast<double>(a.data[i]) - b.data[i]);
  }
  return s / static_cast<double>(a.data.size());
}

double Tensor::cosine(const Tensor& a, const Tensor& b) {
  require_same_shape(a, b);
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.data.size(); ++i) {
    dot += static_cast<double>(a.data[i]) * b.data[i];
    na += static_cast<double>(a.data[i]) * a.data[i];
    nb += static_cast<double>(b.data[i]) * b.data[i];
  }
  if (na == 0.0 || nb == 0.0) return 0.0;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

}  // namespace axion
