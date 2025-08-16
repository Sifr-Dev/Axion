// Dense row-major float32 tensor (2-D is all the engine needs).
#pragma once

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace axion {

struct Tensor {
  int rows = 0;
  int cols = 0;
  std::vector<float> data;

  Tensor() = default;
  Tensor(int r, int c, float v = 0.f) : rows(r), cols(c), data(static_cast<size_t>(r) * c, v) {}

  static Tensor zeros(int r, int c) { return Tensor(r, c, 0.f); }

  size_t size() const { return data.size(); }
  float* ptr() { return data.data(); }
  const float* ptr() const { return data.data(); }
  float& operator()(int r, int c) { return data[static_cast<size_t>(r) * cols + c]; }
  float operator()(int r, int c) const { return data[static_cast<size_t>(r) * cols + c]; }

  // Row view as raw pointer (row must be in range).
  float* row(int r) { return data.data() + static_cast<size_t>(r) * cols; }
  const float* row(int r) const { return data.data() + static_cast<size_t>(r) * cols; }

  // Heavily used by the tests: compare two tensors, return max abs diff.
  static double max_abs_diff(const Tensor& a, const Tensor& b);
  static double cosine(const Tensor& a, const Tensor& b);
  static double mean_abs_diff(const Tensor& a, const Tensor& b);
};

}  // namespace axion
