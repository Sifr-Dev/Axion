#include <cmath>
#include <memory>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#include "axion/backend.h"
#include "axion/kernels_cpu.h"

namespace axion {
namespace {

struct CpuWeight {
  const LinearW* w = nullptr;
};

class CpuBackend final : public Backend {
 public:
  explicit CpuBackend(Precision p) : precision_(p) {}

  const char* name() const override { return "cpu"; }
  std::string device_info() const override { return "cpu"; }
  Precision precision() const override { return precision_; }

  Buf alloc(size_t elems) override {
    buffers_.emplace_back();
    buffers_.back().f.assign(elems, 0.f);
    return static_cast<Buf>(buffers_.size() - 1);
  }
  Buf alloc_i32(size_t elems) override {
    buffers_.emplace_back();
    buffers_.back().i.assign(elems, 0);
    return static_cast<Buf>(buffers_.size() - 1);
  }
  void upload(Buf b, const float* host, size_t n) override {
    std::vector<float>& d = buf(b).f;
    if (d.size() < n) throw std::runtime_error("cpu backend: upload overflow");
    std::memcpy(d.data(), host, n * sizeof(float));
  }
  void download(Buf b, float* host, size_t n) override {
    const std::vector<float>& d = buf(b).f;
    if (d.size() < n) throw std::runtime_error("cpu backend: download overflow");
    std::memcpy(host, d.data(), n * sizeof(float));
  }
  void upload_i32(Buf b, const int32_t* host, size_t n) override {
    std::vector<int32_t>& d = buf_i32(b).i;
    if (d.size() < n) throw std::runtime_error("cpu backend: upload overflow");
    std::memcpy(d.data(), host, n * sizeof(int32_t));
  }
  void zero(Buf b, size_t n) override {
    std::vector<float>& d = buf(b).f;
    if (d.size() < n) throw std::runtime_error("cpu backend: zero overflow");
    std::memset(d.data(), 0, n * sizeof(float));
  }

  void* prepare_weight(const LinearW& w) override {
    weights_.push_back(std::make_unique<CpuWeight>());
    weights_.back()->w = &w;
    return weights_.back().get();
  }
  void* prepare_vector(const float* v, size_t) override {
    return const_cast<float*>(v);
  }

  void linear(void* wh, Buf x, Buf y, int M, int N, int K) override {
    const LinearW* w = static_cast<CpuWeight*>(wh)->w;
    const float* xp = buf(x).f.data();
    float* yp = buf(y).f.data();
    if (precision_ == Precision::INT8) {
      ensure_scratch(static_cast<size_t>(M) * K, M);
      cpu::quantize_rows_i8(xp, M, K, xq_.data(), sx_.data(), rowsum_.data());
      cpu::linear_int8(xq_.data(), sx_.data(), rowsum_.data(), w->i8, M, N, K, yp);
    } else if (precision_ == Precision::F16) {
      cpu::linear_f16(xp, w->f16.data.data(), M, N, K, yp);
    } else {
      cpu::linear_f32(xp, w->f32.data(), nullptr, M, N, K, yp);
    }
  }

  void norm(Buf x, Buf y, void* wh, int M, int D, float eps) override {
    cpu::rmsnorm(buf(x).f.data(), static_cast<const float*>(wh), eps, M, D,
                 buf(y).f.data());
  }
  void silu(Buf x, int n) override { cpu::silu(buf(x).f.data(), n, buf(x).f.data()); }
  void gelu(Buf x, int n) override { cpu::gelu(buf(x).f.data(), n, buf(x).f.data()); }
  void mul(Buf a, Buf b, int n) override {
    cpu::mul_inplace(buf(b).f.data(), buf(a).f.data(), n);
  }
  void softmax(Buf x, int rows, int cols) override {
    cpu::softmax_rows(buf(x).f.data(), rows, cols, buf(x).f.data());
  }
  void add(Buf dst, Buf src, int n) override {
    cpu::residual_add(buf(dst).f.data(), buf(src).f.data(), n);
  }
  void embed(void* tok_table, Buf tokens, Buf x, int n, int D, void* pos_table,
             int pos_offset) override {
    const float* tok = static_cast<const float*>(tok_table);
    const float* pos = static_cast<const float*>(pos_table);
    const int32_t* ids = buf_i32(tokens).i.data();
    float* out = buf(x).f.data();
    for (int i = 0; i < n; ++i) {
      const float* t = tok + static_cast<size_t>(ids[i]) * D;
      const float* p = pos + static_cast<size_t>(pos_offset + i) * D;
      float* o = out + static_cast<size_t>(i) * D;
      for (int d = 0; d < D; ++d) o[d] = t[d] + p[d];
    }
  }

  void attention(Buf qkv, int Tq, int Tk, Buf kcache, Buf vcache, Buf out,
                 int n_heads, int head_dim) override {
    const int D = n_heads * head_dim;
    const float* src = buf(qkv).f.data();
    float* kc = buf(kcache).f.data();
    float* vc = buf(vcache).f.data();
    float* dst = buf(out).f.data();
    const int base = Tk - Tq;
    qpack_.resize(static_cast<size_t>(Tq) * D);
    for (int t = 0; t < Tq; ++t) {
      const float* row = src + static_cast<size_t>(t) * 3 * D;
      std::memcpy(qpack_.data() + static_cast<size_t>(t) * D, row, D * sizeof(float));
      std::memcpy(kc + static_cast<size_t>(base + t) * D, row + D, D * sizeof(float));
      std::memcpy(vc + static_cast<size_t>(base + t) * D, row + 2 * D, D * sizeof(float));
    }
    cpu::attention_causal_range(qpack_.data(), kc, vc, Tq, Tk, base, n_heads,
                                head_dim, dst);
  }

 private:
  struct Buffer {
    std::vector<float> f;
    std::vector<int32_t> i;
  };
  Buffer& buf(Buf b) {
    if (b < 0 || static_cast<size_t>(b) >= buffers_.size()) {
      throw std::runtime_error("cpu backend: bad buffer");
    }
    return buffers_[static_cast<size_t>(b)];
  }
  Buffer& buf_i32(Buf b) { return buf(b); }
  void ensure_scratch(size_t qn, int rows) {
    if (xq_.size() < qn) xq_.resize(qn);
    if (sx_.size() < static_cast<size_t>(rows)) {
      sx_.resize(rows);
      rowsum_.resize(rows);
    }
  }

  Precision precision_;
  std::vector<Buffer> buffers_;
  std::vector<std::unique_ptr<CpuWeight>> weights_;
  std::vector<int8_t> xq_;
  std::vector<float> sx_;
  std::vector<int32_t> rowsum_;
  std::vector<float> qpack_;
};

}  // namespace

std::unique_ptr<Backend> make_cpu_backend(Precision p) {
  return std::make_unique<CpuBackend>(p);
}

}  // namespace axion
