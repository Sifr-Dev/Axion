// CUDA backend: owns device buffers and resident weights, and dispatches the
// ops declared in axion/backend.h to the hand-written kernels in kernels.cu.
#include <cuda_runtime.h>

#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "axion/backend.h"
#include "axion/cuda_kernels.h"

namespace axion {
namespace {

void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string("cuda backend: ") + what + ": " +
                             cudaGetErrorString(e));
  }
}

struct CudaWeight {
  const LinearW* w = nullptr;
  float* f32 = nullptr;
  uint16_t* f16 = nullptr;
  int8_t* q = nullptr;
  float* scales = nullptr;
  int32_t* zeros = nullptr;
};

class CudaBackend final : public Backend {
 public:
  explicit CudaBackend(Precision p) : precision_(p) {
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    device_ = std::string("cuda:") + prop.name + " (sm_" +
              std::to_string(prop.major) + std::to_string(prop.minor) + ", " +
              std::to_string(prop.totalGlobalMem / (1024 * 1024)) + " MiB)";
  }

  ~CudaBackend() override {
    for (auto& b : buffers_) cudaFree(b.ptr);
    for (auto& p : vectors_) cudaFree(p);
    for (auto& w : weights_) {
      cudaFree(w->f32);
      cudaFree(w->f16);
      cudaFree(w->q);
      cudaFree(w->scales);
      cudaFree(w->zeros);
    }
    cudaFree(xq_);
    cudaFree(sx_);
    cudaFree(rs_);
  }

  const char* name() const override { return "cuda"; }
  std::string device_info() const override { return device_; }
  bool is_gpu() const override { return true; }
  Precision precision() const override { return precision_; }

  Buf alloc(size_t elems) override {
    void* p = nullptr;
    ck(cudaMalloc(&p, elems * sizeof(float)), "cudaMalloc");
    buffers_.push_back({p, elems * sizeof(float)});
    return static_cast<Buf>(buffers_.size() - 1);
  }
  Buf alloc_i32(size_t elems) override {
    void* p = nullptr;
    ck(cudaMalloc(&p, elems * sizeof(int32_t)), "cudaMalloc i32");
    buffers_.push_back({p, elems * sizeof(int32_t)});
    return static_cast<Buf>(buffers_.size() - 1);
  }
  void upload(Buf b, const float* host, size_t n) override {
    ck(cudaMemcpy(ptr(b), host, n * sizeof(float), cudaMemcpyHostToDevice),
       "upload");
  }
  void upload_i32(Buf b, const int32_t* host, size_t n) override {
    ck(cudaMemcpy(ptr(b), host, n * sizeof(int32_t), cudaMemcpyHostToDevice),
       "upload_i32");
  }
  void download(Buf b, float* host, size_t n) override {
    ck(cudaMemcpy(host, ptr(b), n * sizeof(float), cudaMemcpyDeviceToHost),
       "download");
  }
  void zero(Buf b, size_t n) override {
    ck(cudaMemset(ptr(b), 0, n * sizeof(float)), "zero");
  }

  void* prepare_weight(const LinearW& w) override {
    auto cw = std::make_unique<CudaWeight>();
    cw->w = &w;
    if (precision_ == Precision::FP32) {
      ck(cudaMalloc(&cw->f32, w.f32.size() * sizeof(float)), "weight f32");
      ck(cudaMemcpy(cw->f32, w.f32.data(), w.f32.size() * sizeof(float),
                    cudaMemcpyHostToDevice),
         "weight f32 copy");
    } else if (precision_ == Precision::F16) {
      ck(cudaMalloc(&cw->f16, w.f16.data.size() * sizeof(uint16_t)), "weight f16");
      ck(cudaMemcpy(cw->f16, w.f16.data.data(),
                    w.f16.data.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
         "weight f16 copy");
    } else {
      ck(cudaMalloc(&cw->q, w.i8.q.size()), "weight q");
      ck(cudaMalloc(&cw->scales, w.i8.scales.size() * sizeof(float)), "weight s");
      ck(cudaMalloc(&cw->zeros, w.i8.zeros.size() * sizeof(int32_t)), "weight z");
      ck(cudaMemcpy(cw->q, w.i8.q.data(), w.i8.q.size(), cudaMemcpyHostToDevice),
         "weight q copy");
      ck(cudaMemcpy(cw->scales, w.i8.scales.data(),
                    w.i8.scales.size() * sizeof(float), cudaMemcpyHostToDevice),
         "weight s copy");
      ck(cudaMemcpy(cw->zeros, w.i8.zeros.data(),
                    w.i8.zeros.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
         "weight z copy");
    }
    weights_.push_back(std::move(cw));
    return weights_.back().get();
  }

  void* prepare_vector(const float* v, size_t n) override {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(float)), "vector");
    ck(cudaMemcpy(p, v, n * sizeof(float), cudaMemcpyHostToDevice), "vector copy");
    vectors_.push_back(p);
    return p;
  }

  void linear(void* wh, Buf x, Buf y, int M, int N, int K) override {
    auto* w = static_cast<CudaWeight*>(wh);
    if (precision_ == Precision::INT8) {
      ensure_scratch(static_cast<size_t>(M) * K, M);
      cuda::quantize_rows_i8(static_cast<float*>(ptr(x)), M, K, xq_, sx_, rs_);
      cuda::linear_i8(xq_, sx_, rs_, w->q, w->scales, w->zeros, M, N, K,
                      static_cast<float*>(ptr(y)));
    } else if (precision_ == Precision::F16) {
      cuda::linear_f16(static_cast<float*>(ptr(x)), w->f16, M, N, K,
                       static_cast<float*>(ptr(y)));
    } else {
      cuda::linear_f32(static_cast<float*>(ptr(x)), w->f32, nullptr, M, N, K,
                       static_cast<float*>(ptr(y)));
    }
  }

  void norm(Buf x, Buf y, void* wh, int M, int D, float eps) override {
    cuda::rmsnorm(static_cast<float*>(ptr(x)), static_cast<float*>(wh), eps, M, D,
                  static_cast<float*>(ptr(y)));
  }
  void silu(Buf x, int n) override { cuda::silu(static_cast<float*>(ptr(x)), n); }
  void gelu(Buf x, int n) override { cuda::gelu(static_cast<float*>(ptr(x)), n); }
  void mul(Buf a, Buf b, int n) override {
    cuda::mul_inplace(static_cast<float*>(ptr(b)), static_cast<float*>(ptr(a)), n);
  }
  void softmax(Buf x, int rows, int cols) override {
    cuda::softmax_rows(static_cast<float*>(ptr(x)), rows, cols);
  }
  void add(Buf dst, Buf src, int n) override {
    cuda::residual_add(static_cast<float*>(ptr(dst)), static_cast<float*>(ptr(src)),
                       n);
  }
  void embed(void* tok_table, Buf tokens, Buf x, int n, int D, void* pos_table,
             int pos_offset) override {
    cuda::embed(static_cast<float*>(tok_table),
                static_cast<int32_t*>(ptr(tokens)), static_cast<float*>(pos_table),
                static_cast<float*>(ptr(x)), n, D, pos_offset);
  }
  void attention(Buf qkv, int Tq, int Tk, Buf kcache, Buf vcache, Buf out,
                 int n_heads, int head_dim) override {
    cuda::attention(static_cast<float*>(ptr(qkv)), Tq, Tk,
                    static_cast<float*>(ptr(kcache)),
                    static_cast<float*>(ptr(vcache)), static_cast<float*>(ptr(out)),
                    n_heads, head_dim);
  }
  void sync() override { ck(cudaDeviceSynchronize(), "sync"); }

 private:
  struct Buffer {
    void* ptr = nullptr;
    size_t bytes = 0;
  };
  void* ptr(Buf b) {
    if (b < 0 || static_cast<size_t>(b) >= buffers_.size()) {
      throw std::runtime_error("cuda backend: bad buffer handle");
    }
    return buffers_[static_cast<size_t>(b)].ptr;
  }
  void ensure_scratch(size_t elems, int rows) {
    if (elems > scratch_elems_) {
      cudaFree(xq_);
      xq_ = nullptr;
      ck(cudaMalloc(&xq_, elems), "scratch xq");
      scratch_elems_ = elems;
    }
    if (rows > scratch_rows_) {
      cudaFree(sx_);
      cudaFree(rs_);
      sx_ = nullptr;
      rs_ = nullptr;
      ck(cudaMalloc(&sx_, rows * sizeof(float)), "scratch sx");
      ck(cudaMalloc(&rs_, rows * sizeof(int32_t)), "scratch rs");
      scratch_rows_ = rows;
    }
  }

  Precision precision_;
  std::string device_;
  std::vector<Buffer> buffers_;
  std::vector<void*> vectors_;
  std::vector<std::unique_ptr<CudaWeight>> weights_;
  int8_t* xq_ = nullptr;
  float* sx_ = nullptr;
  int32_t* rs_ = nullptr;
  size_t scratch_elems_ = 0;
  int scratch_rows_ = 0;
};

int g_state = -1;
std::string g_reason;

void probe() {
  if (g_state >= 0) return;
  int count = 0;
  cudaError_t e = cudaGetDeviceCount(&count);
  if (e != cudaSuccess) {
    g_state = 0;
    g_reason = std::string("cudaGetDeviceCount failed: ") + cudaGetErrorString(e);
  } else if (count == 0) {
    g_state = 0;
    g_reason = "cudaGetDeviceCount returned 0 devices";
  } else {
    g_state = 1;
  }
}

}  // namespace

bool cuda_available() {
  probe();
  return g_state == 1;
}

const char* cuda_unavailable_reason() {
  probe();
  return g_reason.empty() ? "CUDA device available" : g_reason.c_str();
}

std::unique_ptr<Backend> make_cuda_backend(Precision p) {
  if (!cuda_available()) {
    throw std::runtime_error(std::string("CUDA unavailable: ") +
                             cuda_unavailable_reason());
  }
  ck(cudaSetDevice(0), "cudaSetDevice");
  return std::make_unique<CudaBackend>(p);
}

}  // namespace axion
