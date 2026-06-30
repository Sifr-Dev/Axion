// Backend abstraction: one forward-pass implementation, two implementations of
// the arithmetic (CPU reference, hand-written CUDA). Buffers are backend-owned
// handles so the same orchestration code runs on host or device without
// per-op copies.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "axion/model.h"

namespace axion {

using Buf = int;

class Backend {
 public:
  virtual ~Backend() = default;

  virtual const char* name() const = 0;
  virtual std::string device_info() const { return name(); }
  virtual bool is_gpu() const { return false; }
  virtual Precision precision() const = 0;

  // ---- buffer management (backend-owned, no implicit host copies)
  virtual Buf alloc(size_t elems) = 0;
  virtual Buf alloc_i32(size_t elems) = 0;
  virtual void upload(Buf b, const float* host, size_t n) = 0;
  virtual void download(Buf b, float* host, size_t n) = 0;
  virtual void upload_i32(Buf b, const int32_t* host, size_t n) = 0;
  virtual void zero(Buf b, size_t n) = 0;

  // ---- resident weights
  virtual void* prepare_weight(const LinearW& w) = 0;
  virtual void* prepare_vector(const float* v, size_t n) = 0;

  // ---- ops mirroring include/axion/kernels_cpu.h
  virtual void linear(void* wh, Buf x, Buf y, int M, int N, int K) = 0;
  virtual void norm(Buf x, Buf y, void* wh, int M, int D, float eps) = 0;
  virtual void silu(Buf x, int n) = 0;
  virtual void gelu(Buf x, int n) = 0;
  virtual void mul(Buf a, Buf b, int n) = 0;   // b *= a
  virtual void softmax(Buf x, int rows, int cols) = 0;
  virtual void add(Buf dst, Buf src, int n) = 0;
  virtual void embed(void* tok_table, Buf tokens, Buf x, int n, int D,
                     void* pos_table, int pos_offset) = 0;
  // Appends Tq rows of qkv ([Tq, 3*D]) to the KV cache and attends over Tk
  // positions, writing [Tq, D] to out.
  virtual void attention(Buf qkv, int Tq, int Tk, Buf kcache, Buf vcache,
                         Buf out, int n_heads, int head_dim) = 0;
  virtual void sync() {}
};

// Factory. `gpu=true` throws if the binary was built without CUDA support.
std::unique_ptr<Backend> make_backend(Precision p, bool gpu);
bool cuda_available();
bool cuda_compiled();
const char* cuda_unavailable_reason();

}  // namespace axion
