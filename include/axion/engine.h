// Forward pass orchestration (shared by CPU and CUDA backends) and activation
// tracing for per-layer numerical error accounting.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "axion/backend.h"
#include "axion/model.h"

namespace axion {

struct Trace {
  std::vector<std::string> names;
  std::vector<std::vector<float>> values;
  std::vector<int> rows, cols;

  void add(const std::string& name, int r, int c, const std::vector<float>& v);
  const std::vector<float>* find(const std::string& name) const;
  void clear();
};

struct StepStats {
  double max_abs = 0.0;
  double mean_abs = 0.0;
  double rel_l2 = 0.0;
  double cosine = 0.0;
  int count = 0;
};

// Compare two equally-shaped activation buffers.
StepStats compare(const float* ref, const float* test, size_t n);

class Engine {
 public:
  Engine(const Model& model, std::unique_ptr<Backend> backend);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  const Model& model() const { return model_; }
  Backend& backend() { return *backend_; }
  Precision precision() const { return backend_->precision(); }

  // Clear the KV cache (start a new sequence).
  void reset();

  // Run `n` tokens through the model, appending to the KV cache.
  // logits must hold n * vocab floats (row i = logits for token i).
  void forward(const int32_t* tokens, int n, float* logits);

  // Greedy decode helper: generate up to max_new tokens after `prompt`.
  std::vector<int32_t> generate(const std::vector<int32_t>& prompt, int max_new,
                                int32_t stop_token);

  void set_trace(bool on) { tracing_ = on; }
  bool tracing() const { return tracing_; }
  const Trace& trace() const { return trace_; }

  int cached_len() const { return cached_len_; }

 private:
  void record(const std::string& name, Buf b, int r, int c);

  const Model& model_;
  std::unique_ptr<Backend> backend_;
  std::vector<void*> w_qkv_, w_proj_, w_gate_, w_up_, w_down_;
  void* w_head_ = nullptr;
  std::vector<void*> n1_, n2_;
  void* norm_w_ = nullptr;
  void* tok_table_ = nullptr;
  void* pos_table_ = nullptr;

  Buf x_, xn_, qkv_, attn_, tmp_, gate_, up_, down_, logits_, tokbuf_;
  std::vector<Buf> kcache_, vcache_;

  int max_seq_ = 0;
  int d_ = 0;
  int cached_len_ = 0;
  bool tracing_ = false;
  Trace trace_;
};

}  // namespace axion
