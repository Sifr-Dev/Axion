#include "axion/engine.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "axion/kernels_cpu.h"

namespace axion {

void Trace::add(const std::string& name, int r, int c,
                const std::vector<float>& v) {
  names.push_back(name);
  values.push_back(v);
  rows.push_back(r);
  cols.push_back(c);
}

const std::vector<float>* Trace::find(const std::string& name) const {
  for (size_t i = 0; i < names.size(); ++i) {
    if (names[i] == name) return &values[i];
  }
  return nullptr;
}

void Trace::clear() {
  names.clear();
  values.clear();
  rows.clear();
  cols.clear();
}

StepStats compare(const float* ref, const float* test, size_t n) {
  StepStats s;
  if (n == 0) return s;
  double max_abs = 0.0, sum_abs = 0.0, num = 0.0, den = 0.0, dot = 0.0;
  double nr = 0.0, nt = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double a = ref[i], b = test[i];
    const double d = std::fabs(a - b);
    max_abs = std::max(max_abs, d);
    sum_abs += d;
    num += d * d;
    den += a * a;
    dot += a * b;
    nr += a * a;
    nt += b * b;
  }
  s.max_abs = max_abs;
  s.mean_abs = sum_abs / static_cast<double>(n);
  s.rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
  s.cosine = (nr > 0.0 && nt > 0.0) ? dot / (std::sqrt(nr) * std::sqrt(nt)) : 0.0;
  s.count = static_cast<int>(n);
  return s;
}

Engine::Engine(const Model& model, std::unique_ptr<Backend> backend)
    : model_(model), backend_(std::move(backend)) {
  if (!backend_) throw std::runtime_error("engine: null backend");
  const Config& c = model.cfg;
  max_seq_ = c.max_seq;
  d_ = c.d_model;
  const int D = d_, F = c.d_ff, V = c.vocab;

  for (const auto& l : model.layers) {
    w_qkv_.push_back(backend_->prepare_weight(l.qkv));
    w_proj_.push_back(backend_->prepare_weight(l.proj));
    w_gate_.push_back(backend_->prepare_weight(l.gate));
    w_up_.push_back(backend_->prepare_weight(l.up));
    w_down_.push_back(backend_->prepare_weight(l.down));
    n1_.push_back(backend_->prepare_vector(l.n1.data(), D));
    n2_.push_back(backend_->prepare_vector(l.n2.data(), D));
  }
  w_head_ = backend_->prepare_weight(model.head);
  norm_w_ = backend_->prepare_vector(model.norm.data(), D);
  tok_table_ = backend_->prepare_vector(model.tok_emb.data(), model.tok_emb.size());
  pos_table_ = backend_->prepare_vector(model.pos_emb.data(), model.pos_emb.size());

  x_ = backend_->alloc(static_cast<size_t>(max_seq_) * D);
  xn_ = backend_->alloc(static_cast<size_t>(max_seq_) * D);
  qkv_ = backend_->alloc(static_cast<size_t>(max_seq_) * 3 * D);
  attn_ = backend_->alloc(static_cast<size_t>(max_seq_) * D);
  tmp_ = backend_->alloc(static_cast<size_t>(max_seq_) * D);
  down_ = backend_->alloc(static_cast<size_t>(max_seq_) * D);
  gate_ = backend_->alloc(static_cast<size_t>(max_seq_) * F);
  up_ = backend_->alloc(static_cast<size_t>(max_seq_) * F);
  logits_ = backend_->alloc(static_cast<size_t>(max_seq_) * V);
  tokbuf_ = backend_->alloc_i32(static_cast<size_t>(max_seq_));
  for (int i = 0; i < c.n_layers; ++i) {
    kcache_.push_back(backend_->alloc(static_cast<size_t>(max_seq_) * D));
    vcache_.push_back(backend_->alloc(static_cast<size_t>(max_seq_) * D));
  }
}

Engine::~Engine() = default;

void Engine::reset() {
  cached_len_ = 0;
  trace_.clear();
}

void Engine::record(const std::string& name, Buf b, int r, int c) {
  if (!tracing_) return;
  std::vector<float> v(static_cast<size_t>(r) * c);
  backend_->download(b, v.data(), v.size());
  trace_.add(name, r, c, v);
}

void Engine::forward(const int32_t* tokens, int n, float* logits) {
  if (n <= 0) return;
  if (cached_len_ + n > max_seq_) {
    throw std::runtime_error("engine: sequence exceeds max_seq");
  }
  if (tracing_) trace_.clear();
  const Config& c = model_.cfg;
  const int D = d_, F = c.d_ff, V = c.vocab;
  const int hd = D / c.n_heads;

  backend_->upload_i32(tokbuf_, tokens, static_cast<size_t>(n));
  backend_->embed(tok_table_, tokbuf_, x_, n, D, pos_table_, cached_len_);
  record("embed", x_, n, D);

  for (int li = 0; li < c.n_layers; ++li) {
    const std::string p = "blk." + std::to_string(li) + ".";
    backend_->norm(x_, xn_, n1_[static_cast<size_t>(li)], n, D, c.rms_eps);
    record(p + "n1", xn_, n, D);

    backend_->linear(w_qkv_[static_cast<size_t>(li)], xn_, qkv_, n, 3 * D, D);
    record(p + "qkv", qkv_, n, 3 * D);

    backend_->attention(qkv_, n, cached_len_ + n,
                        kcache_[static_cast<size_t>(li)],
                        vcache_[static_cast<size_t>(li)], attn_, c.n_heads, hd);
    record(p + "attn", attn_, n, D);

    backend_->linear(w_proj_[static_cast<size_t>(li)], attn_, tmp_, n, D, D);
    record(p + "proj", tmp_, n, D);
    backend_->add(x_, tmp_, n * D);
    record(p + "resid1", x_, n, D);

    backend_->norm(x_, xn_, n2_[static_cast<size_t>(li)], n, D, c.rms_eps);
    record(p + "n2", xn_, n, D);

    backend_->linear(w_gate_[static_cast<size_t>(li)], xn_, gate_, n, F, D);
    record(p + "gate", gate_, n, F);
    backend_->linear(w_up_[static_cast<size_t>(li)], xn_, up_, n, F, D);
    record(p + "up", up_, n, F);
    backend_->silu(gate_, n * F);
    backend_->mul(up_, gate_, n * F);  // gate = silu(gate) * up
    record(p + "ffn_act", gate_, n, F);

    backend_->linear(w_down_[static_cast<size_t>(li)], gate_, down_, n, D, F);
    record(p + "down", down_, n, D);
    backend_->add(x_, down_, n * D);
    record(p + "resid2", x_, n, D);
  }

  backend_->norm(x_, xn_, norm_w_, n, D, c.rms_eps);
  record("final_norm", xn_, n, D);
  backend_->linear(w_head_, xn_, logits_, n, V, D);
  backend_->sync();
  backend_->download(logits_, logits, static_cast<size_t>(n) * V);
  if (cached_len_ + n > max_seq_) throw std::runtime_error("engine: cache overflow");
  cached_len_ += n;
}

std::vector<int32_t> Engine::generate(const std::vector<int32_t>& prompt,
                                      int max_new, int32_t stop_token) {
  std::vector<int32_t> out;
  if (prompt.empty()) throw std::runtime_error("generate: empty prompt");
  if (cached_len_ + static_cast<int>(prompt.size()) > max_seq_) {
    throw std::runtime_error("generate: prompt too long");
  }
  const int V = model_.cfg.vocab;
  std::vector<float> logits(static_cast<size_t>(prompt.size()) * V);
  forward(prompt.data(), static_cast<int>(prompt.size()), logits.data());

  auto pick = [&](const float* row) {
    int best = 0;
    for (int i = 1; i < V; ++i) {
      if (row[i] > row[best]) best = i;
    }
    return best;
  };

  int32_t next = pick(logits.data() + (prompt.size() - 1) * V);
  if (next == stop_token) return out;
  out.push_back(next);
  std::vector<float> one(V);
  for (int i = 1; i < max_new; ++i) {
    if (cached_len_ >= max_seq_) break;
    int32_t tok = next;
    forward(&tok, 1, one.data());
    next = pick(one.data());
    if (next == stop_token) break;
    out.push_back(next);
  }
  return out;
}

}  // namespace axion
