// Axion test suite. One binary, one subcommand per CTest test.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "axion/backend.h"
#include "axion/engine.h"
#include "axion/kernels_cpu.h"
#include "axion/model.h"
#include "axion/quant.h"
#include "axion/tensor.h"
#include "tools_eval.h"

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond)                                                          \
  do {                                                                       \
    ++g_checks;                                                              \
    if (!(cond)) {                                                           \
      ++g_failures;                                                          \
      std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
    }                                                                        \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                \
  do {                                                                       \
    ++g_checks;                                                              \
    const double _a = (a), _b = (b);                                         \
    if (!(std::fabs(_a - _b) <= (tol))) {                                    \
      ++g_failures;                                                          \
      std::printf("  FAIL %s:%d: |%s - %s| = %.6g > %.6g\n", __FILE__,       \
                  __LINE__, #a, #b, std::fabs(_a - _b), double(tol));        \
    }                                                                        \
  } while (0)

void fill(std::vector<float>& v, std::mt19937& rng, float lo = -1.f, float hi = 1.f) {
  std::uniform_real_distribution<float> d(lo, hi);
  for (auto& x : v) x = d(rng);
}

constexpr const char* kModel = "models/tiny_copy.axn";
constexpr const char* kEval = "models/eval_set.json";

// --------------------------------------------------------------- kernels
void test_kernels() {
  std::printf("kernels\n");
  std::mt19937 rng(7);

  // linear_f32 vs an independent naive loop
  {
    const int M = 5, N = 7, K = 13;
    std::vector<float> x(M * K), w(N * K), b(N), y(M * N), ref(M * N, 0.f);
    fill(x, rng);
    fill(w, rng);
    fill(b, rng);
    axion::cpu::linear_f32(x.data(), w.data(), b.data(), M, N, K, y.data());
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        double acc = b[n];
        for (int k = 0; k < K; ++k) acc += double(x[m * K + k]) * w[n * K + k];
        ref[m * N + n] = float(acc);
        CHECK_NEAR(y[m * N + n], ref[m * N + n], 1e-5);
      }
  }

  // int8 GEMV/GEMM against dequantized reference
  {
    const int M = 4, N = 6, K = 32;
    std::vector<float> x(M * K), w(N * K), y(M * N);
    fill(x, rng, -2.f, 2.f);
    fill(w, rng, -1.f, 1.f);
    auto wm = axion::Int8Matrix::quantize(w.data(), N, K);
    std::vector<int8_t> xq(M * K);
    std::vector<float> sx(M);
    std::vector<int32_t> rs(M);
    axion::cpu::quantize_rows_i8(x.data(), M, K, xq.data(), sx.data(), rs.data());
    axion::cpu::linear_int8(xq.data(), sx.data(), rs.data(), wm, M, N, K, y.data());
    std::vector<float> dq;
    wm.dequantize(dq);
    double max_rel = 0;
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        double acc = 0, norm = 0;
        for (int k = 0; k < K; ++k) {
          acc += double(x[m * K + k]) * dq[n * K + k];
          norm += std::fabs(double(x[m * K + k]) * dq[n * K + k]);
        }
        max_rel = std::max(max_rel, std::fabs(acc - y[m * N + n]) / (norm + 1e-9));
      }
    }
    CHECK(max_rel < 2e-2);  // int8 activation quantization error
  }

  // fp16 linear against a float reference
  {
    const int M = 3, N = 5, K = 17;
    std::vector<float> x(M * K), w(N * K), y(M * N);
    fill(x, rng);
    fill(w, rng);
    auto wm = axion::Fp16Matrix::from_fp32(w.data(), N, K);
    axion::cpu::linear_f16(x.data(), wm.data.data(), M, N, K, y.data());
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        double acc = 0;
        for (int k = 0; k < K; ++k)
          acc += double(x[m * K + k]) * axion::half_to_float(wm.data[n * K + k]);
        double tol = 1e-3 * (1.0 + std::fabs(acc));
        CHECK_NEAR(y[m * N + n], acc, tol);
      }
  }

  // rmsnorm
  {
    const int M = 3, D = 16;
    std::vector<float> x(M * D), w(D), y(M * D);
    fill(x, rng, -3.f, 3.f);
    fill(w, rng, 0.5f, 1.5f);
    axion::cpu::rmsnorm(x.data(), w.data(), 1e-5f, M, D, y.data());
    for (int m = 0; m < M; ++m) {
      double ss = 0;
      for (int d = 0; d < D; ++d) ss += double(x[m * D + d]) * x[m * D + d];
      const double r = 1.0 / std::sqrt(ss / D + 1e-5);
      for (int d = 0; d < D; ++d) {
        CHECK_NEAR(y[m * D + d], x[m * D + d] * r * w[d], 1e-5);
      }
    }
  }

  // softmax rows sum to one and are monotone
  {
    const int R = 4, C = 9;
    std::vector<float> x(R * C), y(R * C);
    fill(x, rng, -4.f, 4.f);
    axion::cpu::softmax_rows(x.data(), R, C, y.data());
    for (int r = 0; r < R; ++r) {
      double s = 0;
      for (int c = 0; c < C; ++c) s += y[r * C + c];
      CHECK_NEAR(s, 1.0, 1e-6);
    }
    // shift invariance and argmax preservation
    std::vector<float> shifted(x.size());
    for (size_t i = 0; i < x.size(); ++i) shifted[i] = x[i] + 3.5f;
    std::vector<float> z(R * C);
    axion::cpu::softmax_rows(shifted.data(), R, C, z.data());
    for (size_t i = 0; i < x.size(); ++i) CHECK_NEAR(z[i], y[i], 1e-6);
    for (int r = 0; r < R; ++r) {
      int best_x = 0, best_y = 0;
      for (int c = 1; c < C; ++c) {
        if (x[r * C + c] > x[r * C + best_x]) best_x = c;
        if (y[r * C + c] > y[r * C + best_y]) best_y = c;
      }
      CHECK(best_x == best_y);
    }
  }

  // silu / gelu reference points
  {
    const float xs[3] = {-2.f, 0.f, 2.f};
    float y[3];
    axion::cpu::silu(xs, 3, y);
    CHECK_NEAR(y[0], -2.f / (1.f + std::exp(2.f)), 1e-6);
    CHECK_NEAR(y[1], 0.0, 1e-7);
    CHECK_NEAR(y[2], 2.f / (1.f + std::exp(-2.f)), 1e-6);
    axion::cpu::gelu(xs, 3, y);
    CHECK_NEAR(y[1], 0.0, 1e-7);
    CHECK(y[2] > 1.9f && y[2] < 2.0f);
    CHECK(y[0] < -0.04f && y[0] > -0.06f);
  }

  // causal attention, incremental range vs full
  {
    const int T = 6, H = 2, hd = 4, D = H * hd;
    std::vector<float> q(T * D), k(T * D), v(T * D), full(T * D), inc(T * D, 0.f);
    fill(q, rng);
    fill(k, rng);
    fill(v, rng);
    axion::cpu::attention_causal(q.data(), k.data(), v.data(), T, H, hd, full.data());
    // Query rows 3..5 attend over the same cache, offset 3.
    axion::cpu::attention_causal_range(q.data() + 3 * D, k.data(), v.data(), 3, T,
                                       3, H, hd, inc.data());
    for (int i = 0; i < 3 * D; ++i) CHECK_NEAR(inc[i], full[3 * D + i], 1e-6);

    // first query attends only to key 0
    double mx = 0;
    for (int h = 0; h < H; ++h)
      for (int d = 0; d < hd; ++d) {
        mx = std::max(mx, double(std::fabs(full[h * hd + d] - v[h * hd + d])));
      }
    CHECK(mx < 1e-6);
  }

  // quantize_rows_i8 reconstruction
  {
    const int M = 4, K = 20;
    std::vector<float> x(M * K);
    fill(x, rng, -5.f, 5.f);
    std::vector<int8_t> xq(M * K);
    std::vector<float> sx(M);
    std::vector<int32_t> rs(M);
    axion::cpu::quantize_rows_i8(x.data(), M, K, xq.data(), sx.data(), rs.data());
    for (int m = 0; m < M; ++m) {
      float amax = 0;
      for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(x[m * K + k]));
      CHECK_NEAR(sx[m], amax / 127.f, 1e-7);
      for (int k = 0; k < K; ++k) {
        CHECK_NEAR(xq[m * K + k] * sx[m], x[m * K + k], amax / 127.f + 1e-5);
      }
    }
  }

  std::printf("  %d checks\n", g_checks);
}

// ------------------------------------------------------------------ quant
void test_quant() {
  std::printf("quant\n");
  std::mt19937 rng(11);

  std::vector<float> w(8 * 24);
  fill(w, rng, -2.f, 3.f);
  auto m = axion::Int8Matrix::quantize(w.data(), 8, 24);
  std::vector<float> dq;
  m.dequantize(dq);
  double max_err = axion::Int8Matrix::max_quant_error(w.data(), 8, 24, m);
  CHECK(max_err < 0.02);
  CHECK(m.q.size() == 8u * 24u);
  for (int r = 0; r < 8; ++r) {
    CHECK(m.scales[r] > 0.f);
    CHECK(m.zeros[r] >= 0 && m.zeros[r] <= 255);
  }

  // half conversion round-trip on exactly representable values
  for (float v : {0.f, 1.f, -1.f, 0.5f, 2.f, 1024.f, 65504.f, -0.25f}) {
    const float back = axion::half_to_float(axion::float_to_half(v));
    CHECK_NEAR(back, v, 0.0);
  }
  // rounding + subnormal
  CHECK_NEAR(axion::half_to_float(axion::float_to_half(1.0f / 3.0f)), 0.333251953125, 1e-9);
  CHECK(axion::half_to_float(axion::float_to_half(1e-8f)) < 1e-7f);

  auto fm = axion::Fp16Matrix::from_fp32(w.data(), 8, 24);
  CHECK(axion::Fp16Matrix::max_quant_error(w.data(), 8, 24, fm) < 0.002);

  // tensor helpers
  axion::Tensor a(2, 3, 1.f), b(2, 3, 1.f);
  b(1, 2) = 3.f;
  CHECK_NEAR(axion::Tensor::max_abs_diff(a, b), 2.0, 0.0);
  CHECK_NEAR(axion::Tensor::cosine(a, a), 1.0, 1e-12);
  std::printf("  %d checks\n", g_checks);
}

// ------------------------------------------------------------------ model
void test_model() {
  std::printf("model\n");
  axion::Model m = axion::Model::load(kModel);
  CHECK(m.cfg.vocab == 34);
  CHECK(m.cfg.d_model == 96);
  CHECK(m.cfg.n_layers == 3);
  CHECK(m.cfg.n_heads == 4);
  CHECK(m.cfg.d_ff == 256);
  CHECK(m.cfg.max_seq == 32);
  CHECK(m.layers.size() == 3);
  CHECK(m.tok_emb.size() == 34u * 96u);
  CHECK(m.pos_emb.size() == 32u * 96u);
  CHECK(m.norm.size() == 96u);
  CHECK(m.head.rows == 34 && m.head.cols == 96);
  CHECK(m.head.has_i8);
  CHECK(m.layers[0].qkv.rows == 288 && m.layers[0].qkv.cols == 96);
  CHECK(m.layers[0].down.rows == 96 && m.layers[0].down.cols == 256);
  CHECK(m.matrix_names().size() == 16);
  CHECK(m.matrix("blk.2.gate.weight") == &m.layers[2].gate);
  CHECK(m.matrix("blk.9.gate.weight") == nullptr);
  CHECK(m.matrix("nope") == nullptr);

  const size_t f32 = m.weight_bytes(axion::Precision::FP32);
  const size_t i8 = m.weight_bytes(axion::Precision::INT8);
  const size_t f16 = m.weight_bytes(axion::Precision::F16);
  CHECK(i8 < f32 / 3);
  CHECK(f16 == f32 / 2);
  CHECK(m.header.get_str("format") == "AXN1");
  CHECK(m.header.at("meta").get_num("acc_fp32") > 0.99);
  CHECK(m.header.at("tokens").get_int("vocab") == 34);
  std::printf("  weights: fp32 %.3f MB, int8 %.3f MB, f16 %.3f MB\n",
              f32 / 1e6, i8 / 1e6, f16 / 1e6);
  std::printf("  %d checks\n", g_checks);
}

// -------------------------------------------------------------------- e2e
struct EvalSummary {
  double exact = 0, top1 = 0, ppl = 0;
  std::vector<std::vector<int32_t>> preds;
};

EvalSummary eval(const axion::Model& m, axion::Precision p, int limit) {
  auto backend = axion::make_backend(p, false);
  axion::Engine eng(m, std::move(backend));
  auto ev = axion::test::load_eval(kEval, limit);
  EvalSummary s;
  long long labeled = 0, correct = 0, exact = 0;
  double nll = 0;
  const int V = m.cfg.vocab;
  for (const auto& seq : ev) {
    const int T = int(seq.tokens.size());
    std::vector<float> logits(size_t(T) * V);
    eng.reset();
    eng.forward(seq.tokens.data(), T, logits.data());
    bool all = true;
    std::vector<int32_t> pred(T);
    for (int t = 0; t < T; ++t) {
      const float* row = logits.data() + size_t(t) * V;
      pred[t] = axion::test::argmax(row, V);
      if (seq.labels[t] >= 0) {
        ++labeled;
        if (pred[t] == seq.labels[t]) ++correct;
        else all = false;
        nll -= axion::test::log_softmax_at(row, V, seq.labels[t]);
      }
    }
    if (all) ++exact;
    s.preds.push_back(std::move(pred));
  }
  s.exact = double(exact) / ev.size();
  s.top1 = labeled ? double(correct) / labeled : 0;
  s.ppl = std::exp(nll / labeled);
  return s;
}

void test_e2e() {
  std::printf("e2e\n");
  axion::Model m = axion::Model::load(kModel);
  const int limit = 256;
  EvalSummary fp32 = eval(m, axion::Precision::FP32, limit);
  EvalSummary f16 = eval(m, axion::Precision::F16, limit);
  EvalSummary i8 = eval(m, axion::Precision::INT8, limit);
  std::printf("  fp32 exact %.4f top1 %.4f ppl %.4f\n", fp32.exact, fp32.top1, fp32.ppl);
  std::printf("  f16  exact %.4f top1 %.4f ppl %.4f\n", f16.exact, f16.top1, f16.ppl);
  std::printf("  int8 exact %.4f top1 %.4f ppl %.4f\n", i8.exact, i8.top1, i8.ppl);
  CHECK(fp32.exact >= 0.99);
  CHECK(i8.exact >= 0.99);
  CHECK(f16.exact >= 0.99);
  CHECK(std::fabs(i8.exact - fp32.exact) <= 0.01);

  long long n = 0, same = 0;
  for (size_t s = 0; s < fp32.preds.size(); ++s)
    for (size_t t = 0; t < fp32.preds[s].size(); ++t) {
      ++n;
      if (fp32.preds[s][t] == i8.preds[s][t]) ++same;
    }
  const double agree = double(same) / n;
  std::printf("  int8-vs-fp32 top-1 agreement %.6f\n", agree);
  CHECK(agree >= 0.99);

  // Greedy generation reproduces the copy task (induction head, not lookup).
  auto ev = axion::test::load_eval(kEval, 1);
  const auto& seq = ev[0];
  int sep = -1;
  for (size_t i = 0; i < seq.tokens.size(); ++i)
    if (seq.tokens[i] == 30) { sep = int(i); break; }
  CHECK(sep > 0);
  std::vector<int32_t> prompt(seq.tokens.begin(), seq.tokens.begin() + sep + 1);
  const int n_copy = sep - 1;
  axion::Engine eng(m, axion::make_backend(axion::Precision::FP32, false));
  auto out = eng.generate(prompt, n_copy + 1, 32);
  // generate() omits the stop token, so the copy span is exactly n_copy long.
  CHECK(int(out.size()) == n_copy);
  for (int i = 0; i < n_copy && i < int(out.size()); ++i) {
    CHECK(out[i] == seq.tokens[size_t(sep + 1 + i)]);
  }

  // Feeding the copied prefix must make EOS the greedy next token.
  std::vector<int32_t> full(prompt);
  for (int i = 0; i < n_copy; ++i) full.push_back(seq.tokens[size_t(sep + 1 + i)]);
  std::vector<float> eos_logits(full.size() * m.cfg.vocab);
  axion::Engine eos_eng(m, axion::make_backend(axion::Precision::FP32, false));
  eos_eng.reset();
  eos_eng.forward(full.data(), int(full.size()), eos_logits.data());
  CHECK(axion::test::argmax(eos_logits.data() + (full.size() - 1) * m.cfg.vocab,
                            m.cfg.vocab) == 32);

  // Trace has per-layer entries and int8 stays close to fp32.
  axion::Engine t32(m, axion::make_backend(axion::Precision::FP32, false));
  axion::Engine t8(m, axion::make_backend(axion::Precision::INT8, false));
  t32.set_trace(true);
  t8.set_trace(true);
  std::vector<float> a(size_t(seq.tokens.size()) * m.cfg.vocab);
  std::vector<float> b(a.size());
  t32.forward(seq.tokens.data(), int(seq.tokens.size()), a.data());
  t8.forward(seq.tokens.data(), int(seq.tokens.size()), b.data());
  CHECK(t32.trace().names.size() > 30);
  double worst_cos = 1.0;
  for (size_t i = 0; i < t32.trace().names.size(); ++i) {
    const auto* other = t8.trace().find(t32.trace().names[i]);
    CHECK(other != nullptr);
    if (!other) continue;
    const auto st = axion::compare(t32.trace().values[i].data(), other->data(),
                                   other->size());
    worst_cos = std::min(worst_cos, st.cosine);
  }
  std::printf("  worst per-layer cosine %.6f\n", worst_cos);
  CHECK(worst_cos >= 0.999);
  std::printf("  %d checks\n", g_checks);
}

// ------------------------------------------------------------------- cuda
void test_cuda() {
  std::printf("cuda\n");
  if (!axion::cuda_available()) {
    std::printf("  SKIP: %s\n", axion::cuda_unavailable_reason());
    return;
  }
  axion::Model m = axion::Model::load(kModel);
  auto ev = axion::test::load_eval(kEval, 3);
  for (axion::Precision p : {axion::Precision::FP32, axion::Precision::F16,
                             axion::Precision::INT8}) {
    axion::Backend* raw_cpu = nullptr;
    auto cpu_b = axion::make_backend(p, false);
    raw_cpu = cpu_b.get();
    axion::Engine ec(m, std::move(cpu_b));
    axion::Engine eg(m, axion::make_backend(p, true));
    std::printf("  backend: %s\n", eg.backend().device_info().c_str());
    double worst = 0, worst_cos = 1;
    for (const auto& s : ev) {
      const int T = int(s.tokens.size());
      const int V = m.cfg.vocab;
      std::vector<float> lc(size_t(T) * V), lg(size_t(T) * V);
      ec.reset();
      eg.reset();
      ec.forward(s.tokens.data(), T, lc.data());
      eg.forward(s.tokens.data(), T, lg.data());
      const auto st = axion::compare(lc.data(), lg.data(), lc.size());
      worst = std::max(worst, st.max_abs);
      worst_cos = std::min(worst_cos, st.cosine);
      int agree = 0;
      for (int t = 0; t < T; ++t) {
        if (axion::test::argmax(lc.data() + size_t(t) * V, V) ==
            axion::test::argmax(lg.data() + size_t(t) * V, V)) ++agree;
      }
      CHECK(agree == T);
    }
    std::printf("    %s max_abs %.3g cosine %.7f\n", axion::precision_name(p),
                worst, worst_cos);
    const double tol = p == axion::Precision::FP32 ? 1e-3 : 5e-2;
    CHECK(worst <= tol);
    CHECK(worst_cos >= 0.9999);
    (void)raw_cpu;
  }
  std::printf("  %d checks\n", g_checks);
}

}  // namespace

int main(int argc, char** argv) {
  const std::string t = argc > 1 ? argv[1] : "";
  try {
    if (t == "kernels") test_kernels();
    else if (t == "quant") test_quant();
    else if (t == "model") test_model();
    else if (t == "e2e") test_e2e();
    else if (t == "cuda") test_cuda();
    else {
      std::fprintf(stderr, "usage: %s kernels|quant|model|e2e|cuda\n", argv[0]);
      return 2;
    }
  } catch (const std::exception& e) {
    std::printf("  EXCEPTION: %s\n", e.what());
    return 1;
  }
  if (g_failures) {
    std::printf("%s: %d/%d checks FAILED\n", t.c_str(), g_failures, g_checks);
    return 1;
  }
  std::printf("%s: %d checks OK\n", t.c_str(), g_checks);
  return 0;
}
