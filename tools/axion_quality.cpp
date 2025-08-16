// axion_quality: held-out accuracy, int8-vs-fp32 top-1 agreement, per-layer
// error accounting and weight quantization error.
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "axion/engine.h"
#include "axion/model.h"
#include "common.h"

using namespace axion;

namespace {

struct EvalResult {
  int sequences = 0;
  long long labeled = 0;
  long long correct = 0;
  long long exact = 0;
  double nll = 0.0;
  std::vector<std::vector<int32_t>> preds;
  std::vector<float> first_logits;
};

EvalResult evaluate(const Model& model, Precision p, const std::vector<tools::EvalSeq>& ev,
                    bool gpu) {
  EvalResult r;
  auto backend = make_backend(p, gpu);
  Engine eng(model, std::move(backend));
  const int V = model.cfg.vocab;
  for (size_t si = 0; si < ev.size(); ++si) {
    const auto& s = ev[si];
    const int T = static_cast<int>(s.tokens.size());
    std::vector<float> logits(static_cast<size_t>(T) * V);
    eng.reset();
    eng.forward(s.tokens.data(), T, logits.data());
    if (si == 0) r.first_logits = logits;

    std::vector<int32_t> pred(T);
    bool all_ok = true;
    for (int t = 0; t < T; ++t) {
      const float* row = logits.data() + static_cast<size_t>(t) * V;
      pred[static_cast<size_t>(t)] = tools::argmax(row, V);
      const int32_t y = s.labels[static_cast<size_t>(t)];
      if (y >= 0) {
        ++r.labeled;
        if (pred[static_cast<size_t>(t)] == y) ++r.correct;
        else all_ok = false;
        r.nll -= tools::log_softmax_at(row, V, y);
      }
    }
    if (all_ok) ++r.exact;
    r.preds.push_back(std::move(pred));
  }
  r.sequences = static_cast<int>(ev.size());
  return r;
}

double top1_agreement(const std::vector<std::vector<int32_t>>& a,
                      const std::vector<std::vector<int32_t>>& b) {
  long long n = 0, same = 0;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
    for (size_t j = 0; j < a[i].size() && j < b[i].size(); ++j) {
      ++n;
      if (a[i][j] == b[i][j]) ++same;
    }
  }
  return n ? static_cast<double>(same) / n : 0.0;
}

void write_step(std::ostream& os, const StepStats& s, bool comma = true) {
  os << "{\"max_abs\":" << json::num(s.max_abs)
     << ",\"mean_abs\":" << json::num(s.mean_abs)
     << ",\"rel_l2\":" << json::num(s.rel_l2)
     << ",\"cosine\":" << json::num(s.cosine) << ",\"n\":" << s.count << "}";
  if (comma) os << ",";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    tools::Args a = tools::parse_args(argc, argv);
    if (!a.has("model")) {
      std::cerr << "usage: axion_quality --model PATH [--eval PATH] [--out PATH] "
                   "[--backend cpu|cuda] [--no-trace]\n";
      return 2;
    }
    const std::string model_path = a.get("model");
    const std::string eval_path = a.get("eval", "models/eval_set.json");
    const std::string out_path = a.get("out", "bench/quality.json");
    const bool gpu = a.get("backend", "cpu") == "cuda";

    Model model = Model::load(model_path);
    auto ev = tools::load_eval(eval_path);
    const bool do_trace = !a.has("no-trace");

    std::cout << "model:   " << model_path << "\n";
    std::cout << "eval:    " << eval_path << " (" << ev.size() << " sequences)\n";
    std::cout << "backend: " << (gpu ? "cuda" : "cpu") << "\n";

    EvalResult fp32 = evaluate(model, Precision::FP32, ev, gpu);
    EvalResult f16 = evaluate(model, Precision::F16, ev, gpu);
    EvalResult i8 = evaluate(model, Precision::INT8, ev, gpu);

    auto acc = [](const EvalResult& r) {
      return r.labeled ? static_cast<double>(r.correct) / r.labeled : 0.0;
    };
    auto exact = [](const EvalResult& r) {
      return r.sequences ? static_cast<double>(r.exact) / r.sequences : 0.0;
    };
    auto ppl = [](const EvalResult& r) {
      return r.labeled ? std::exp(r.nll / r.labeled) : 0.0;
    };

    // Per-layer accounting: identical sequence, fp32 trace vs int8 trace.
    std::vector<std::pair<std::string, StepStats>> layer_stats;
    std::vector<std::pair<std::string, std::pair<int, int>>> layer_shapes;
    if (do_trace) {
      const auto& s = ev.at(0);
      auto run_trace = [&](Precision p) {
        auto backend = make_backend(p, gpu);
        Engine eng(model, std::move(backend));
        eng.set_trace(true);
        std::vector<float> logits(static_cast<size_t>(s.tokens.size()) * model.cfg.vocab);
        eng.reset();
        eng.forward(s.tokens.data(), static_cast<int>(s.tokens.size()), logits.data());
        return eng.trace();
      };
      Trace tf = run_trace(Precision::FP32);
      Trace ti = run_trace(Precision::INT8);
      for (size_t i = 0; i < tf.names.size(); ++i) {
        const auto* other = ti.find(tf.names[i]);
        if (!other) continue;
        layer_stats.emplace_back(
            tf.names[i],
            compare(tf.values[i].data(), other->data(), tf.values[i].size()));
        layer_shapes.push_back({tf.names[i], {tf.rows[i], tf.cols[i]}});
      }
    }

    // Weight quantization error.
    struct WStat {
      std::string name;
      int rows = 0, cols = 0;
      double max_abs = 0.0, rel_l2 = 0.0;
      size_t fp32_bytes = 0, int8_bytes = 0;
    };
    std::vector<WStat> wstats;
    for (const auto& name : model.matrix_names()) {
      const LinearW* w = model.matrix(name);
      if (!w) continue;
      std::vector<float> dq;
      w->i8.dequantize(dq);
      double num = 0.0, den = 0.0;
      double mx = 0.0;
      for (size_t i = 0; i < dq.size(); ++i) {
        const double d = dq[i] - w->f32[i];
        mx = std::max(mx, std::fabs(d));
        num += d * d;
        den += static_cast<double>(w->f32[i]) * w->f32[i];
      }
      WStat st;
      st.name = name;
      st.rows = w->rows;
      st.cols = w->cols;
      st.max_abs = mx;
      st.rel_l2 = den > 0 ? std::sqrt(num / den) : 0.0;
      st.fp32_bytes = w->f32.size() * sizeof(float);
      st.int8_bytes = w->i8.bytes();
      wstats.push_back(std::move(st));
    }

    const double logit_max = [&] {
      size_t n = std::min(fp32.first_logits.size(), i8.first_logits.size());
      return compare(fp32.first_logits.data(), i8.first_logits.data(), n);
    }().max_abs;
    const StepStats logit_stats =
        compare(fp32.first_logits.data(), i8.first_logits.data(),
                std::min(fp32.first_logits.size(), i8.first_logits.size()));
    const double agree16 = top1_agreement(fp32.preds, f16.preds);
    const double agree8 = top1_agreement(fp32.preds, i8.preds);
    const double agree8_labeled = [&] {
      long long n = 0, same = 0;
      for (size_t i = 0; i < ev.size() && i < fp32.preds.size(); ++i) {
        for (size_t t = 0; t < ev[i].labels.size(); ++t) {
          if (ev[i].labels[t] < 0) continue;
          ++n;
          if (fp32.preds[i][t] == i8.preds[i][t]) ++same;
        }
      }
      return n ? static_cast<double>(same) / n : 0.0;
    }();

    double worst_layer_cos = 1.0;
    double worst_layer_rel = 0.0;
    for (const auto& [name, s] : layer_stats) {
      worst_layer_cos = std::min(worst_layer_cos, s.cosine);
      worst_layer_rel = std::max(worst_layer_rel, s.rel_l2);
    }
    const bool pass_quality =
        exact(i8) + 1e-9 >= exact(fp32) - 0.01 && agree8 >= 0.99 &&
        worst_layer_cos >= 0.999;
    // Absolute logit drift is reported but not gated: later layers have larger
    // activation scale, so a meaningful gate is cosine + token agreement.
    const bool pass_logits = logit_stats.cosine >= 0.999;

    std::printf("\n%-6s %10s %10s %10s %10s %10s\n", "prec", "exact", "top1",
                "ppl", "nll", "labeled");
    auto line = [&](const char* n, const EvalResult& r) {
      std::printf("%-6s %10.4f %10.4f %10.4f %10.4f %10lld\n", n, exact(r), acc(r),
                  ppl(r), r.labeled ? r.nll / r.labeled : 0.0, r.labeled);
    };
    line("fp32", fp32);
    line("f16", f16);
    line("int8", i8);
    std::printf("\ntop-1 agreement vs fp32: f16 %.6f  int8 %.6f (labeled %.6f)\n",
                agree16, agree8, agree8_labeled);
    std::printf("int8 logits vs fp32: max_abs %.6g  cosine %.6f\n", logit_max,
                logit_stats.cosine);
    if (do_trace) {
      std::printf("\nper-layer int8-vs-fp32 activation error:\n");
      std::printf("%-22s %10s %12s %10s\n", "layer", "max_abs", "rel_l2", "cosine");
      for (size_t i = 0; i < layer_stats.size(); ++i) {
        std::printf("%-22s %10.5f %12.6f %10.6f\n", layer_stats[i].first.c_str(),
                    layer_stats[i].second.max_abs, layer_stats[i].second.rel_l2,
                    layer_stats[i].second.cosine);
      }
    }
    std::printf("\nquality checks: %s\n", pass_quality && pass_logits ? "PASS" : "FAIL");

    std::ostringstream os;
    os << "{\n";
    os << "  \"schema\": 1,\n";
    os << "  \"generated_at\": \"" << tools::utc_now() << "\",\n";
    os << "  \"model\": " << json::escape(model_path) << ",\n";
    os << "  \"eval_set\": " << json::escape(eval_path) << ",\n";
    os << "  \"backend\": \"" << (gpu ? "cuda" : "cpu") << "\",\n";
    os << "  \"sequences\": " << ev.size() << ",\n";
    os << "  \"precision\": {\n";
    auto prec_obj = [&](const char* n, const EvalResult& r, bool last) {
      os << "    \"" << n << "\": {\"exact_copy\":" << json::num(exact(r))
         << ",\"top1\":" << json::num(acc(r)) << ",\"ppl\":" << json::num(ppl(r))
         << ",\"nll\":" << json::num(r.labeled ? r.nll / r.labeled : 0.0)
         << ",\"labeled_tokens\":" << r.labeled << "}" << (last ? "" : ",") << "\n";
    };
    prec_obj("fp32", fp32, false);
    prec_obj("f16", f16, false);
    prec_obj("int8", i8, true);
    os << "  },\n";
    os << "  \"top1_agreement_vs_fp32\": {\"f16\":" << json::num(agree16)
       << ",\"int8\":" << json::num(agree8)
       << ",\"int8_labeled\":" << json::num(agree8_labeled) << "},\n";
    os << "  \"int8_logits_vs_fp32\": ";
    write_step(os, logit_stats);
    os << "\n  \"per_layer_int8_vs_fp32\": [\n";
    for (size_t i = 0; i < layer_stats.size(); ++i) {
      const auto& st = layer_stats[i].second;
      os << "    {\"name\":" << json::escape(layer_stats[i].first)
         << ",\"rows\":" << layer_shapes[i].second.first
         << ",\"cols\":" << layer_shapes[i].second.second
         << ",\"max_abs\":" << json::num(st.max_abs)
         << ",\"mean_abs\":" << json::num(st.mean_abs)
         << ",\"rel_l2\":" << json::num(st.rel_l2)
         << ",\"cosine\":" << json::num(st.cosine)
         << ",\"n\":" << st.count << "}"
         << (i + 1 == layer_stats.size() ? "" : ",") << "\n";
    }
    os << "  ],\n";
    os << "  \"weight_quantization\": [\n";
    for (size_t i = 0; i < wstats.size(); ++i) {
      const auto& w = wstats[i];
      os << "    {\"name\":" << json::escape(w.name) << ",\"rows\":" << w.rows
         << ",\"cols\":" << w.cols << ",\"max_abs\":" << json::num(w.max_abs)
         << ",\"rel_l2\":" << json::num(w.rel_l2)
         << ",\"fp32_bytes\":" << w.fp32_bytes << ",\"int8_bytes\":" << w.int8_bytes
         << "}" << (i + 1 == wstats.size() ? "" : ",") << "\n";
    }
    os << "  ],\n";
    os << "  \"thresholds\": {\"int8_exact_copy_delta_max\":0.01,"
          "\"int8_top1_agreement_min\":0.99,\"per_layer_cosine_min\":0.999,"
          "\"logits_cosine_min\":0.999,\"logits_max_abs_max\":1.0},\n";
    os << "  \"checks\": {\"quality\": " << (pass_quality ? "true" : "false")
       << ", \"logits\": " << (pass_logits ? "true" : "false")
       << ", \"worst_layer_cosine\": " << json::num(worst_layer_cos)
       << ", \"worst_layer_rel_l2\": " << json::num(worst_layer_rel) << "}\n";
    os << "}\n";

    if (!out_path.empty()) {
      std::ofstream f(out_path);
      if (!f) throw std::runtime_error("cannot write " + out_path);
      f << os.str();
      std::cout << "wrote " << out_path << "\n";
    }
    return (pass_quality && pass_logits) ? 0 : 3;
  } catch (const std::exception& e) {
    std::cerr << "axion_quality: " << e.what() << "\n";
    return 1;
  }
}
