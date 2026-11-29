// axion_parity: CPU-vs-CUDA logits and token agreement. When the binary was
// built without AXION_CUDA (or no device is visible) it reports NOT VERIFIED
// with the exact reason and exits 0, so it is safe in GPU-less CI.
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "axion/backend.h"
#include "axion/engine.h"
#include "axion/model.h"
#include "common.h"

using namespace axion;

namespace {

struct Run {
  std::vector<float> logits;
  std::vector<int32_t> tokens;
  int T = 0;
};

Run run_once(const Model& model, Precision p, bool gpu,
             const std::vector<int32_t>& prompt, int gen) {
  auto backend = make_backend(p, gpu);
  Engine eng(model, std::move(backend));
  const int V = model.cfg.vocab;
  Run r;
  r.T = static_cast<int>(prompt.size());
  r.logits.resize(static_cast<size_t>(r.T) * V);
  eng.reset();
  eng.forward(prompt.data(), r.T, r.logits.data());
  for (int t = 0; t < r.T; ++t) {
    r.tokens.push_back(tools::argmax(r.logits.data() + static_cast<size_t>(t) * V, V));
  }
  const int eos = model.header.has("tokens")
                      ? model.header.at("tokens").get_int("eos", 32)
                      : 32;
  eng.reset();
  r.tokens = eng.generate(prompt, gen, eos);
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    tools::Args a = tools::parse_args(argc, argv);
    if (!a.has("model")) {
      std::cerr << "usage: axion_parity --model PATH [--prompt \"31 1 2\"] "
                   "[--gen 8] [--out bench/parity.json]\n";
      return 2;
    }
    Model model = Model::load(a.get("model"));
    const std::string out_path = a.get("out", "");
    std::vector<int32_t> prompt = tools::parse_tokens(a.get("prompt", ""));
    if (prompt.empty()) {
      prompt = {31, 4, 7, 1, 9, 2, 30, 4, 7, 1, 9, 2};  // BOS prefix SEP prefix
    }
    const int gen = a.get_int("gen", 8);

    std::ostringstream os;
    os << "{\"schema\":1,\"generated_at\":\"" << tools::utc_now() << "\",";
    os << "\"cuda_built\":" << (cuda_available() ? "true" : "false") << ",";

    if (!cuda_available()) {
      const std::string reason = cuda_unavailable_reason();
      std::cout << "GPU parity: NOT VERIFIED\n  reason: " << reason << "\n";
      os << "\"status\":\"not_verified\",\"reason\":" << json::escape(reason)
         << "\",\"results\":[]}\n";
      if (!out_path.empty()) {
        std::ofstream f(out_path);
        f << os.str();
      }
      return 0;
    }

    struct Tol {
      Precision p;
      double max_abs;
      double cosine;
    };
    const Tol tols[] = {{Precision::FP32, 1e-3, 0.99999},
                        {Precision::F16, 5e-2, 0.9999},
                        {Precision::INT8, 5e-2, 0.9999}};

    std::printf("prompt: ");
    for (int32_t t : prompt) std::printf("%d ", t);
    std::printf("| gen %d\n", gen);
    bool all_pass = true;
    bool first = true;
    os << "\"status\":\"verified\",\"results\":[";
    for (const auto& tol : tols) {
      Run cpu = run_once(model, tol.p, false, prompt, gen);
      Run gpu = run_once(model, tol.p, true, prompt, gen);
      const StepStats st =
          compare(cpu.logits.data(), gpu.logits.data(),
                  std::min(cpu.logits.size(), gpu.logits.size()));
      bool tok_ok = cpu.tokens == gpu.tokens;
      const bool pass = st.max_abs <= tol.max_abs && st.cosine >= tol.cosine && tok_ok;
      all_pass = all_pass && pass;
      std::printf("%-5s max_abs %.3g  rel_l2 %.3g  cosine %.7f  tokens %s  %s\n",
                  precision_name(tol.p), st.max_abs, st.rel_l2, st.cosine,
                  tok_ok ? "match" : "DIFFER", pass ? "PASS" : "FAIL");
      os << (first ? "" : ",") << "{\"precision\":\"" << precision_name(tol.p)
         << "\",\"max_abs\":" << json::num(st.max_abs)
         << ",\"rel_l2\":" << json::num(st.rel_l2)
         << ",\"cosine\":" << json::num(st.cosine)
         << ",\"tokens_match\":" << (tok_ok ? "true" : "false")
         << ",\"tolerance_max_abs\":" << json::num(tol.max_abs)
         << ",\"pass\":" << (pass ? "true" : "false") << "}";
      first = false;
    }
    os << "]}\n";
    std::printf("parity: %s\n", all_pass ? "PASS" : "FAIL");
    if (!out_path.empty()) {
      std::ofstream f(out_path);
      f << os.str();
      std::cout << "wrote " << out_path << "\n";
    }
    return all_pass ? 0 : 3;
  } catch (const std::exception& e) {
    std::cerr << "axion_parity: " << e.what() << "\n";
    return 1;
  }
}
