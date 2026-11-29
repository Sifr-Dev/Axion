// axion_run: run the model end-to-end and print greedy tokens.
#include <iostream>
#include <string>
#include <vector>

#include "axion/engine.h"
#include "axion/model.h"
#include "common.h"

using namespace axion;

int main(int argc, char** argv) {
  try {
    tools::Args a = tools::parse_args(argc, argv);
    if (!a.has("model")) {
      std::cerr << "usage: axion_run --model PATH [--backend cpu|cuda] "
                   "[--precision fp32|f16|int8] --prompt \"1 2 3\" "
                   "[--max-new N] [--stop TOKEN] [--json]\n";
      return 2;
    }
    const std::string path = a.get("model");
    const bool gpu = a.get("backend", "cpu") == "cuda";
    const Precision prec = precision_from_string(a.get("precision", "fp32"));

    Model model = Model::load(path);
    auto backend = make_backend(prec, gpu);
    Engine engine(model, std::move(backend));

    std::vector<int32_t> prompt = tools::parse_tokens(a.get("prompt", ""));
    const int bos = model.header.has("tokens")
                        ? model.header.at("tokens").get_int("bos", 31)
                        : 31;
    if (prompt.empty()) prompt.push_back(bos);
    const int stop = a.get_int("stop", model.header.has("tokens")
                                          ? model.header.at("tokens").get_int("eos", 32)
                                          : 32);
    const int max_new = a.get_int("max-new", 16);
    if (static_cast<int>(prompt.size()) > model.cfg.max_seq) {
      throw std::runtime_error("prompt longer than max_seq");
    }

    engine.reset();
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> out = engine.generate(prompt, max_new, stop);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();

    auto join = [](const std::vector<int32_t>& v) {
      std::string s;
      for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += " ";
        s += std::to_string(v[i]);
      }
      return s;
    };

    if (a.has("json")) {
      std::cout << "{\"backend\":\"" << engine.backend().device_info()
                << "\",\"precision\":\"" << precision_name(prec)
                << "\",\"prompt\":[" << join(prompt) << "],\"generated\":["
                << join(out) << "],\"latency_ms\":" << json::num(ms)
                << ",\"tokens_per_s\":"
                << json::num(out.empty() ? 0.0
                                         : out.size() * 1000.0 / ms)
                << "}\n";
    } else {
      std::cout << "backend:    " << engine.backend().device_info() << "\n";
      std::cout << "precision:  " << precision_name(prec) << "\n";
      std::cout << "prompt:     " << join(prompt) << "\n";
      std::cout << "generated:  " << join(out) << "\n";
      std::printf("latency:    %.2f ms (%.1f tok/s)\n", ms,
                  out.empty() ? 0.0 : out.size() * 1000.0 / ms);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "axion_run: " << e.what() << "\n";
    return 1;
  }
}
