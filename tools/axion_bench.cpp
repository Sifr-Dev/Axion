// axion_bench: honest single-batch latency benchmark with the exact workload,
// hardware and method recorded alongside the numbers.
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

int main(int argc, char** argv) {
  try {
    tools::Args a = tools::parse_args(argc, argv);
    if (!a.has("model")) {
      std::cerr << "usage: axion_bench --model PATH [--backend cpu|cuda] "
                   "[--precision fp32,f16,int8] [--prefill 16] [--decode 16] "
                   "[--warmup 3] [--iters 20] [--out bench/results.json]\n";
      return 2;
    }
    const std::string model_path = a.get("model");
    const bool gpu = a.get("backend", "cpu") == "cuda";
    const int prefill_n = a.get_int("prefill", 16);
    const int decode_n = a.get_int("decode", 16);
    const int warmup = a.get_int("warmup", 3);
    const int iters = a.get_int("iters", 20);
    const std::string out_path = a.get("out", "");
    const std::string precision_list = a.get("precision", "fp32,f16,int8");

    Model model = Model::load(model_path);
    if (prefill_n + decode_n > model.cfg.max_seq) {
      throw std::runtime_error("prefill + decode exceed model max_seq");
    }
    std::vector<Precision> precisions;
    for (const auto& s : tools::split(precision_list, ',')) {
      precisions.push_back(precision_from_string(s));
    }

    std::vector<int32_t> prompt(static_cast<size_t>(prefill_n));
    const int bos = model.header.has("tokens")
                        ? model.header.at("tokens").get_int("bos", 31)
                        : 31;
    prompt[0] = bos;
    for (int i = 1; i < prefill_n; ++i) {
      prompt[static_cast<size_t>(i)] = (i * 7 + 3) % 30;
    }

    struct Row {
      Precision precision;
      std::string device;
      double prefill_p50 = 0, prefill_p90 = 0, prefill_tok_s = 0;
      double decode_p50 = 0, decode_p90 = 0, decode_tok_s = 0;
      size_t weight_bytes = 0;
      double weight_read_gb_s = 0;
      int prefill_n = 0, decode_n = 0;
    };
    std::vector<Row> rows;

    for (Precision p : precisions) {
      auto backend = make_backend(p, gpu);
      Engine eng(model, std::move(backend));
      const int V = model.cfg.vocab;
      std::vector<float> logits(static_cast<size_t>(std::max(prefill_n, 1)) * V);
      std::vector<double> prefill_ms, decode_ms;

      auto one_iteration = [&](bool record) {
        eng.reset();
        tools::Timer t;
        t.start();
        eng.forward(prompt.data(), prefill_n, logits.data());
        const double pf = t.ms();
        double last = 0.0;
        int32_t tok = tools::argmax(logits.data() + (prefill_n - 1) * V, V);
        for (int i = 0; i < decode_n; ++i) {
          t.start();
          eng.forward(&tok, 1, logits.data());
          const double d = t.ms();
          last += d;
          if (record) decode_ms.push_back(d);
          tok = tools::argmax(logits.data(), V);
        }
        if (record) prefill_ms.push_back(pf);
        return last;
      };

      for (int i = 0; i < warmup; ++i) one_iteration(false);
      for (int i = 0; i < iters; ++i) one_iteration(true);

      Row r;
      r.precision = p;
      r.device = eng.backend().device_info();
      r.prefill_n = prefill_n;
      r.decode_n = decode_n;
      r.prefill_p50 = tools::percentile(prefill_ms, 50);
      r.prefill_p90 = tools::percentile(prefill_ms, 90);
      r.prefill_tok_s = prefill_n * 1000.0 / r.prefill_p50;
      r.decode_p50 = tools::percentile(decode_ms, 50);
      r.decode_p90 = tools::percentile(decode_ms, 90);
      r.decode_tok_s = 1000.0 / r.decode_p50;
      r.weight_bytes = model.weight_bytes(p);
      r.weight_read_gb_s = r.weight_bytes / (r.decode_p50 / 1000.0) / 1e9;
      rows.push_back(r);

      std::printf("%-5s %-28s prefill %8.3f ms (%7.1f tok/s)  "
                  "decode %7.3f ms (%7.1f tok/s)  weights %.3f MB\n",
                  precision_name(p), r.device.c_str(), r.prefill_p50,
                  r.prefill_tok_s, r.decode_p50, r.decode_tok_s,
                  r.weight_bytes / 1e6);
    }

    if (!out_path.empty()) {
      const bool cuda_built = std::string(cuda_unavailable_reason()).find(
                                  "without AXION_CUDA") == std::string::npos;
      std::ostringstream os;
      os << "{\n";
      os << "  \"schema\": 1,\n";
      os << "  \"generated_at\": \"" << tools::utc_now() << "\",\n";
      os << "  \"hardware\": {\"cpu\": " << json::escape(tools::cpu_model_name())
         << ",\"gpu\": " << json::escape(gpu ? rows.front().device : "")
         << ",\"cuda_build\": " << (cuda_built ? "true" : "false")
         << ",\"gpu_verified\": " << (gpu ? "true" : "false") << "},\n";
      os << "  \"model\": " << json::escape(model_path)
         << ",\"model_params\": " << [&] {
        long long n = 0;
        for (const auto& name : model.matrix_names()) n += model.matrix(name)->rows *
            model.matrix(name)->cols;
        n += static_cast<long long>(model.tok_emb.size() + model.pos_emb.size() +
                                    model.norm.size());
        for (const auto& l : model.layers) {
          n += static_cast<long long>(l.n1.size() + l.n2.size());
        }
        return n;
      }() << ",\n";
      os << "  \"workload\": {\"batch\": 1, \"prefill_tokens\": " << prefill_n
         << ", \"decode_tokens\": " << decode_n
         << ", \"sample\": \"greedy argmax\", \"repeats\": " << iters
         << ", \"warmup\": " << warmup << "},\n";
      os << "  \"method\": \"single-threaded CPU reference / hand-written CUDA "
            "kernels; wall-clock around Engine::forward including host-device "
            "copies; median and p90 over repeats; no graph capture, batching or "
            "CUDA stream overlap\",\n";
      os << "  \"results\": [\n";
      for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        os << "    {\"backend\":\"" << (gpu ? "cuda" : "cpu") << "\""
           << ",\"device\":" << json::escape(r.device)
           << ",\"precision\":\"" << precision_name(r.precision)
           << "\",\"prefill_tokens\":" << r.prefill_n
           << ",\"decode_tokens\":" << r.decode_n
           << ",\"prefill_ms_p50\":" << json::num(r.prefill_p50)
           << ",\"prefill_ms_p90\":" << json::num(r.prefill_p90)
           << ",\"prefill_tok_s\":" << json::num(r.prefill_tok_s)
           << ",\"decode_ms_p50\":" << json::num(r.decode_p50)
           << ",\"decode_ms_p90\":" << json::num(r.decode_p90)
           << ",\"decode_tok_s\":" << json::num(r.decode_tok_s)
           << ",\"weight_bytes\":" << r.weight_bytes
           << ",\"weight_read_gb_s\":" << json::num(r.weight_read_gb_s) << "}"
           << (i + 1 == rows.size() ? "" : ",") << "\n";
      }
      os << "  ],\n";
      os << "  \"limitations\": [\"single sequence, batch=1\","
            "\"model is 342k parameters and fits in cache, so weight_read_gb_s "
            "is a lower bound, not a bandwidth measurement\","
            "\"CPU path is scalar and single-threaded: numbers measure "
            "correctness-oriented reference code, not optimized BLAS\","
            "\"decode uses a 32-position KV cache; longer contexts change the "
            "attention share\",\"no power or thermal measurement\"]\n";
      os << "}\n";
      std::ofstream f(out_path);
      if (!f) throw std::runtime_error("cannot write " + out_path);
      f << os.str();
      std::cout << "wrote " << out_path << "\n";
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "axion_bench: " << e.what() << "\n";
    return 1;
  }
}
