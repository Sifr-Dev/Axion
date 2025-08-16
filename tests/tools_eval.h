// Test helpers that reuse the tool eval format without pulling in main().
#pragma once

#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "axion/json.h"

namespace axion::test {

struct EvalSeq {
  std::vector<int32_t> tokens;
  std::vector<int32_t> labels;
};

inline std::vector<EvalSeq> load_eval(const std::string& path, int limit = -1) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open eval set: " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  json::Value root = json::parse(ss.str());
  std::vector<EvalSeq> out;
  for (const auto& s : root.at("sequences").as_arr()) {
    if (limit >= 0 && int(out.size()) >= limit) break;
    EvalSeq e;
    for (const auto& t : s.at("tokens").as_arr()) e.tokens.push_back(t.as_int());
    for (const auto& t : s.at("labels").as_arr()) e.labels.push_back(t.as_int());
    out.push_back(std::move(e));
  }
  return out;
}

inline int32_t argmax(const float* v, int n) {
  int best = 0;
  for (int i = 1; i < n; ++i)
    if (v[i] > v[best]) best = i;
  return best;
}

inline double log_softmax_at(const float* logits, int n, int idx) {
  float mx = logits[0];
  for (int i = 1; i < n; ++i) mx = std::max(mx, logits[i]);
  double sum = 0.0;
  for (int i = 0; i < n; ++i) sum += std::exp(double(logits[i] - mx));
  return double(logits[idx] - mx) - std::log(sum);
}

}  // namespace axion::test
