// Small shared helpers for the Axion command-line tools (no dependencies).
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "axion/json.h"

namespace axion::tools {

struct Args {
  std::map<std::string, std::string> kv;
  std::vector<std::string> positional;

  bool has(const std::string& k) const { return kv.count(k) != 0; }
  std::string get(const std::string& k, const std::string& dflt = "") const {
    auto it = kv.find(k);
    return it == kv.end() ? dflt : it->second;
  }
  int get_int(const std::string& k, int dflt) const {
    return has(k) ? std::stoi(kv.at(k)) : dflt;
  }
  double get_double(const std::string& k, double dflt) const {
    return has(k) ? std::stod(kv.at(k)) : dflt;
  }
};

inline Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    if (s.rfind("--", 0) == 0) {
      std::string key = s.substr(2);
      if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
        a.kv[key] = argv[++i];
      } else {
        a.kv[key] = "1";
      }
    } else {
      a.positional.push_back(s);
    }
  }
  return a;
}

inline std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::string cur;
  std::stringstream ss(s);
  while (std::getline(ss, cur, sep)) {
    if (!cur.empty()) out.push_back(cur);
  }
  return out;
}

inline std::vector<int32_t> parse_tokens(const std::string& s) {
  std::vector<int32_t> out;
  std::string norm;
  for (char c : s) norm.push_back((c == ',' || c == '[' || c == ']') ? ' ' : c);
  std::stringstream ss(norm);
  long v;
  while (ss >> v) out.push_back(static_cast<int32_t>(v));
  return out;
}

struct EvalSeq {
  std::vector<int32_t> tokens;
  std::vector<int32_t> labels;
};

inline std::vector<EvalSeq> load_eval(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open eval set: " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  json::Value root = json::parse(ss.str());
  std::vector<EvalSeq> out;
  for (const auto& s : root.at("sequences").as_arr()) {
    EvalSeq e;
    for (const auto& t : s.at("tokens").as_arr()) e.tokens.push_back(t.as_int());
    for (const auto& t : s.at("labels").as_arr()) e.labels.push_back(t.as_int());
    if (e.tokens.size() != e.labels.size()) {
      throw std::runtime_error("eval set: tokens/labels length mismatch");
    }
    out.push_back(std::move(e));
  }
  return out;
}

inline int32_t argmax(const float* v, int n) {
  int best = 0;
  for (int i = 1; i < n; ++i) {
    if (v[i] > v[best]) best = i;
  }
  return best;
}

inline double log_softmax_at(const float* logits, int n, int idx) {
  float mx = logits[0];
  for (int i = 1; i < n; ++i) mx = std::max(mx, logits[i]);
  double sum = 0.0;
  for (int i = 0; i < n; ++i) sum += std::exp(static_cast<double>(logits[i] - mx));
  return static_cast<double>(logits[idx] - mx) - std::log(sum);
}

inline std::string cpu_model_name() {
  std::ifstream f("/proc/cpuinfo");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("model name", 0) == 0) {
      const size_t c = line.find(':');
      if (c != std::string::npos) {
        std::string s = line.substr(c + 1);
        while (!s.empty() && s.front() == ' ') s.erase(s.begin());
        return s;
      }
    }
  }
  return "unknown";
}

inline std::string utc_now() {
  const auto t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
  std::tm tm{};
  gmtime_r(&t, &tm);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
  return buf;
}

class Timer {
 public:
  void start() { t0_ = std::chrono::steady_clock::now(); }
  double ms() const {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0_)
        .count();
  }

 private:
  std::chrono::steady_clock::time_point t0_{};
};

inline double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const double idx = (p / 100.0) * (static_cast<double>(v.size()) - 1);
  const size_t lo = static_cast<size_t>(idx);
  const size_t hi = std::min(lo + 1, v.size() - 1);
  const double frac = idx - static_cast<double>(lo);
  return v[lo] * (1.0 - frac) + v[hi] * frac;
}

}  // namespace axion::tools
