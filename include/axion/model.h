// Model description, weight storage and the AXN1 loader.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "axion/json.h"
#include "axion/quant.h"

namespace axion {

enum class Precision { FP32 = 0, F16 = 1, INT8 = 2 };
const char* precision_name(Precision p);
Precision precision_from_string(const std::string& s);

struct Config {
  int vocab = 0;
  int d_model = 0;
  int n_layers = 0;
  int n_heads = 0;
  int d_ff = 0;
  int max_seq = 0;
  float rms_eps = 1e-5f;
};

// One weight matrix of a linear layer, kept in every precision the engine can
// run. f32 is always present (reference path); i8/f16 are built at load time
// when the file carries them, otherwise quantized on the fly.
struct LinearW {
  int rows = 0;  // N
  int cols = 0;  // K
  std::vector<float> f32;
  Int8Matrix i8;
  Fp16Matrix f16;
  bool has_i8 = false;
  bool has_f16 = false;

  size_t bytes(Precision p) const;
};

struct LayerW {
  std::vector<float> n1, n2;  // RMSNorm weights
  LinearW qkv, proj, gate, up, down;
};

struct Model {
  Config cfg;
  std::vector<float> tok_emb;  // [vocab, d_model]
  std::vector<float> pos_emb;  // [max_seq, d_model]
  std::vector<float> norm;     // final RMSNorm weight
  std::vector<LayerW> layers;
  LinearW head;                // lm_head [vocab, d_model]

  json::Value header;  // full AXN1 header (config, tokens, meta)
  std::string path;

  // Load an AXN1 file. Throws std::runtime_error on malformed input.
  static Model load(const std::string& path);

  // Total bytes of all linear weights in a given precision.
  size_t weight_bytes(Precision p) const;

  // Names of all quantizable matrices (for the quality report).
  std::vector<std::string> matrix_names() const;
  const LinearW* matrix(const std::string& name) const;
};

}  // namespace axion
