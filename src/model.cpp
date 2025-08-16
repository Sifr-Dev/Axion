#include "axion/model.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace axion {

const char* precision_name(Precision p) {
  switch (p) {
    case Precision::FP32: return "fp32";
    case Precision::F16: return "f16";
    case Precision::INT8: return "int8";
  }
  return "unknown";
}

Precision precision_from_string(const std::string& s) {
  if (s == "fp32") return Precision::FP32;
  if (s == "f16") return Precision::F16;
  if (s == "int8") return Precision::INT8;
  throw std::runtime_error("unknown precision: " + s);
}

size_t LinearW::bytes(Precision p) const {
  switch (p) {
    case Precision::FP32: return f32.size() * sizeof(float);
    case Precision::F16: return f16.data.size() * sizeof(uint16_t);
    case Precision::INT8: return i8.bytes();
  }
  return 0;
}

namespace {

struct TensorRef {
  std::string name;
  std::string dtype;
  int rows = 0;
  int cols = 0;
  uint64_t offset = 0;
  uint64_t nbytes = 0;
  uint64_t scales_offset = 0;
  uint64_t zeros_offset = 0;
};

std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open model: " + path);
  f.seekg(0, std::ios::end);
  std::streamoff n = f.tellg();
  f.seekg(0, std::ios::beg);
  if (n <= 0) throw std::runtime_error("empty model file: " + path);
  std::vector<uint8_t> buf(static_cast<size_t>(n));
  f.read(reinterpret_cast<char*>(buf.data()), n);
  if (!f) throw std::runtime_error("short read: " + path);
  return buf;
}

template <typename T>
T load_scalar(const std::vector<uint8_t>& b, size_t off) {
  if (off + sizeof(T) > b.size()) throw std::runtime_error("AXN1: truncated file");
  T v;
  std::memcpy(&v, b.data() + off, sizeof(T));
  return v;
}

const TensorRef* find_ref(const std::vector<TensorRef>& refs, const std::string& name) {
  for (const auto& r : refs) {
    if (r.name == name) return &r;
  }
  return nullptr;
}

std::vector<float> load_f32(const std::vector<uint8_t>& blob, uint64_t data_off,
                            const TensorRef& t) {
  const size_t n = static_cast<size_t>(t.rows) * t.cols;
  if (t.nbytes != n * sizeof(float)) {
    throw std::runtime_error("AXN1: bad f32 tensor size for " + t.name);
  }
  std::vector<float> out(n);
  if (data_off + t.offset + t.nbytes > blob.size()) {
    throw std::runtime_error("AXN1: tensor out of range: " + t.name);
  }
  std::memcpy(out.data(), blob.data() + data_off + t.offset, t.nbytes);
  return out;
}

Int8Matrix load_i8(const std::vector<uint8_t>& blob, uint64_t data_off,
                   const TensorRef& t) {
  Int8Matrix m;
  m.rows = t.rows;
  m.cols = t.cols;
  const size_t n = static_cast<size_t>(t.rows) * t.cols;
  if (t.nbytes != n) throw std::runtime_error("AXN1: bad i8 tensor size");
  m.q.resize(n);
  std::memcpy(m.q.data(), blob.data() + data_off + t.offset, n);
  m.scales.resize(t.rows);
  m.zeros.resize(t.rows);
  if (data_off + t.scales_offset + t.rows * sizeof(float) > blob.size() ||
      data_off + t.zeros_offset + t.rows * sizeof(int32_t) > blob.size()) {
    throw std::runtime_error("AXN1: quant params out of range: " + t.name);
  }
  std::memcpy(m.scales.data(), blob.data() + data_off + t.scales_offset,
              t.rows * sizeof(float));
  std::memcpy(m.zeros.data(), blob.data() + data_off + t.zeros_offset,
              t.rows * sizeof(int32_t));
  return m;
}

LinearW load_linear(const std::vector<uint8_t>& blob, uint64_t data_off,
                    const std::vector<TensorRef>& refs, const std::string& name) {
  const TensorRef* base = find_ref(refs, name);
  LinearW w;
  if (!base) throw std::runtime_error("AXN1: missing tensor " + name);
  w.rows = base->rows;
  w.cols = base->cols;
  if (base->dtype == "f32") {
    w.f32 = load_f32(blob, data_off, *base);
  } else if (base->dtype == "i8") {
    w.i8 = load_i8(blob, data_off, *base);
    w.has_i8 = true;
    std::vector<float> dq;
    w.i8.dequantize(dq);
    w.f32 = std::move(dq);
  } else {
    throw std::runtime_error("AXN1: unsupported dtype " + base->dtype);
  }
  const TensorRef* q = find_ref(refs, name + ".i8");
  if (q) {
    w.i8 = load_i8(blob, data_off, *q);
    w.has_i8 = true;
  }
  if (!w.has_i8) {
    w.i8 = Int8Matrix::quantize(w.f32.data(), w.rows, w.cols);
    w.has_i8 = true;
  }
  w.f16 = Fp16Matrix::from_fp32(w.f32.data(), w.rows, w.cols);
  w.has_f16 = true;
  return w;
}

}  // namespace

Model Model::load(const std::string& path) {
  std::vector<uint8_t> blob = read_file(path);
  if (blob.size() < 20 || std::memcmp(blob.data(), "AXN1", 4) != 0) {
    throw std::runtime_error("not an AXN1 file: " + path);
  }
  const uint32_t version = load_scalar<uint32_t>(blob, 4);
  if (version != 1) throw std::runtime_error("unsupported AXN1 version");
  const uint32_t hlen = load_scalar<uint32_t>(blob, 8);
  if (12ull + hlen + 8ull > blob.size()) throw std::runtime_error("AXN1: bad header length");

  const std::string header_json(reinterpret_cast<const char*>(blob.data() + 12), hlen);
  json::Value h = json::parse(header_json);
  const uint64_t data_off = load_scalar<uint64_t>(blob, 12ull + hlen);
  if (data_off > blob.size()) throw std::runtime_error("AXN1: data offset out of range");

  const json::Value& cfg = h.at("config");
  Model m;
  m.path = path;
  m.header = h;
  m.cfg.vocab = cfg.get_int("vocab");
  m.cfg.d_model = cfg.get_int("d_model");
  m.cfg.n_layers = cfg.get_int("n_layers");
  m.cfg.n_heads = cfg.get_int("n_heads");
  m.cfg.d_ff = cfg.get_int("d_ff");
  m.cfg.max_seq = cfg.get_int("max_seq");
  m.cfg.rms_eps = static_cast<float>(cfg.get_num("rms_eps", 1e-5));
  if (m.cfg.vocab <= 0 || m.cfg.d_model <= 0 || m.cfg.n_layers <= 0 ||
      m.cfg.n_heads <= 0 || m.cfg.d_ff <= 0 || m.cfg.max_seq <= 0) {
    throw std::runtime_error("AXN1: invalid config");
  }
  if (m.cfg.d_model % m.cfg.n_heads != 0) {
    throw std::runtime_error("AXN1: d_model not divisible by n_heads");
  }

  std::vector<TensorRef> refs;
  const json::Value& ts = h.at("tensors");
  for (const auto& t : ts.as_arr()) {
    TensorRef r;
    r.name = t.get_str("name");
    r.dtype = t.get_str("dtype");
    const auto& shape = t.at("shape").as_arr();
    if (shape.size() == 1) {  // 1-D norm weights are stored as [1, D]
      r.rows = 1;
      r.cols = static_cast<int>(shape[0].as_num());
    } else if (shape.size() == 2) {
      r.rows = static_cast<int>(shape[0].as_num());
      r.cols = static_cast<int>(shape[1].as_num());
    } else {
      throw std::runtime_error("AXN1: expected 1-D or 2-D tensor");
    }
    r.offset = static_cast<uint64_t>(t.at("offset").as_num());
    r.nbytes = static_cast<uint64_t>(t.at("nbytes").as_num());
    r.scales_offset = t.has("scales_offset")
                          ? static_cast<uint64_t>(t.at("scales_offset").as_num())
                          : 0;
    r.zeros_offset = t.has("zeros_offset")
                         ? static_cast<uint64_t>(t.at("zeros_offset").as_num())
                         : 0;
    refs.push_back(std::move(r));
  }

  auto load_vec = [&](const std::string& name, int rows, int cols) {
    const TensorRef* r = find_ref(refs, name);
    if (!r) throw std::runtime_error("AXN1: missing tensor " + name);
    if (r->rows != rows || r->cols != cols) {
      throw std::runtime_error("AXN1: shape mismatch for " + name);
    }
    return load_f32(blob, data_off, *r);
  };

  const int V = m.cfg.vocab, D = m.cfg.d_model, F = m.cfg.d_ff;
  m.tok_emb = load_vec("tok_emb", V, D);
  m.pos_emb = load_vec("pos_emb", m.cfg.max_seq, D);
  m.norm = load_vec("norm.weight", 1, D);
  m.head = load_linear(blob, data_off, refs, "head.weight");
  if (m.head.rows != V || m.head.cols != D) {
    throw std::runtime_error("AXN1: head shape mismatch");
  }
  m.layers.resize(static_cast<size_t>(m.cfg.n_layers));
  for (int i = 0; i < m.cfg.n_layers; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    LayerW& l = m.layers[static_cast<size_t>(i)];
    l.n1 = load_vec(p + "n1.weight", 1, D);
    l.n2 = load_vec(p + "n2.weight", 1, D);
    l.qkv = load_linear(blob, data_off, refs, p + "qkv.weight");
    l.proj = load_linear(blob, data_off, refs, p + "proj.weight");
    l.gate = load_linear(blob, data_off, refs, p + "gate.weight");
    l.up = load_linear(blob, data_off, refs, p + "up.weight");
    l.down = load_linear(blob, data_off, refs, p + "down.weight");
    if (l.qkv.rows != 3 * D || l.qkv.cols != D || l.proj.rows != D ||
        l.proj.cols != D || l.gate.rows != F || l.gate.cols != D ||
        l.up.rows != F || l.up.cols != D || l.down.rows != D ||
        l.down.cols != F) {
      throw std::runtime_error("AXN1: layer shape mismatch at " + p);
    }
  }
  return m;
}

size_t Model::weight_bytes(Precision p) const {
  size_t total = head.bytes(p);
  for (const auto& l : layers) {
    total += l.qkv.bytes(p) + l.proj.bytes(p) + l.gate.bytes(p) + l.up.bytes(p) +
             l.down.bytes(p);
  }
  return total;
}

std::vector<std::string> Model::matrix_names() const {
  std::vector<std::string> names;
  for (int i = 0; i < cfg.n_layers; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    for (const char* n : {"qkv.weight", "proj.weight", "gate.weight", "up.weight",
                          "down.weight"}) {
      names.push_back(p + n);
    }
  }
  names.push_back("head.weight");
  return names;
}

const LinearW* Model::matrix(const std::string& name) const {
  if (name == "head.weight") return &head;
  if (name.rfind("blk.", 0) != 0) return nullptr;
  const size_t dot = name.find('.', 4);
  if (dot == std::string::npos) return nullptr;
  const int idx = std::atoi(name.substr(4, dot - 4).c_str());
  if (idx < 0 || idx >= cfg.n_layers) return nullptr;
  const std::string field = name.substr(dot + 1);
  const LayerW& l = layers[static_cast<size_t>(idx)];
  if (field == "qkv.weight") return &l.qkv;
  if (field == "proj.weight") return &l.proj;
  if (field == "gate.weight") return &l.gate;
  if (field == "up.weight") return &l.up;
  if (field == "down.weight") return &l.down;
  return nullptr;
}

}  // namespace axion
