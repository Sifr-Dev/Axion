// Minimal JSON reader/writer. No external dependencies.
#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace axion::json {

struct Value;
using ValuePtr = std::shared_ptr<Value>;

struct Value {
  enum class Type { Null, Bool, Number, String, Array, Object } type = Type::Null;
  bool b = false;
  double num = 0.0;
  std::string str;
  std::vector<Value> arr;
  std::map<std::string, Value> obj;

  bool is_null() const { return type == Type::Null; }
  bool is_num() const { return type == Type::Number; }
  bool is_str() const { return type == Type::String; }
  bool is_arr() const { return type == Type::Array; }
  bool is_obj() const { return type == Type::Object; }

  double as_num() const {
    if (!is_num()) throw std::runtime_error("json: expected number");
    return num;
  }
  int as_int() const { return static_cast<int>(std::llround(as_num())); }
  int64_t as_i64() const { return static_cast<int64_t>(std::llround(as_num())); }
  const std::string& as_str() const {
    if (!is_str()) throw std::runtime_error("json: expected string");
    return str;
  }
  const std::vector<Value>& as_arr() const {
    if (!is_arr()) throw std::runtime_error("json: expected array");
    return arr;
  }
  const Value& at(const std::string& k) const {
    if (!is_obj()) throw std::runtime_error("json: expected object");
    auto it = obj.find(k);
    if (it == obj.end()) throw std::runtime_error("json: missing key '" + k + "'");
    return it->second;
  }
  const Value* find(const std::string& k) const {
    if (!is_obj()) return nullptr;
    auto it = obj.find(k);
    return it == obj.end() ? nullptr : &it->second;
  }
  bool has(const std::string& k) const { return find(k) != nullptr; }
  std::string get_str(const std::string& k, const std::string& dflt = "") const {
    const Value* v = find(k);
    return (v && v->is_str()) ? v->str : dflt;
  }
  double get_num(const std::string& k, double dflt = 0.0) const {
    const Value* v = find(k);
    return (v && v->is_num()) ? v->num : dflt;
  }
  int get_int(const std::string& k, int dflt = 0) const {
    const Value* v = find(k);
    return (v && v->is_num()) ? static_cast<int>(std::llround(v->num)) : dflt;
  }
  int64_t get_i64(const std::string& k, int64_t dflt = 0) const {
    const Value* v = find(k);
    return (v && v->is_num()) ? static_cast<int64_t>(std::llround(v->num)) : dflt;
  }
};

class Parser {
 public:
  explicit Parser(const char* p, size_t n) : p_(p), end_(p + n) {}

  Value parse() {
    skip_ws();
    Value v = parse_value();
    skip_ws();
    return v;
  }

 private:
  const char* p_;
  const char* end_;

  [[noreturn]] void fail(const char* msg) const {
    throw std::runtime_error(std::string("json parse error: ") + msg);
  }
  void skip_ws() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\r' || *p_ == '\t')) ++p_;
  }
  char peek() const {
    if (p_ >= end_) fail("unexpected end of input");
    return *p_;
  }
  void expect(char c) {
    if (peek() != c) fail("unexpected character");
    ++p_;
  }

  Value parse_value() {
    switch (peek()) {
      case '{': return parse_object();
      case '[': return parse_array();
      case '"': { Value v; v.type = Value::Type::String; v.str = parse_string(); return v; }
      case 't': case 'f': return parse_bool();
      case 'n': {
        if (end_ - p_ < 4) fail("bad literal");
        p_ += 4;
        Value v; v.type = Value::Type::Null; return v;
      }
      default: return parse_number();
    }
  }

  Value parse_bool() {
    Value v;
    v.type = Value::Type::Bool;
    if (*p_ == 't') {
      if (end_ - p_ < 4) fail("bad literal");
      p_ += 4; v.b = true;
    } else {
      if (end_ - p_ < 5) fail("bad literal");
      p_ += 5; v.b = false;
    }
    return v;
  }

  Value parse_number() {
    const char* start = p_;
    if (p_ < end_ && (*p_ == '-' || *p_ == '+')) ++p_;
    while (p_ < end_ && (std::isdigit(static_cast<unsigned char>(*p_)) || *p_ == '.' ||
                         *p_ == 'e' || *p_ == 'E' || *p_ == '-' || *p_ == '+')) ++p_;
    if (start == p_) fail("bad number");
    Value v;
    v.type = Value::Type::Number;
    v.num = std::strtod(std::string(start, p_).c_str(), nullptr);
    return v;
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (true) {
      if (p_ >= end_) fail("unterminated string");
      char c = *p_++;
      if (c == '"') break;
      if (c != '\\') { out.push_back(c); continue; }
      if (p_ >= end_) fail("bad escape");
      char e = *p_++;
      switch (e) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          if (end_ - p_ < 4) fail("bad \\u escape");
          unsigned cp = 0;
          for (int i = 0; i < 4; ++i) {
            char h = *p_++;
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= unsigned(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= unsigned(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= unsigned(h - 'A' + 10);
            else fail("bad hex");
          }
          // only ASCII needed by this project's files
          out.push_back(cp < 0x80 ? static_cast<char>(cp) : '?');
          break;
        }
        default: fail("unknown escape");
      }
    }
    return out;
  }

  Value parse_array() {
    expect('[');
    Value v;
    v.type = Value::Type::Array;
    skip_ws();
    if (peek() == ']') { ++p_; return v; }
    while (true) {
      skip_ws();
      v.arr.push_back(parse_value());
      skip_ws();
      char c = peek();
      if (c == ',') { ++p_; continue; }
      if (c == ']') { ++p_; break; }
      fail("expected ',' or ']'");
    }
    return v;
  }

  Value parse_object() {
    expect('{');
    Value v;
    v.type = Value::Type::Object;
    skip_ws();
    if (peek() == '}') { ++p_; return v; }
    while (true) {
      skip_ws();
      std::string key = parse_string();
      skip_ws();
      expect(':');
      skip_ws();
      v.obj[key] = parse_value();
      skip_ws();
      char c = peek();
      if (c == ',') { ++p_; continue; }
      if (c == '}') { ++p_; break; }
      fail("expected ',' or '}'");
    }
    return v;
  }
};

inline Value parse(const std::string& s) {
  Parser p(s.data(), s.size());
  return p.parse();
}

// ---------------------------------------------------------------- writing
inline std::string escape(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\t': o += "\\t"; break;
      case '\r': o += "\\r"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          o += buf;
        } else {
          o += c;
        }
    }
  }
  o += '"';
  return o;
}

inline std::string num(double v, int precision = 10) {
  if (!std::isfinite(v)) return "null";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.*g", precision, v);
  return buf;
}

}  // namespace axion::json
