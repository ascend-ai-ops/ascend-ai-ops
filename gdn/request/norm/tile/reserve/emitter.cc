// SPDX-License-Identifier: MIT
// A small adapter for the host emitter. The input consists of the pinned
// TIR maps and parameter list. Code generation itself is from codegen.inc.
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

struct Var {
  std::string name_hint, scope;
  const Var* operator->() const { return this; }
  bool operator<(const Var& other) const { return name_hint < other.name_hint; }
};
std::string GetPtrStorageScope(const Var& v) { return v.scope; }
struct IntImmNode { int64_t value; };
struct PrimExpr {
  IntImmNode immediate;
  template<class T> const T* as() const { return &immediate; }
};
template<class K, class V> using Map = std::map<K, V>;
struct PrimFunc {
  Map<Var, PrimExpr> sizes;
  bool selected = false;
  const PrimFunc* operator->() const { return this; }
  bool HasNonzeroAttr(const std::string& name) const {
    return name == "tl.gdn_norm_16x128_ub" && selected;
  }
  template<class T> std::optional<T> GetAttr(const std::string& name) const {
    if (name != "size_map") return std::nullopt;
    return sizes;
  }
};
constexpr const char *cv_1_1 = "cv_1_1";
#define ICHECK(e) if (e) {} else std::cerr
struct CodeGenTileLangAscend {
  std::string platform_, cv_ratio_;
  bool enable_exception_dump_ = false;
  std::vector<std::string> para_;
  Map<Var, PrimExpr> address_map_;
  std::ostringstream stream;
  int BeginScope() { return 1; }
  void EndScope(int) {}
  void PrintIndent() { stream << "  "; }
  void PreFunctionBody(const PrimFunc& f);
};
#include "codegen.inc"

int main() {
  CodeGenTileLangAscend cg;
  PrimFunc f;
  if (!(std::cin >> f.selected >> cg.platform_ >> cg.cv_ratio_)) return 1;
  for (int i = 0; i < 12; ++i) {
    std::string item;
    if (!(std::cin >> item)) return 2;
    cg.para_.push_back(item);
  }
  Var v;
  int64_t offset, bytes;
  while (std::cin >> v.name_hint >> v.scope >> offset >> bytes) {
    if (!cg.address_map_.emplace(v, PrimExpr{{offset}}).second) return 3;
    f.sizes.emplace(v, PrimExpr{{bytes}});
  }
  if (!std::cin.eof() || cg.address_map_.size() != 14) return 4;
  cg.PreFunctionBody(f);
  std::cout << cg.stream.str();
}
