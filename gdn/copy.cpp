// Exercise both upstream function bodies. Only the AscendC calls are mocked.
// The descriptor model covers normal (32-byte UB slot) DMA, not pipe timing.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

using Bytes = std::vector<uint8_t>;
using bfloat16_t = uint16_t;
struct half {};
struct int4b_t { explicit int4b_t(int) {} };
constexpr unsigned BYTE_PER_C0 = 32;
namespace Catlass { constexpr unsigned BYTE_PER_FRACTAL = 512; }
#define CATLASS_DEVICE

void require(bool value) {
  if (!value) throw std::runtime_error("GM->UB replay mismatch or invalid transfer");
}

template<class T> struct Tensor {
  Bytes &data;
  size_t start = 0;
  Tensor operator[](size_t n) const {
    if constexpr (std::is_same_v<T, int4b_t>) {
      require(n % 2 == 0);
      return {data, start + n / 2};
    }
    return {data, start + n * sizeof(T)};
  }
};
template<class T> using LocalTensor = Tensor<T>;
template<class T> using GlobalTensor = Tensor<T>;
enum class HardEvent { MTE2_V, MTE3_V, V_MTE2 };
template<HardEvent> void SetFlag(int) {}
template<HardEvent> void WaitFlag(int) {}

namespace AscendC {
using Trace = std::vector<std::array<uint32_t, 4>>;
Trace trace;
struct DataCopyExtParams {
  uint32_t count, len, src, dst;
  DataCopyExtParams(uint32_t c, uint32_t n, uint32_t s, uint32_t d, uint32_t)
      : count(c), len(n), src(s), dst(d) {}
};
template<class T> struct DataCopyPadExtParams {
  DataCopyPadExtParams(bool pad, int left, int right, T) {
    // Test cases only require whole slots or Duplicate, never dummy bytes.
    require(!pad && !left && !right);
  }
};
template<class T> void Duplicate(Tensor<T> dst, T pad, size_t n) {
  require(pad == 0 && dst.start + n * sizeof(T) <= dst.data.size());
  std::fill_n(dst.data.begin() + dst.start, n * sizeof(T), 0);
}
template<class T> void DataCopyPad(Tensor<T> dst, Tensor<T> src,
                                   DataCopyExtParams p, DataCopyPadExtParams<T>) {
  require(p.count && p.count <= 4095 && p.len && p.len <= 2097151);
  trace.push_back({p.count, p.len, p.src, p.dst});
  for (uint32_t i = 0; i < p.count; ++i) {
    require(src.start + p.len <= src.data.size() && dst.start + p.len <= dst.data.size());
    std::memcpy(dst.data.data() + dst.start, src.data.data() + src.start, p.len);
    src.start += p.len + p.src;
    dst.start += ((p.len + 31) / 32 + p.dst) * 32;
  }
}
} // namespace AscendC

namespace before {
#include "before.inc"
}
namespace after {
#include "after.inc"
}

void print_trace(const AscendC::Trace &calls) {
  std::cout << R"({"calls":)" << calls.size() << R"(,"descriptors":[)";
  bool first = true;
  for (auto [count, len, src, dst] : calls) {
    if (!first) std::cout << ',';
    first = false;
    std::cout << R"({"blockCount":)" << count << R"(,"blockLen":)" << len
              << R"(,"srcStride":)" << src << R"(,"dstStride":)" << dst << '}';
  }
  std::cout << "]}";
}

float from_bf16(const Bytes &input, size_t i) {
  uint16_t word;
  std::memcpy(&word, input.data() + 2 * i, 2);
  uint32_t bits = uint32_t(word) << 16;
  float value;
  std::memcpy(&value, &bits, 4);
  return value;
}

// Downstream CPU consumer for a and b. Compare both outputs before beta casting.
std::vector<float> gate(const Bytes &a, const Bytes &b) {
  std::vector<float> output;
  for (size_t i = 0; i < a.size() / 2; ++i) {
    float head = float(i % 32) / 32;
    float x = from_bf16(a, i) + head;
    float g = -std::exp(-head) * (x > 20 ? x : std::log1p(std::exp(x)));
    float beta = 1 / (1 + std::exp(-from_bf16(b, i)));
    require(std::isfinite(g) && std::isfinite(beta));
    output.push_back(g);
    output.push_back(beta);
  }
  return output;
}

template<unsigned M, unsigned N, class T = bfloat16_t>
void replay(const char *name, unsigned pitch, unsigned rows, unsigned cols, bool fold = false) {
  const size_t stride = before::EleNumToBytes<T>(pitch);
  const size_t slot = before::EleNumToBytes<T>(N);
  const size_t width = before::EleNumToBytes<T>(cols);
  require(slot % 32 == 0 && width % 32 == 0);
  AscendC::Trace baseline, patched;
  std::array<Bytes, 2> original, candidate;
  for (int input = 0; input < (fold ? 2 : 1); ++input) {
    Bytes gm(stride * M), reference(slot * M, 0);
    for (size_t i = 0; i < gm.size() / 2; ++i) {
      // Finite signed bf16 values, including both sides of the threshold.
      uint16_t bits = (i * 41 + input * 29) % 1536 + 0x3c00;
      if ((i + input) % 3 == 0) bits |= 0x8000;
      std::memcpy(gm.data() + 2 * i, &bits, 2);
    }
    for (unsigned r = 0; r < rows; ++r)
      std::memcpy(reference.data() + r * slot, gm.data() + r * stride, width);
    auto run = [&](auto copy, Bytes &ub, AscendC::Trace &log) {
      ub.assign(reference.size(), 0xA5);
      AscendC::trace.clear();
      copy({ub}, {gm}, pitch, rows, cols, T(0));
      require(ub == reference);
      log.insert(log.end(), AscendC::trace.begin(), AscendC::trace.end());
    };
    run(before::copy_gm_to_ub<T, N, M>, original[input], baseline);
    run(after::copy_gm_to_ub<T, N, M>, candidate[input], patched);
  }
  if (fold) {
    require(baseline == AscendC::Trace(2, {M, uint32_t(width), 0, 0}));
    require(patched == AscendC::Trace(2, {1, uint32_t(M * width), 0, 0}));
    auto expected = gate(original[0], original[1]);
    require(expected.size() == 2 * M * N && expected == gate(candidate[0], candidate[1]));
  } else {
    require(baseline == patched);
  }
  std::cout << R"({"name":")" << name << R"(","before":)";
  print_trace(baseline);
  std::cout << R"(,"after":)";
  print_trace(patched);
  std::cout << "}\n";
}

int main() {
  replay<32, 32>("gdn_bf16_a_b", 32, 32, 32, true);
  replay<32, 32>("strided", 40, 32, 32);
  replay<32, 32>("row_tail", 32, 31, 32);
  replay<32, 32>("column_tail", 32, 32, 16);
  replay<32, 32>("empty", 32, 0, 32);
  replay<1024, 32>("65536_bytes", 32, 1024, 32);
  replay<4096, 16>("split_4096", 16, 4096, 16);
  replay<32, 64, int4b_t>("packed_int4", 64, 32, 64);
}
