// SPDX-License-Identifier: Apache-2.0
// CPU-only layout conversion for the two observed dense BF16 weight formats.
#pragma once

#if defined(VLLM_ARM_BF16_BLOCKED_REORDER) && VLLM_ARM_BF16_BLOCKED_REORDER == 1 && \
    defined(VLLM_USE_ACL) && defined(__aarch64__) && defined(__ARM_NEON) &&       \
    defined(_OPENMP)

#include <arm_neon.h>
#include <omp.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "common/memory_desc.hpp"
#include "oneapi/dnnl/dnnl.hpp"

#define VLLM_ARM_BLOCKED_REORDER_AVAILABLE 1

namespace vllm_arm_reorder {
namespace detail {
enum class Layout { other, ba4b4a, ba16a32b2a };

// Only inspect the blocking union after establishing the descriptor kind.
inline Layout layout(const dnnl_memory_desc& md, dnnl_dim_t k, dnnl_dim_t n) {
  if (md.ndims != 2 || md.format_kind != dnnl_blocked ||
      md.data_type != dnnl_bf16 || md.dims[0] != k || md.dims[1] != n ||
      md.padded_dims[0] != k || md.padded_dims[1] != n ||
      md.padded_offsets[0] != 0 || md.padded_offsets[1] != 0 ||
      md.offset0 != 0 || md.extra.flags != 0 || md.extra.dst_size != 0) {
    return Layout::other;
  }
  const auto& b = md.format_desc.blocking;
  if (b.inner_nblks == 2 && b.strides[0] == 16 && b.strides[1] == 4 * k &&
      b.inner_blks[0] == 4 && b.inner_blks[1] == 4 &&
      b.inner_idxs[0] == 1 && b.inner_idxs[1] == 0) {
    return Layout::ba4b4a;
  }
  if (b.inner_nblks == 3 && b.strides[0] == 1024 && b.strides[1] == 32 * k &&
      b.inner_blks[0] == 16 && b.inner_blks[1] == 32 && b.inner_blks[2] == 2 &&
      b.inner_idxs[0] == 0 && b.inner_idxs[1] == 1 && b.inner_idxs[2] == 0) {
    return Layout::ba16a32b2a;
  }
  return Layout::other;
}

// Treat the opaque allocation as bytes. One NEON lane holds two unchanged
// BF16 bit patterns, including NaN payloads. Offsets are in BF16 elements.
inline uint32x4_t load(const std::byte* base, size_t index) {
  uint32x4_t pairs;
  std::memcpy(&pairs, base + 2 * index, sizeof(pairs));
  return pairs;
}

inline void store(std::byte* base, size_t index, uint32x4_t pairs) {
  std::memcpy(base + 2 * index, &pairs, sizeof(pairs));
}

template <bool ToDecode>
inline void convert(const std::byte* __restrict src, std::byte* __restrict dst,
                    size_t k, size_t n) {
  for (size_t col = 0; col < n; col += 32) {
    for (size_t row = 0; row < k; row += 32) {
      const size_t base = col * k;
      // Eight 4-column strips per 32x32 tile. Each step inside a strip
      // converts a 4x4 block into two 4x2 halves, or joins them back.
      for (size_t j = 0; j < 32; j += 4) {
        const size_t strip = base + j * k + row * 4;
        const size_t block = base + row * 32 + j * 2;
        for (size_t i = 0; i < 32; i += 4) {
          const size_t a = strip + i * 4;
          const size_t b = block + i * 32;
          if constexpr (ToDecode) {
            const auto lo = load(src, a);
            const auto hi = load(src, a + 8);
            store(dst, b, vuzp1q_u32(lo, hi));
            store(dst, b + 64, vuzp2q_u32(lo, hi));
          } else {
            const auto lo = load(src, b);
            const auto hi = load(src, b + 64);
            store(dst, a, vzip1q_u32(lo, hi));
            store(dst, a + 8, vzip2q_u32(lo, hi));
          }
        }
      }
    }
  }
}
}  // namespace detail

inline bool try_reorder(const dnnl::memory::desc& src_md,
                        const dnnl::memory::desc& dst_md,
                        const void* src, void* dst) {
  using detail::Layout;
  if (!src || !dst || omp_get_level() != 0 || omp_get_max_threads() != 1 ||
      dnnl_version()->cpu_runtime != DNNL_RUNTIME_OMP) {
    return false;
  }
  const auto* s = src_md.get(true);
  const auto* d = dst_md.get(true);
  if (!s || !d || s->ndims != 2) return false;
  const auto k = s->dims[0], n = s->dims[1];
  if (!((k == 2560 && n == 18432) || (k == 9216 && n == 2560))) return false;
  const Layout from = detail::layout(*s, k, n), to = detail::layout(*d, k, n);
  const bool forward = from == Layout::ba4b4a && to == Layout::ba16a32b2a;
  const bool reverse = from == Layout::ba16a32b2a && to == Layout::ba4b4a;
  if (!forward && !reverse) return false;
  const size_t bytes = size_t(k) * n * 2;
  const auto a = reinterpret_cast<uintptr_t>(src);
  const auto b = reinterpret_cast<uintptr_t>(dst);
  if (src_md.get_size() != bytes || dst_md.get_size() != bytes ||
      (a < b ? b - a : a - b) < bytes) {
    return false;
  }
  const auto* in = static_cast<const std::byte*>(src);
  auto* out = static_cast<std::byte*>(dst);
  if (forward)
    detail::convert<true>(in, out, k, n);
  else
    detail::convert<false>(in, out, k, n);
  return true;
}
}  // namespace vllm_arm_reorder
#endif
