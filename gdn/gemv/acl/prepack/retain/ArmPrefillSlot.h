// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstddef>
#include <optional>
#include "oneapi/dnnl/dnnl.hpp"

namespace vllm_arm_prefill {
// An immutable prepack belongs to exactly one handler. Share only the quota,
// never the memory or a marker keyed by a caller's (possibly reused) pointer.
class Slot {
 public:
  Slot() = default;
  Slot(const Slot&) = delete;
  Slot& operator=(const Slot&) = delete;
  ~Slot() { clear(); }

  static size_t live_bytes() { return used_.load(std::memory_order_relaxed); }

  // Called only during a BA4b4a -> BA16a32b2a transition. The same handler
  // cannot be invoked concurrently, as for vLLM's mutable memory_cache_.
  void keep(const dnnl::memory& weights, size_t bytes) {
    if (!armed_ || saved_ || !bytes || bytes > limit_) return;
    // oneDNN memory copies share the owning handle. If admission fails, the
    // temporary copy disappears before the caller performs the usual reorder.
    saved_.emplace(weights);
    auto used = live_bytes();
    while (used <= limit_ - bytes) {
      if (used_.compare_exchange_weak(used, used + bytes,
                                      std::memory_order_relaxed)) {
        bytes_ = bytes;
        return;
      }
    }
    saved_.reset();
  }

  bool restore(dnnl::memory& active, const dnnl::memory::desc& expected) {
    if (!saved_ || saved_->get_desc() != expected) return false;
    active = *saved_;
    clear();
    return true;
  }

  void clear() {
    saved_.reset();
    if (bytes_ != 0) used_.fetch_sub(bytes_, std::memory_order_relaxed);
    bytes_ = 0;
    armed_ = false;
  }

  void arm(bool enabled) { armed_ = enabled; }

 private:
  static constexpr size_t limit_ = size_t{135} << 20;
  inline static std::atomic<size_t> used_{0};
  std::optional<dnnl::memory> saved_;
  size_t bytes_ = 0;
  bool armed_ = false;
};
}  // namespace vllm_arm_prefill
