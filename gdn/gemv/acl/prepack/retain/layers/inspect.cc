// SPDX-License-Identifier: Apache-2.0
// Read the real base-class fields via pointers to protected members. The
// registered operator constructs MatMulPrimitiveHandler, never a derived shim.
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>
#include <omp.h>
#include "cpu/dnnl_helper.h"
#include "cpu/ArmBlockedReorder.h"

namespace {
struct Inspector : DNNLMatMulPrimitiveHandler {
  static void read(MatMulPrimitiveHandler& h, uint64_t* out) {
    const auto& md = h.*(&Inspector::b_target_mem_desc_);
    auto& weight = (h.*(&Inspector::memory_cache_)).at(DNNL_ARG_WEIGHTS);
    const auto k = h.*(&Inspector::b_k_size_);
    const auto n = h.*(&Inspector::b_n_size_);
    out[0] = reinterpret_cast<uintptr_t>(weight.get_data_handle());
    out[1] = md.get_size();
    out[2] = k;
    out[3] = n;
    out[4] = h.*(&Inspector::b_k_stride_);
    out[5] = h.*(&Inspector::b_n_stride_);
    out[6] = h.*(&Inspector::primitive_cache_size_);
    out[7] = omp_get_max_threads();
    out[8] = 0;
#ifdef VLLM_ARM_BLOCKED_REORDER_AVAILABLE
    using namespace vllm_arm_reorder::detail;
    const auto kind = layout(*md.get(), k, n);
    out[8] = kind == Layout::ba4b4a ? 1 : (kind == Layout::ba16a32b2a ? 2 : 0);
#endif
    out[9] = dnnl_version()->cpu_runtime == DNNL_RUNTIME_OMP;
  }
};
}

extern "C" __attribute__((visibility("default")))
int inspect_weight(MatMulPrimitiveHandler* h, uint64_t* out) noexcept {
  try {
    Inspector::read(*h, out);
    return 0;
  } catch (...) {
    return 1;
  }
}

extern "C" __attribute__((visibility("default")))
size_t held_bytes() noexcept {
#ifdef VLLM_ARM_PREFILL_SLOT_AVAILABLE
  return vllm_arm_prefill::Slot::live_bytes();
#else
  return 0;
#endif
}
