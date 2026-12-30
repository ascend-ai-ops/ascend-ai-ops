// Separate, unwrapped build. Keep FLA's actual metadata, holders and enqueue path.
// ACL objects are opaque tokens only; no descriptor observer or kernel is called.
#include <array>
#include <cstdint>
#include <ctime>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
#include "src/stable_causal_conv1d_common.cpp"
#include "src/stable_causal_conv1d_update.cpp"

namespace {
using namespace fla_npu_stable::stable;
thread_local std::vector<std::function<int()>> pending;

aclTensor* make_token(const int64_t*, uint64_t, int32_t, const int64_t*, int64_t,
                      int32_t, const int64_t*, uint64_t, void* base) {
  return static_cast<aclTensor*>(base);  // never dereferenced or freed
}
int drop_token(aclTensor*) { return 0; }
int zero_work(aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*,
              aclTensor*, aclTensor*, aclIntArray*, aclIntArray*, aclIntArray*, aclIntArray*,
              const char*, int64_t, int64_t, int64_t, int64_t, int64_t, aclTensor*,
              uint64_t* size, aclOpExecutor** exec) {
  *size = 0;
  *exec = nullptr;
  return 0;
}
int unexpected_inline(void*, uint64_t, aclOpExecutor*, void*) { return 1; }

Tensor fresh(AtenTensorHandle borrowed) {
  AtenTensorHandle h = nullptr;
  TORCH_ERROR_CODE_CHECK(aoti_torch_new_tensor_handle(borrowed, &h));
  return Tensor(h);
}
int64_t cpu_ns() {
  timespec ts{};
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts)) throw std::runtime_error("thread clock");
  return int64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}
}

namespace fla_npu_stable {
Runtime& Runtime::instance() { static Runtime rt; return rt; }
void* Runtime::symbol(const std::string& s) {
  if (s == "aclCreateTensor") return reinterpret_cast<void*>(&make_token);
  if (s == "aclDestroyTensor") return reinterpret_cast<void*>(&drop_token);
  if (s == "aclnnCausalConv1dGetWorkspaceSize") return reinterpret_cast<void*>(&zero_work);
  if (s == "aclnnCausalConv1d") return reinterpret_cast<void*>(&unexpected_inline);
  throw std::runtime_error("unexpected runtime symbol " + s);
}
std::string Runtime::recent_error_message() { return "timed launcher"; }
bool Runtime::enqueue_enabled() { return true; }
void Runtime::enqueue(const std::string&, const std::function<int()>& call) {
  pending.push_back(call);
}
}

extern "C" __attribute__((visibility("default")))
int64_t owner_clock(AtenTensorHandle* h, size_t n) {
  try {
    std::vector<std::array<Tensor,6>> inputs;
    inputs.reserve(n);
    pending.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      inputs.push_back({fresh(h[0]), fresh(h[1]), fresh(h[2]), fresh(h[3]), fresh(h[4]), fresh(h[5])});
    }
    const auto none = std::nullopt;
    const auto start = cpu_ns();
    for (const auto& a : inputs) {
      run_npu_causal_conv1d_update(a[0],a[2],a[1],none,1,a[4],none,a[3],1,0,none,none,none,a[5],0);
    }
    const auto elapsed = cpu_ns() - start;
    const bool ok = pending.size() == n;
    pending.clear();  // release queued owners after the clock, without submitting
    return ok ? elapsed : -1;
  } catch (const std::exception& e) {
    pending.clear();
    std::fprintf(stderr, "owner clock: %s\n", e.what());
    return -1;
  }
}
