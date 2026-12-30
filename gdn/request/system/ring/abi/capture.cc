// Link the pinned stable ABI with a CPU stand-in at Runtime::symbol.
// CPU only. No vendor library or device is loaded. One call is in flight.
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <cstring>
#include "src/stable_causal_conv1d_common.cpp"
#include "src/stable_causal_conv1d_update.cpp"

namespace fla_npu_stable::stable {
struct aclTensor {
  std::vector<int64_t> sizes, strides;
  int64_t offset, elements;
  int32_t dtype;
  void* storage;
};
struct aclOpExecutor { aclTensor *x, *w, *pages, *query, *index, *y; };
}

namespace {
using namespace fla_npu_stable::stable;
using Ring = int (*)(uint16_t*, uint16_t*, uint16_t*, uint16_t*, int, int64_t, uint64_t*);
struct Observation {
  Ring ring;
  uint64_t *counts, *report;
  AtenTensorHandle output;
  std::function<int()> queued;
  aclOpExecutor args{};
  int live = 0;
  bool returned = false;
  void** addresses;
};
thread_local Observation* active = nullptr;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
aclTensor* make_desc(const int64_t* shape, uint64_t n, int32_t dtype, const int64_t* strides,
                     int64_t offset, int32_t, const int64_t* storage, uint64_t rank, void* base) {
  require(rank == 1 && base && offset >= 0 && *storage > 0, "unexpected ACL storage");
  ++active->live;
  ++active->report[2];
  return new aclTensor{{shape, shape+n}, {strides, strides+n}, offset, *storage, dtype, base};
}
int destroy_desc(aclTensor* t) {
  if (t) {
    --active->live;
    ++active->report[3];
    delete t;
  }
  return 0;
}
int workspace(aclTensor* x, aclTensor* w, aclTensor* b, aclTensor* history,
              aclTensor* q, aclTensor* idx, aclTensor* initial, aclTensor* accepted,
              aclIntArray* qc, aclIntArray* ic, aclIntArray* hc, aclIntArray* ac,
              const char* act, int64_t pad, int64_t null_id, int64_t mode,
              int64_t heads, int64_t max_len, aclTensor* y, uint64_t* size, aclOpExecutor** exec) {
  require(x && w && history && q && idx && y && !b && !initial && !accepted &&
          !qc && !ic && !hc && !ac && !std::strcmp("silu", act) &&
          pad == std::numeric_limits<int64_t>::min() && !null_id && mode == 1 &&
          !heads && max_len == 1, "unexpected UPDATE signature");
  active->args = {x,w,history,q,idx,y};
  *size = 0;
  *exec = &active->args;
  return 0;
}
template <class T>
T* address(aclTensor* t, size_t arg, int dtype, std::vector<int64_t> shape) {
  require(t->sizes == shape && t->dtype == dtype && t->strides.size() == shape.size() &&
          t->offset < t->elements, "invalid ACL descriptor");
  auto remaining = t->elements - t->offset - 1;
  for (size_t i = 0; i < shape.size(); ++i) {
    const auto stride = t->strides[i];
    require(stride > 0 && (shape[i]-1) <= remaining / stride, "view exceeds storage");
    remaining -= (shape[i]-1) * stride;
  }
  auto* ptr = static_cast<T*>(t->storage) + t->offset;
  require(ptr == active->addresses[arg], "lost or repeated storage offset");
  return ptr;
}
int invoke(void* work, uint64_t size, aclOpExecutor* e, void* stream) {
  require(!work && !size && !stream && active->returned && active->live == 6,
          "stale or prematurely consumed descriptors");
  auto* x = address<uint16_t>(e->x,0,27,{1,8192});
  auto* w = address<uint16_t>(e->w,1,27,{4,8192});
  auto* pages = address<uint16_t>(e->pages,2,27,{4,3,8192});
  auto* q = address<int32_t>(e->query,3,3,{2});
  auto* idx = address<int32_t>(e->index,4,3,{1});
  auto* y = address<uint16_t>(e->y,5,27,{1,8192});
  const auto& ps = e->pages->strides;
  require(e->pages->storage == active->addresses[6] && e->pages->offset == 32 &&
          ps == std::vector<int64_t>({1073184,8192,1}) && e->pages->elements == 4*ps[0]+64 &&
          e->x->strides[1] == 1 && (e->x->strides[0] == 12288 || e->x->strides[0] == 8192) &&
          e->w->strides == std::vector<int64_t>({8192,1}) && e->y->strides[1] == 1 &&
          q[0] == 0 && q[1] == 1 && idx[0] == 3, "unexpected view or physical slot");
  active->report[4] = ps[0];
  active->report[5] = e->pages->offset;
  active->report[6] = e->pages->elements;
  ++active->report[7];
  return active->ring(x, w, pages, y, static_cast<int>(e->x->strides[0]), ps[0], active->counts);
}
} // namespace

namespace fla_npu_stable {
Runtime& Runtime::instance() { static Runtime rt; return rt; }
void* Runtime::symbol(const std::string& s) {
  if (s == "aclCreateTensor") return reinterpret_cast<void*>(&make_desc);
  if (s == "aclDestroyTensor") return reinterpret_cast<void*>(&destroy_desc);
  if (s == "aclnnCausalConv1dGetWorkspaceSize") return reinterpret_cast<void*>(&workspace);
  if (s == "aclnnCausalConv1d") return reinterpret_cast<void*>(&invoke);
  throw std::runtime_error("unexpected runtime symbol " + s);
}
std::string Runtime::recent_error_message() { return "CPU descriptor replay"; }
bool Runtime::enqueue_enabled() { return true; }
void Runtime::enqueue(const std::string&, const std::function<int()>& call) {
  require(!active->queued, "second launch");
  active->queued = call;
}
} // namespace fla_npu_stable

extern "C" AOTITorchError __real_aoti_torch_get_dim(AtenTensorHandle, int64_t*);
extern "C" AOTITorchError __wrap_aoti_torch_get_dim(AtenTensorHandle h, int64_t* rank) {
  if (active) {
    ++active->report[0];
    if (active->output == h) ++active->report[1];
  }
  return __real_aoti_torch_get_dim(h, rank);
}

// Each handle here is a NEW reference from the Python AOTI list API.
extern "C" __attribute__((visibility("default")))
int capture_update(AtenTensorHandle* handles, void** addresses, Ring ring,
                   uint64_t* counts, uint64_t* report) {
  Observation record{};
  active = &record;
  record.ring = ring;
  record.report = report;
  record.counts = counts;
  record.addresses = addresses;
  record.output = handles[5];
  int rc = 1;
  try {
    using T = torch::stable::Tensor;
    T x(handles[0]), w(handles[1]), pages(handles[2]), q(handles[3]), idx(handles[4]), y(handles[5]);
    const auto none = std::nullopt;
    auto result = run_npu_causal_conv1d_update(x,pages,w,none,1,idx,none,q,1,0,none,none,none,y,0);
    record.returned = true;
    require(result.get() == y.get() && record.live == 6 && record.queued, "output or ownership changed");
    rc = record.queued();
    record.queued = {};
    require(!record.live && rc == 0, "descriptor leak or failed UPDATE");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "stable ABI replay: %s\n", e.what());
    record.queued = {};
    rc = 1;
  }
  active = nullptr;
  return rc;
}
