// Keep the original operator, deferred consumption and address/stride checks.
#include "../capture.cc"

namespace {
struct Ownership {
  std::array<AtenTensorHandle,6> supplied;
  AtenTensorHandle empty[2]{};  // before any descriptor, after all six
  uint64_t created[2]{}, destroyed[2]{};
  uint64_t released = 0, unexpected = 0;
};
thread_local Ownership* audit = nullptr;
}

extern "C" AOTITorchError __real_aoti_torch_new_uninitialized_tensor(AtenTensorHandle*);
extern "C" AOTITorchError __wrap_aoti_torch_new_uninitialized_tensor(AtenTensorHandle* out) {
  const auto rc = __real_aoti_torch_new_uninitialized_tensor(out);
  if (audit && rc == 0) {
    const auto n = active->report[2];
    const int slot = n != 0;
    if (!*out || (n != 0 && n != 6) || audit->empty[slot]) ++audit->unexpected;
    audit->empty[slot] = *out;
    ++audit->created[slot];
  }
  return rc;
}

extern "C" AOTITorchError __real_aoti_torch_delete_tensor_object(AtenTensorHandle);
extern "C" AOTITorchError __wrap_aoti_torch_delete_tensor_object(AtenTensorHandle h) {
  if (audit) {
    bool found = false;
    for (int i = 0; i < 2; ++i) {
      if (h && audit->empty[i] == h) {
        audit->empty[i] = nullptr;  // the allocator may reuse this address immediately
        ++audit->destroyed[i];
        found = true;
      }
    }
    for (auto& p : audit->supplied) {
      if (h && p == h) {
        p = nullptr;
        ++audit->released;
        found = true;
      }
    }
    if (!found) ++audit->unexpected;
  }
  return __real_aoti_torch_delete_tensor_object(h);
}

extern "C" __attribute__((visibility("default")))
int owner_update(AtenTensorHandle* h, void** addresses, Ring ring,
                 uint64_t* counts, uint64_t* report, uint64_t* events) {
  Ownership o{};
  for (size_t i = 0; i < o.supplied.size(); ++i) o.supplied[i] = h[i];
  audit = &o;
  const int rc = capture_update(h, addresses, ring, counts, report);
  audit = nullptr;
  events[0] = o.created[0];
  events[1] = o.destroyed[0];
  events[2] = o.created[1];
  events[3] = o.destroyed[1];
  events[4] = o.released;
  events[5] = o.unexpected;
  return rc;
}
