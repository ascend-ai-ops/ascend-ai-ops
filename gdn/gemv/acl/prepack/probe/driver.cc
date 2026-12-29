// Same BF16 C ABI as ../driver.cc, shared by both probe choices.
// The row-count adapter is the only change to the execution path.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "cpu/dnnl_helper.h"

#if !defined(__aarch64__) || !defined(VLLM_USE_ACL)
#error This adapter requires the AArch64 vLLM ACL path.
#endif

namespace {
thread_local char failure[1024];

template <class T, class Fn>
T guarded(T error, Fn fn) noexcept {
  failure[0] = '\0';
  try {
    return fn();
  } catch (const std::exception& e) {
    std::snprintf(failure, sizeof(failure), "%s", e.what());
  } catch (...) {
    std::snprintf(failure, sizeof(failure), "unknown native exception");
  }
  return error;
}

// The base class owns the packed memory. Observe its actual descriptor after
// execute(), since ACL may require a different format for M=1 than for M=128.
class Handler final : public MatMulPrimitiveHandler {
 public:
  using MatMulPrimitiveHandler::MatMulPrimitiveHandler;

  void run(const uint16_t* x, uint16_t* y, int m) {
    if (m != 1 && m != 64) throw std::invalid_argument("expected 1 or 64 rows");
    if (!x || !y || x == y) throw std::invalid_argument("invalid BF16 buffers");
    ExecArgs args{};
    args.a_m_size = m;
    args.a_m_stride = b_k_size_;
    args.use_bias = false;
    args.bias_type = get_dnnl_type<void>();
    args.bias_ptr = nullptr;
    args.a_ptr = x;
    args.c_ptr = y;
    execute(args);
  }

  size_t bytes() const { return b_target_mem_desc_.get_size(); }

  bool is_nd() const {
    const dnnl::memory::desc original({b_k_size_, b_n_size_}, b_type_,
                                      {1, b_k_size_});
    return b_target_mem_desc_ == original;
  }

  const void* storage() {
    return memory_cache_.at(DNNL_ARG_WEIGHTS).get_data_handle();
  }
};

Handler& checked(void* h) {
  if (!h) throw std::invalid_argument("null handler");
  return *static_cast<Handler*>(h);
}
}  // namespace

#define API extern "C" __attribute__((visibility("default")))

API void* prepack_create(const uint16_t* w, int n, int k) noexcept {
  return guarded<void*>(nullptr, [&] {
    if (!w || !((n == 18432 && k == 2560) || (n == 2560 && k == 9216)))
      throw std::invalid_argument("expected a GateUp or Down BF16 weight");
    const auto* version = dnnl_version();
    if (!version || !version->hash || std::strcmp(version->hash, ONEDNN_REV))
      throw std::runtime_error("unexpected oneDNN revision");

    // dnnl_kernels.cpp:create_onednn_mm_handler receives weight.t(). Both
    // projections are below the 64000-column ACL FP32-output exception.
    MatMulPrimitiveHandler::Args args{};
    args.primitive_cache_size = 32;
    args.b_k_size = k;
    args.b_k_stride = 1;
    args.b_n_size = n;
    args.b_n_stride = k;
    args.b_ptr = const_cast<uint16_t*>(w);
    args.ab_type = args.c_type = dnnl::memory::data_type::bf16;
    return new Handler(args);
  });
}

API int prepack_rows(void* h, const uint16_t* x, uint16_t* y, int m) noexcept {
  return guarded(-1, [&] {
    checked(h).run(x, y, m);
    return 0;
  });
}

API int prepack_run(void* h, const uint16_t* x, uint16_t* y) noexcept {
  return prepack_rows(h, x, y, 1);
}

API size_t prepack_bytes(void* h) noexcept {
  return guarded<size_t>(0, [&] { return checked(h).bytes(); });
}

API int prepack_is_nd(void* h) noexcept {
  return guarded(-1, [&] { return static_cast<int>(checked(h).is_nd()); });
}

API const void* prepack_storage(void* h) noexcept {
  return guarded<const void*>(nullptr, [&] { return checked(h).storage(); });
}

API void prepack_destroy(void* h) noexcept { delete static_cast<Handler*>(h); }
API const char* prepack_error() noexcept { return failure; }
