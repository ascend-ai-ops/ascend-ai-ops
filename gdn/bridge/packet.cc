// Decode the actual vLLM-Ascend launch vector using the same release layout,
// conversion helpers and constexpr positions as the timed CPU path.
#include "../launcher.cc"
#include <time.h>

namespace gdn {
static int64_t thread_ns() {
  timespec t{};
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t))
    throw std::runtime_error("thread clock unavailable");
  return int64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}

template <bool timed>
py::tuple unpack(py::args values) {
  int64_t start = 0;
  if constexpr (timed)
    start = thread_ns();
  ArgLayout layout(LaunchSpec{}, types, std::size(types));
  if (layout.inputCount != values.size() || layout.args.size() != 12 ||
      layout.total > 128)
    throw py::value_error("unexpected GDN parameter layout");
  std::array<char, 128> packet{};
  for (const auto &slot : layout.args) {
    char *dst = packet.data() + slot.offset;
    if (!convertArgument(values[slot.input].ptr(), slot.kind, dst))
      throw py::error_already_set();
  }
  // Stop before decoding the packet back into Python objects for ctypes.
  int64_t elapsed = 0;
  if constexpr (timed)
    elapsed = thread_ns() - start;
  py::tuple out(12);
  size_t i = 0;
  for (const auto &slot : layout.args) {
    auto read = [&](auto v) {
      if (sizeof(v) != slot.size)
        throw py::value_error("GDN argument width changed");
      std::memcpy(&v, packet.data() + slot.offset, sizeof(v));
      return py::cast(v);
    };
    if (i < 6)
      out[i] = read(uintptr_t{});
    else if (i == 9 || i == 10)
      out[i] = read(float{});
    else
      out[i] = read(int32_t{});
    ++i;
  }
  if constexpr (timed)
    return py::make_tuple(out, elapsed);
  return out;
}
} // namespace gdn

PYBIND11_MODULE(_gdn_packet, m) {
  m.def("unpack", &gdn::unpack<false>);
  m.def("timed_unpack", &gdn::unpack<true>);
}
