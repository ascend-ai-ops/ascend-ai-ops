// Decode the actual vLLM-Ascend launch vector using the same release layout,
// conversion helpers and constexpr positions as the timed CPU path.
#include "../launcher.cc"

namespace gdn {
py::tuple unpack(py::args values) {
  ArgLayout layout(LaunchSpec{}, types, std::size(types));
  if (layout.inputCount != values.size() || layout.args.size() != 12 ||
      layout.total > 128)
    throw py::value_error("unexpected GDN parameter layout");
  std::array<char, 128> packet{};
  py::tuple out(12);
  size_t i = 0;
  for (const auto &slot : layout.args) {
    char *dst = packet.data() + slot.offset;
    if (!convertArgument(values[slot.input].ptr(), slot.kind, dst))
      throw py::error_already_set();
    auto read = [&](auto v) {
      if (sizeof(v) != slot.size)
        throw py::value_error("GDN argument width changed");
      std::memcpy(&v, dst, sizeof(v));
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
  return out;
}
} // namespace gdn

PYBIND11_MODULE(_gdn_packet, m) {
  m.def("unpack", &gdn::unpack);
}
