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

// Local CPython monitoring callbacks for CPU-only diagnostics.
// Keep code objects alive, and allocate no per-event Python timestamps.
class FrontClock {
  struct Site {
    py::object code;
    int line; // PY_START=0. Use source lines or signed CALL offsets per probe.
    int64_t ns = 0;
  };
  std::vector<Site> sites;
  py::object disable;
  size_t next = 0;

public:
  explicit FrontClock(py::object disabled) : disable(std::move(disabled)) {}
  void add(py::object code, int line) {
    sites.push_back({std::move(code), line});
  }
  py::object mark(py::handle code, int line) {
    // Warmup disables unrelated line events at their own bytecode offsets.
    // A selected event out of order must fail, never silently reuse a stamp.
    for (size_t i = 0; i < sites.size(); ++i) {
      auto &s = sites[i];
      if (s.code.ptr() != code.ptr() || s.line != line)
        continue;
      if (i == 0 && next == sites.size())
        next = 0;
      if (i != next)
        throw py::value_error("unexpected frontend event order");
      s.ns = thread_ns();
      ++next;
      return py::none();
    }
    return disable;
  }
  py::tuple read() const {
    if (next != sites.size())
      throw py::value_error("incomplete frontend handoff");
    py::tuple result(next);
    for (size_t i = 0; i < next; ++i)
      result[i] = sites[i].ns;
    return result;
  }
};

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
  pybind11::class_<gdn::FrontClock>(m, "FrontClock")
      .def(pybind11::init<pybind11::object>())
      .def("add", &gdn::FrontClock::add)
      .def("entry", [](gdn::FrontClock &clock, pybind11::handle code, int) {
        return clock.mark(code, 0);
      })
      .def("line", &gdn::FrontClock::mark)
      .def("call", [](gdn::FrontClock &clock, pybind11::handle code, int offset,
                      pybind11::handle, pybind11::handle) {
        return clock.mark(code, offset);
      })
      .def("c_return", [](gdn::FrontClock &clock, pybind11::handle code, int offset,
                          pybind11::handle, pybind11::handle) {
        // A disabled CALL can still report its first C_RETURN. Ignore its
        // marker result here: only CALL can disable that bytecode location.
        clock.mark(code, -offset);
      })
      .def("hit", [](gdn::FrontClock &clock, pybind11::handle code, int,
                     pybind11::handle result) {
        if (result.is_none())
          throw pybind11::value_error("expected a warm kernel hit");
        clock.mark(code, -1);
      })
      .def("handoff", [](gdn::FrontClock &clock, pybind11::handle code, int,
                         pybind11::handle result) {
        // A hit returns (kernel, values). Only the metadata stub returns None.
        if (!clock.mark(code, result.is_none() ? -2 : -1).is_none())
          throw pybind11::value_error("unexpected JIT return");
      })
      .def("read", &gdn::FrontClock::read);
  m.def("unpack", &gdn::unpack<false>);
  m.def("timed_unpack", &gdn::unpack<true>);
}
