// CPU-only bridge for the fixed 64 x 32 FP32 GDN gate. The Python fixture
// validates shapes and owns the loaded TileLang library for the whole run.
#include <Python.h>
#include <array>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <utility>
#include <vector>

#include "specialize.cc"
#include "launcher_args.h"

namespace triton::ascend {
#include "convert.inc"
} // namespace triton::ascend

namespace gdn {
namespace py = pybind11;
using namespace triton::ascend;
using Gate = int32_t (*)(float *, float *, float *, float *, float *, float *);
using Addresses = std::array<void *, 6>;

// Preserve the four constexpr positions in the input signature. ArgLayout
// omits them from the packed slots, including the gap before ROW_ITER.
constexpr TritonNpuArgTypeV1 types[] = {
    {TRITON_NPU_POINTER, -1}, {TRITON_NPU_POINTER, -1},
    {TRITON_NPU_POINTER, -1}, {TRITON_NPU_POINTER, -1},
    {TRITON_NPU_POINTER, -1}, {TRITON_NPU_POINTER, -1},
    {TRITON_NPU_I32, -1},     {TRITON_NPU_I32, -1},
    {TRITON_NPU_I32, -1},     {TRITON_NPU_F32, -1},
    {TRITON_NPU_F32, -1},     {TRITON_NPU_CONSTEXPR, -1},
    {TRITON_NPU_CONSTEXPR, -1}, {TRITON_NPU_CONSTEXPR, -1},
    {TRITON_NPU_I32, -1},       {TRITON_NPU_CONSTEXPR, -1}};

struct CheckedCase {
  py::tuple tensors; // Keep the buffers alive and require the registered owners.
  Addresses addresses;
};

py::cpp_function make_launcher(uintptr_t call_address, py::tuple cases) {
  if (!call_address || cases.empty())
    throw py::value_error("expected a TileLang entry point and GDN inputs");
  auto call = reinterpret_cast<Gate>(call_address);
  std::vector<CheckedCase> checked;
  for (auto item : cases) {
    if (!PyTuple_CheckExact(item.ptr()) || PyTuple_GET_SIZE(item.ptr()) != 6)
      throw py::value_error("each GDN case must contain six tensors");
    CheckedCase c{py::reinterpret_borrow<py::tuple>(item), {}};
    for (size_t i = 0; i < c.addresses.size(); ++i) {
      if (!pointerValue(c.tensors[i].ptr(), &c.addresses[i]))
        throw py::error_already_set();
      if (!c.addresses[i])
        throw py::value_error("null GDN buffer");
    }
    checked.push_back(std::move(c));
  }

  ArgLayout layout(LaunchSpec{}, types, std::size(types));
  using Packet = std::array<char, 128>;
  if (layout.total > Packet{}.size() || layout.args.size() != 12)
    throw py::value_error("unexpected Ascend argument layout");

  return py::cpp_function([call, layout, checked](py::args args) {
    constexpr size_t base = 9;
    if (args.size() != base + layout.inputCount ||
        args[0].cast<int>() != 8 || args[1].cast<int>() != 1 ||
        args[2].cast<int>() != 1 || !args[7].is_none() || !args[8].is_none() ||
        args[base + 11].ptr() != Py_False ||
        args[base + 12].cast<int>() != 32 || args[base + 13].cast<int>() != 8 ||
        args[base + 15].ptr() != Py_True)
      throw py::value_error("unexpected GDN grid, hooks or constexpr values");

    Packet packet;
    for (const auto &slot : layout.args) {
      if (!convertArgument(args[base + slot.input].ptr(), slot.kind,
                           packet.data() + slot.offset))
        throw py::error_already_set();
    }
    auto read = [&](size_t i, auto value) {
      const auto &slot = layout.args[i];
      if (slot.size != sizeof(value))
        throw py::value_error("unexpected GDN argument width");
      std::memcpy(&value, packet.data() + slot.offset, sizeof(value));
      return value;
    };
    if (read(6, int32_t{}) != 1 || read(7, int32_t{}) != 32 ||
        read(8, int32_t{}) != 64 || read(9, float{}) != 1.0f ||
        read(10, float{}) != 20.0f || read(11, int32_t{}) != 1)
      throw py::value_error("unexpected GDN scalar values");

    Addresses current{};
    for (size_t i = 0; i < current.size(); ++i)
      current[i] = read(i, static_cast<void *>(nullptr));
    for (const auto &c : checked) {
      if (current != c.addresses)
        continue;
      for (size_t i = 0; i < current.size(); ++i)
        if (args[base + i].ptr() != c.tensors[i].ptr())
          throw py::value_error("unexpected GDN tensor owner");
      auto ptr = [&](size_t i) { return static_cast<float *>(current[i]); };
      if (call(ptr(0), ptr(1), ptr(2), ptr(3), ptr(4), ptr(5)) != 0)
        throw std::runtime_error("TileLang CPU gate failed");
      return;
    }
    throw py::value_error("mixed or unregistered GDN buffer addresses");
  });
}
} // namespace gdn

PYBIND11_MODULE(_gdn_native, m) {
  init_native_specialize(m);
  m.def("make_launcher", &gdn::make_launcher, pybind11::arg("call_address"),
        pybind11::arg("cases"));
}
