// SPDX-License-Identifier: Apache-2.0
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>

#include <algorithm>
#include <limits>
#include <numeric>

namespace {

npy_intp dimension(PyObject* value) {
    if (!PyLong_CheckExact(value)) return -1;
    const auto size = PyLong_AsSsize_t(value);
    if (size == -1 && PyErr_Occurred()) PyErr_Clear();  // Out of range.
    return size;
}

PyObject* query_start_loc(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) {
        PyErr_SetString(PyExc_TypeError, "query_start_loc expects four positional arguments");
        return nullptr;
    }
    const npy_intp n = dimension(args[1]);
    const npy_intp padded = dimension(args[2]);
    const npy_intp capacity = dimension(args[3]);
    if (n <= 0 || padded < n || capacity < padded ||
        capacity > std::numeric_limits<npy_int32>::max() - 2 ||
        !PyArray_CheckExact(args[0]))
        Py_RETURN_NONE;

    auto* scheduled = reinterpret_cast<PyArrayObject*>(args[0]);
    if (PyArray_NDIM(scheduled) != 1 || PyArray_SIZE(scheduled) != n ||
        PyArray_TYPE(scheduled) != NPY_INT32 || !PyArray_ISCARRAY_RO(scheduled) ||
        !PyArray_ISNOTSWAPPED(scheduled))
        Py_RETURN_NONE;
    const auto* steps = static_cast<const npy_int32*>(PyArray_DATA(scheduled));
    for (npy_intp i = 0; i < n; ++i) {
        if (steps[i] != 1) Py_RETURN_NONE;
    }

    npy_intp size = capacity + 2;
    auto* result = reinterpret_cast<PyArrayObject*>(PyArray_SimpleNew(1, &size, NPY_INT32));
    if (!result) return nullptr;
    auto* offsets = static_cast<npy_int32*>(PyArray_DATA(result));
    // FIA extends the prefix only through the last graph row. The full H2D
    // copy includes the unused tail and its original, unpadded token count.
    std::iota(offsets, offsets + padded + 1, npy_int32{0});
    std::fill(offsets + padded + 1, offsets + size, static_cast<npy_int32>(n));
    return reinterpret_cast<PyObject*>(result);
}

PyMethodDef methods[] = {
    {"query_start_loc", reinterpret_cast<PyCFunction>(query_start_loc), METH_FASTCALL,
     "Build independent FULL-graph query offsets for one-token decode, or return None."},
    {nullptr, nullptr, 0, nullptr}
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_gdn_graph", nullptr, -1, methods,
    nullptr, nullptr, nullptr, nullptr
};

}  // namespace

PyMODINIT_FUNC PyInit__gdn_graph() {
    import_array();
    return PyModule_Create(&module);
}
