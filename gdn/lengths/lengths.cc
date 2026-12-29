// SPDX-License-Identifier: Apache-2.0
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>

#include <cstdint>
#include <cstring>
#include <limits>

namespace {

// Never coerce, copy or silently byteswap a caller's buffer.
PyArrayObject* vector_arg(PyObject* arg, bool index = false) {
    if (!PyArray_CheckExact(arg)) return nullptr;
    auto* a = reinterpret_cast<PyArrayObject*>(arg);
    if (PyArray_NDIM(a) != 1 || !PyArray_ISCARRAY_RO(a) || !PyArray_ISNOTSWAPPED(a))
        return nullptr;
    if (PyArray_TYPE(a) == NPY_INT32 || (index && PyArray_TYPE(a) == NPY_INTP))
        return a;
    return nullptr;
}

bool overlaps(PyArrayObject* a, PyArrayObject* b) {
    const auto x = reinterpret_cast<std::uintptr_t>(PyArray_DATA(a));
    const auto y = reinterpret_cast<std::uintptr_t>(PyArray_DATA(b));
    // Subtract the smaller address so that the end of a buffer cannot wrap.
    return x <= y ? y - x < static_cast<std::uintptr_t>(PyArray_NBYTES(a))
                  : x - y < static_cast<std::uintptr_t>(PyArray_NBYTES(b));
}

template <typename Index>
bool gather(const npy_int32* counts, npy_intp capacity, const Index* indices,
            const npy_int32* scheduled, npy_intp n, npy_int32* computed,
            npy_int32* upper) {
    for (npy_intp i = 0; i < n; ++i) {
        const npy_intp row = indices[i];
        if (row < 0 || row >= capacity) return false;
        const npy_int32 prior = counts[row];
        const npy_int32 tokens = scheduled[i];
        if (prior < 0 || tokens <= 0 ||
            prior > std::numeric_limits<npy_int32>::max() - tokens)
            return false;
        computed[i] = prior;
        upper[i] = prior + tokens;
    }
    return true;
}

PyObject* pack(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 6) {
        PyErr_SetString(PyExc_TypeError, "pack expects six positional arguments");
        return nullptr;
    }
    auto* counts = vector_arg(args[0]);
    auto* indices = vector_arg(args[1], true);
    auto* scheduled = vector_arg(args[2]);
    auto* live = vector_arg(args[3]);
    if (!counts || !indices || !scheduled || !live || !PyArray_ISWRITEABLE(live) ||
        !PyLong_CheckExact(args[4]) || !PyLong_CheckExact(args[5]))
        Py_RETURN_NONE;

    npy_intp n = PyLong_AsSsize_t(args[4]);
    if (PyErr_Occurred()) {
        PyErr_Clear();  // A Python int outside Py_ssize_t is ineligible.
        Py_RETURN_NONE;
    }
    npy_intp padded = PyLong_AsSsize_t(args[5]);
    if (PyErr_Occurred()) {
        PyErr_Clear();
        Py_RETURN_NONE;
    }
    if (n <= 0 || n > padded || padded > PyArray_SIZE(live) ||
        n != PyArray_SIZE(indices) || n != PyArray_SIZE(scheduled) ||
        overlaps(live, counts) || overlaps(live, indices) || overlaps(live, scheduled))
        Py_RETURN_NONE;

    auto* computed = reinterpret_cast<PyArrayObject*>(PyArray_SimpleNew(1, &n, NPY_INT32));
    if (!computed) return nullptr;
    auto* upper = reinterpret_cast<PyArrayObject*>(PyArray_SimpleNew(1, &padded, NPY_INT32));
    if (!upper) {
        Py_DECREF(computed);
        return nullptr;
    }
    const auto* pool = static_cast<const npy_int32*>(PyArray_DATA(counts));
    const auto* steps = static_cast<const npy_int32*>(PyArray_DATA(scheduled));
    auto* before = static_cast<npy_int32*>(PyArray_DATA(computed));
    auto* after = static_cast<npy_int32*>(PyArray_DATA(upper));
    const void* rows = PyArray_DATA(indices);
    const npy_intp capacity = PyArray_SIZE(counts);
    const bool ok = PyArray_TYPE(indices) == NPY_INTP
        ? gather(pool, capacity, static_cast<const npy_intp*>(rows), steps, n, before, after)
        : gather(pool, capacity, static_cast<const npy_int32*>(rows), steps, n, before, after);
    if (!ok) {
        Py_DECREF(computed);
        Py_DECREF(upper);
        Py_RETURN_NONE;
    }
    std::memset(after + n, 0, (padded - n) * sizeof(*after));
    PyObject* result = PyTuple_New(2);
    if (!result) {
        Py_DECREF(computed);
        Py_DECREF(upper);
        return nullptr;
    }
    PyTuple_SET_ITEM(result, 0, reinterpret_cast<PyObject*>(computed));
    PyTuple_SET_ITEM(result, 1, reinterpret_cast<PyObject*>(upper));
    // Commit only after all rows and allocations have succeeded. FIA owns the
    // later live-buffer tail reset. Both returned arrays survive that reset.
    std::memcpy(PyArray_DATA(live), after, n * sizeof(*after));
    return result;
}

PyMethodDef methods[] = {
    {"pack", reinterpret_cast<PyCFunction>(pack), METH_FASTCALL,
     "Return independent gathered counts and padded lengths, or None for fallback."},
    {nullptr, nullptr, 0, nullptr}
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_gdn_lengths", nullptr, -1, methods,
    nullptr, nullptr, nullptr, nullptr
};

}  // namespace

PyMODINIT_FUNC PyInit__gdn_lengths() {
    import_array();
    return PyModule_Create(&module);
}
