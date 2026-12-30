# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Opt-in GDN adapter. Install as vllm_ascend.ops.tilelang.gdn_a2_norm."""

import ctypes
import os
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import torch


# delivery/evidence/*/delivery.json, manifest.generated.*.vector.sha256
_SOURCES = {
    64: "a126e32652acdafccc7783916a20303157ae8c65c613aeca32e7492e07bdf20d",
    1: "2096b5b0ea4404e946c7ef5a32d3ce8b7ae9a54002bdc6fc19a458bb8369a934",
}


class _Binding(NamedTuple):
    owner: int
    pid: int
    norm: object
    weight: torch.Tensor
    address: int
    device: torch.device
    kernels: dict
    current_stream: object
    get_format: object


def disable(layer):
    """Call outside execution, with all previous launches drained."""
    layer._gdn_a2_norm = None


def _configuration(layer):
    norm = layer.norm
    return (
        layer.tp_size == 1 and layer.gqa_interleaved_layout is False
        and layer.num_k_heads == 16 and layer.num_v_heads == 32
        and layer.head_k_dim == layer.head_v_dim == 128
        and type(norm.eps) is float and norm.eps == 1e-6 and norm.bias is None and norm.group_size is None
        and norm.norm_before_gate is True and norm.activation in ("silu", "swish")
    )


def _install(layer, device, kernels, current_stream, get_format=None):
    weight = layer.norm.weight
    if not (_configuration(layer) and weight.shape == (128,) and weight.device == device
            and weight.dtype == torch.bfloat16 and weight.is_contiguous() and weight.data_ptr()
            and kernels.keys() == _SOURCES.keys() and all(callable(k) for k in kernels.values())
            and callable(current_stream)):
        raise ValueError("incompatible GDN layer, weight or kernel pair")
    layer._gdn_a2_norm = _Binding(id(layer), os.getpid(), layer.norm, weight, weight.data_ptr(),
                                  device, dict(kernels), current_stream, get_format)


def prepare_replay(layer, kernels, *, current_stream):
    """Explicit CPU-only injection. A callback receives four tensor views and a stream token."""
    disable(layer)
    _install(layer, torch.device("cpu"), kernels, current_stream)


def _npu_stream(device):
    npu = torch.npu
    if (not npu.is_initialized() or device.index != npu.current_device()
            or npu.is_current_stream_capturing() is not False
            or (torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1)):
        return None
    stream = npu.current_stream(device)
    return (stream.npu_stream or None) if stream.device == device else None


def _load(path):
    # Resolve each "call" on its own handle, never through the global symbol table.
    lib = ctypes.CDLL(str(path), mode=os.RTLD_LOCAL | os.RTLD_NOW)
    call = lib.call
    call.argtypes = [ctypes.c_void_p] * 5
    call.restype = None

    def launch(x, z, weight, out, stream):
        call(x.data_ptr(), z.data_ptr(), weight.data_ptr(), out.data_ptr(), stream)

    return launch


def prepare_a2(layer, images, *, build_hashes):
    """Pass {tokens: (source, local_library)} and the trusted source-to-library SHA-256 map."""
    disable(layer)
    import torch_npu
    from vllm_ascend.ops.layernorm import AscendRMSNormGated

    device = layer.norm.weight.device
    if (type(layer.norm) is not AscendRMSNormGated or device.type != "npu"
            or not _configuration(layer) or _npu_stream(device) is None
            or torch.npu.get_device_name(device) != "Ascend910B2"):
        raise ValueError("expected a single Ascend910B2 worker outside graph capture")
    if images.keys() != _SOURCES.keys():
        raise ValueError("expected one prefill and one decode build")

    libraries = {}
    for n, source_hash in _SOURCES.items():
        source, library = images[n]
        path = Path(library).resolve(strict=True)
        if (not path.is_file() or sha256(Path(source).read_bytes()).hexdigest() != source_hash
                or sha256(path.read_bytes()).hexdigest() != build_hashes[source_hash]):
            raise ValueError(f"unexpected source or local build for T={n}")
        libraries[n] = path
    if libraries[1].samefile(libraries[64]) or build_hashes[_SOURCES[1]] == build_hashes[_SOURCES[64]]:
        raise ValueError("the two call symbols require distinct builds")
    kernels = {n: _load(path) for n, path in libraries.items()}
    _install(layer, device, kernels, lambda: _npu_stream(device), torch_npu.get_npu_format)


def _span(t, state):
    # Distinct Storage objects may wrap overlapping byte ranges, e.g. frombuffer.
    storage = t.untyped_storage()
    base = storage.data_ptr()
    end = base + storage.nbytes()
    ptr = t.data_ptr()
    if (not base or ptr != base + 2 * t.storage_offset() or ptr % 2
            or ptr + 2 * t.numel() > end):
        raise ValueError("unknown storage range")
    if state.get_format is not None and (ptr % 32 or int(state.get_format(t)) not in (0, 2)):
        raise ValueError("expected aligned, plain NPU storage")
    return base, end


def _views(state, x, z, out):
    weight = state.weight
    n = x.shape[0]
    if (n not in state.kernels or x.shape != (n, 32, 128) or x.shape != z.shape or x.shape != out.shape
            or weight.shape != (128,) or weight.data_ptr() != state.address
            or z.stride()[1:] != (128, 1) or (n == 64 and z.stride(0) != 12288)):
        return None
    for t in (x, z, weight, out):
        if (type(t) not in (torch.Tensor, torch.nn.Parameter) or t.layout != torch.strided
                or t.device != state.device or t.dtype != torch.bfloat16 or t.is_neg() or t.is_conj()):
            return None
    if not all(t.is_contiguous() for t in (x, weight, out)):
        return None
    # The gate already starts at the live Z address. Include only the gaps between tokens.
    gate = z.as_strided(((n - 1) * 96 + 32, 128), (128, 1), z.storage_offset())
    if gate.data_ptr() != z.data_ptr():
        return None
    lo, hi = _span(out, state)
    for src in (x, gate, weight):
        begin, end = _span(src, state)
        if lo < end and begin < hi:
            return None
    return x.view(n * 32, 128), gate, weight, out.view(n * 32, 128)


def try_gdn_a2_norm(layer, x, z, out):
    """False permits the original forward_oot. No fallback after entering a kernel."""
    state = getattr(layer, "_gdn_a2_norm", None)
    if not isinstance(state, _Binding) or torch.is_grad_enabled():
        return False
    try:
        if (state.pid != os.getpid() or state.owner != id(layer) or state.norm is not layer.norm
                or state.weight is not layer.norm.weight or not _configuration(layer)):
            return False
        args = _views(state, x, z, out)
        if args is None:
            return False
        kernel = state.kernels[x.shape[0]]
        stream = state.current_stream()
        if stream is None:
            return False
    except (AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError):
        return False
    kernel(*args, stream)
    return True
