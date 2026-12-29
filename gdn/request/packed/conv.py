"""CPU-only QKV view handoff, with a caller-owned one-slot BF16 history."""
import ctypes as ct
from pathlib import Path
import subprocess

import torch

HERE = Path(__file__).resolve().parent
CHANNELS = 8192
COUNTERS = ("x_live_read_bytes", "x_history_read_bytes", "x_tail_read_bytes",
            "paired_copies", "tail_copies", "output_elements", "state_written_elements",
            "z_read_elements", "tasks", "first_storage_element", "last_storage_element")


def build(tmp: Path):
    tmp.mkdir(parents=True, exist_ok=True)
    target = tmp / "packed_conv.so"
    subprocess.run(["g++", "-std=c++20", "-O2", "-fno-fast-math", "-ffp-contract=off",
                    "-fno-strict-aliasing", "-fPIC", "-shared", "-Wl,-z,defs",
                    HERE / "conv.cc", "-o", target], check=True)
    call = ct.CDLL(str(target.resolve())).conv
    call.restype = ct.c_int
    call.argtypes = ([ct.c_void_p] * 4 + [ct.c_int, ct.c_int, ct.c_void_p,
                                          ct.c_uint64, ct.c_uint64, ct.POINTER(ct.c_uint64)])

    def replay(qkv: torch.Tensor, weight: torch.Tensor, state: torch.Tensor):
        if any(t.device.type != "cpu" or t.layout != torch.strided or t.dtype != torch.bfloat16
               or t.requires_grad or t.is_neg() for t in (qkv, weight, state)):
            raise ValueError("expected CPU BF16 inference tensors")
        if (qkv.shape not in ((64, CHANNELS), (1, CHANNELS)) or qkv.stride(1) != 1
                or qkv.stride(0) not in (CHANNELS, 12288)
                or weight.shape != (4, CHANNELS) or not weight.is_contiguous()
                or state.shape != (1, 3, CHANNELS) or not state.is_contiguous()):
            raise ValueError("invalid QKV, weight or one-slot history layout")
        rows, stride = qkv.size(0), qkv.stride(0)
        span = (rows - 1) * stride + CHANNELS
        for t, length in ((qkv, span), (weight, weight.numel())):
            if (state.data_ptr() < t.data_ptr() + 2 * length
                    and t.data_ptr() < state.data_ptr() + state.nbytes):
                raise ValueError("history overlaps the projection or weights")
        storage = qkv.untyped_storage()
        shape = (64, rows, 128) if rows == 64 else (1, CHANNELS)
        out = torch.empty(shape, device="cpu", dtype=torch.bfloat16)
        counts = (ct.c_uint64 * len(COUNTERS))()
        if call(qkv.data_ptr(), weight.data_ptr(), state.data_ptr(), out.data_ptr(), rows, stride,
                storage.data_ptr(), storage.nbytes() // 2, qkv.storage_offset(), counts):
            raise RuntimeError("invalid QKV access or incomplete convolution")
        # ctypes writes bypass PyTorch's normal in-place version increment.
        torch.autograd.graph.increment_version(state)
        row_bytes = 2 * CHANNELS
        expected = ([64 * row_bytes, 63 * row_bytes, 3 * row_bytes, 42, 2] if rows == 64
                    else [row_bytes, 0, 0, 0, 0])
        expected += [out.numel(), state.numel(), 0, 44 if rows == 64 else 16,
                     qkv.storage_offset(), qkv.storage_offset() + span - 1]
        if list(counts) != expected:
            raise RuntimeError(f"unexpected convolution transfers {list(counts)}")
        info = dict(zip(COUNTERS, counts, strict=True))
        base_dim = 4096 if rows == 64 else 512
        info.update(x_token_stride=stride, base_dim=base_dim, gap_blocks_32b=(stride - base_dim) // 16,
                    x_read_bytes=sum(counts[:3]))
        return out, info

    return replay
