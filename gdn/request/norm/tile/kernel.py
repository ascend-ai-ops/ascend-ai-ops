# SPDX-License-Identifier: MIT
# Copyright (c) Tile-AI.
# Adapted from examples/normalization/rms_norm.py and examples/activation/silu.py
# in tile-ai/tilelang-ascend at 89a9364e47a341fffdd65ed94786b1d4f9b6a78c.
# See ../../../LICENSE.tilelang for the full MIT notice.
"""Single-card GDN gated RMSNorm with a strided, packed gate and caller-owned output."""
import tilelang
from tilelang import language as T
import torch


PASS_CONFIGS = {
    tilelang.PassConfigKey.TIR_MERGE_STATIC_SMEM: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
}


def layout(tokens):
    if tokens not in (1, 64):
        raise ValueError("only 64-token prefill and one-token decode are supported")
    pitch = 12288 if tokens == 64 else 4096
    gate_rows = (tokens - 1) * (pitch // 128) + 32
    return pitch, gate_rows


def arguments(x, z, weight, out):
    """Form views for the four kernel arguments without allocating or packing."""
    tokens = x.shape[0]
    _, gate_rows = layout(tokens)
    if not (
        x.shape == z.shape == out.shape == (tokens, 32, 128)
        and weight.shape == (128,)
        and all(t.device == x.device and t.dtype == torch.bfloat16 for t in (x, z, weight, out))
        and all(t.is_contiguous() for t in (x, weight, out))
        and z.stride()[1:] == (128, 1)
        and (tokens == 1 or z.stride(0) == 12288)
    ):
        raise ValueError("incompatible GDN gate, output or weight layout")
    if any(out.untyped_storage().data_ptr() == t.untyped_storage().data_ptr() for t in (x, z, weight)):
        raise ValueError("out must have independent storage")
    # Start at the first live Z, not at the base of mixed_qkvz. Include exactly
    # the inter-token gaps, never a trailing gap after the last token.
    gate = z.as_strided((gate_rows, 128), (128, 1), z.storage_offset())
    return x.view(tokens * 32, 128), gate, weight, out.view(tokens * 32, 128)


def build(tokens):
    pitch, gate_rows = layout(tokens)
    gate_step = pitch // 128
    rows = tokens * 32
    tile = (16, 128)
    count = 16 * 128

    @T.prim_func
    def main(
        x: T.Tensor((rows, 128), "bfloat16"),
        z: T.Tensor((gate_rows, 128), "bfloat16"),
        weight: T.Tensor((128,), "bfloat16"),
        out: T.Tensor((rows, 128), "bfloat16"),
    ):
        with T.Kernel(tokens, is_npu=True) as (cid, vid):
            row = cid * 32 + vid * 16
            gate_row = cid * gate_step + vid * 16
            x_ub = T.alloc_ub(tile, "bfloat16")
            z_ub = T.alloc_ub(tile, "bfloat16")
            w_ub = T.alloc_ub((1, 128), "bfloat16")
            x32 = T.alloc_ub(tile, "float32")
            z32 = T.alloc_ub(tile, "float32")
            w32 = T.alloc_ub((1, 128), "float32")
            square = T.alloc_ub(tile, "float32")
            norm = T.alloc_ub((16, 1), "float32")
            one = T.alloc_ub((16, 1), "float32")
            inv = T.alloc_ub((16, 1), "float32")
            factors = T.alloc_ub(tile, "float32")
            weights = T.alloc_ub(tile, "float32")
            denom = T.alloc_ub(tile, "float32")
            ones = T.alloc_ub(tile, "float32")
            sigmoid = T.alloc_ub(tile, "float32")
            result = T.alloc_ub(tile, "bfloat16")

            T.copy(x[row, 0], x_ub)
            T.copy(z[gate_row, 0], z_ub)
            T.copy(weight[0], w_ub)
            T.tile.cast(x32, x_ub, "CAST_NONE", count)
            T.tile.cast(z32, z_ub, "CAST_NONE", count)
            T.tile.cast(w32, w_ub, "CAST_NONE", 128)

            # One 128-column tile covers the entire head. Preserve X in UB.
            T.tile.mul(square, x32, x32)
            T.reduce_sum(square, norm, dim=-1)
            T.tile.mul(norm, norm, 0.0078125)
            T.tile.add(norm, norm, 1e-6)
            T.tile.sqrt(norm, norm)
            T.tile.fill(one, 1.0)
            T.tile.div(inv, one, norm)
            T.tile.broadcast(factors, inv, axis=1)
            T.tile.mul(x32, x32, factors)
            T.tile.broadcast(weights, w32, axis=0)
            T.tile.mul(x32, x32, weights)

            # Match z * sigmoid(z), retaining the FP32 reciprocal before mul.
            T.tile.mul(denom, z32, -1.0)
            T.tile.exp(denom, denom)
            T.tile.add(denom, denom, 1.0)
            T.tile.fill(ones, 1.0)
            T.tile.div(sigmoid, ones, denom)
            T.tile.mul(z32, z32, sigmoid)
            T.tile.mul(x32, x32, z32)
            T.tile.cast(result, x32, "CAST_RINT", count)
            T.copy(result, out[row, 0])

    return main
