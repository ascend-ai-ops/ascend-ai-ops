"""Deterministic FP32 gate inputs shared by the two CPU paths."""

import torch


def inputs(rows, heads, phase=0):
    h = torch.arange(heads, dtype=torch.int32)
    i = torch.arange(rows * heads, dtype=torch.int32).view(rows, heads)
    log_a = ((h * 13 + phase * 7) % 65 - 32).float() / 32
    bias = ((h * 17 + phase * 11) % 33 - 16).float() / 32
    a = ((i * 43 + phase * 31) % 257 - 128).float() / 32
    b = ((i * 59 + phase * 23) % 251 - 125).float() / 32
    # Exercise the softplus threshold on both sides and exactly at equality.
    if rows:
        for j, x in enumerate((20.0, 20.0625, 19.9375)[:heads]):
            a[0, j] = x - bias[j]
    return log_a, a, b, bias
