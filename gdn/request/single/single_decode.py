# SPDX-License-Identifier: Apache-2.0
# Derived from vLLM v1/worker/gpu/input_batch.py.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend V2, one synchronous decode token, graph size one, capacity four."""
from vllm.triton_utils import tl, triton


@triton.jit
def _prepare_single_decode(
    idx_mapping,
    computed,
    prefill,
    sampled,
    positions,
    seq_lens,
    query_offsets,
    input_ids,
    cu_logits,
    local_pos,
    logits_indices,
    padding,
):
    # idx_mapping and sampled are int64. Always read the current device row.
    row = tl.load(idx_mapping)
    pos = tl.load(computed + row)
    prompt = tl.load(prefill + row)
    length = pos + 1
    tl.store(positions, pos.to(tl.int64))
    tl.store(seq_lens, length)
    for i in tl.static_range(1, 4):
        tl.store(seq_lens + i, 0)

    # The original combine kernel keeps prompt slots intact.
    if length > prompt:
        token = tl.load(sampled + row)
        tl.store(input_ids, token.to(tl.int32))

    tl.store(query_offsets, 0)
    for i in tl.static_range(1, 6):
        tl.store(query_offsets + i, 1)
    tl.store(cu_logits, 0)
    tl.store(cu_logits + 1, 1)
    tl.store(local_pos, 0)
    tl.store(logits_indices, 0)
    tl.store(padding, False)
