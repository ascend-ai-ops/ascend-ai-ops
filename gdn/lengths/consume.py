"""Run upstream Ascend batch preparation, then time CPU-only submission separately."""
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
import tempfile
from time import thread_time_ns
from types import SimpleNamespace as NS
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "1"
import numpy as np
import torch

import _gdn_lengths
from source import ASCEND, VLLM, MODE, prepare


def runner(cls, buffers):
    obj = cls()
    obj._check_finegrained_tp_graph_step = lambda mode: None
    obj.device = torch.device("cpu")
    obj.max_num_reqs = 64
    obj.pcp_manager = obj.speculator = obj.adaptive_verification = None
    obj.use_pp = obj.sync_spec_pp_cpu_counts = False
    obj.parallel_config = NS(decode_context_parallel_size=1)
    obj.use_fia = True
    obj.decode_query_len = 1
    obj.compilation_config = NS(cudagraph_mode=MODE.FULL)
    obj.model_config = NS(rswa_window=None, runner_type="generate")
    obj.vllm_config = NS(scheduler_config=NS(async_scheduling=False, enable_chunked_prefill=True),
                         model_config=obj.model_config)
    obj.model_state = NS(num_new_sampled_tokens_per_step=1)
    obj.kv_cache_config = None
    obj.eplb = NS(set_batch_phase=lambda phase: None)
    obj.input_buffers = buffers(64, 256, obj.device)
    counts = np.zeros(64, dtype=np.int32)
    prompt = torch.full((64,), 8, dtype=torch.int32)
    prompt[3], prompt[19] = 17, 64
    obj.req_states = NS(req_id_to_index={}, num_computed_tokens_np=counts,
                        num_computed_tokens=NS(gpu=torch.from_numpy(counts.copy())),
                        prefill_len=NS(gpu=prompt),
                        all_token_ids=NS(gpu=torch.arange(64 * 96, dtype=torch.int32).view(64, 96)),
                        last_sampled_tokens=torch.arange(64, dtype=torch.int32) + 8000,
                        draft_tokens=torch.zeros((64, 1), dtype=torch.int32),
                        next_prefill_tokens=torch.zeros((1, 64), dtype=torch.int32))
    return obj


def schedule(obj, rows, steps, padded):
    pool = obj.req_states
    rows, steps = np.asarray(rows, dtype=np.intp), np.asarray(steps, dtype=np.int32)
    prior = pool.num_computed_tokens_np[rows]
    prompts = pool.prefill_len.gpu.numpy()[rows]
    active = prior < prompts
    desc = NS(num_tokens=padded, num_reqs=4, cg_mode=MODE.FULL, uniform_token_count=1)
    sched = NS(has_structured_output_requests=False, mamba_prefill_checkpoints=None)
    batch = NS(req_ids=["r" + str(i) for i in rows], num_tokens=int(steps.sum()),
               num_scheduled_tokens=steps, idx_mapping_np=rows, num_draft_tokens_np=None,
               prefill_len_np=prompts, num_computed_prefill_tokens_np=np.minimum(prior, prompts),
               is_prefilling_np=active, has_prefill=bool(active.any()), decode_graph_eligible=not active.any(),
               prefill_runs_as_decode_np=None, max_seq_len_np=None)
    return sched, batch, desc


def exercise(obj, native):
    pool = obj.req_states
    env = obj._prepare_inputs_impl.__globals__
    calls, snapshots, receipts = [], [], []

    def observed(*args):
        result = _gdn_lengths.pack(*args)
        assert result is not None
        calls.append(result)
        return result

    # The full graph adds one dummy request for non-uniform prefill. A decode
    # then reverses row order and uses the captured four-row graph shape.
    cases = [([19, 3], [64, 17], 96, "PrefillNoCache"),
             ([3, 19], [1, 1], 4, "DecodeOnly"),
             ([19, 3], [1, 1], 4, "DecodeOnly")]
    with patch.dict(env, {"_pack_gdn_lengths": observed} if native else {}):
        for i, (rows, steps, padded, phase) in enumerate(cases):
            obj.vllm_config.scheduler_config.async_scheduling = i == 2
            args = schedule(obj, rows, steps, padded)
            prior = pool.num_computed_tokens_np[rows]
            lengths = prior + np.asarray(steps, dtype=np.int32)
            old = len(calls)
            b = obj._prepare_inputs_impl(*args)
            used = len(calls) != old
            assert used == (native and i < 2)
            assert b.attn_state == phase and b.num_reqs_after_padding == (3 if i == 0 else 4)
            assert b.req_ids == args[1].req_ids and b.num_computed_tokens_np.dtype == np.int32
            assert b.seq_lens_np.dtype == np.int32 and b.seq_lens_cpu_upper_bound.dtype == torch.int32
            assert np.array_equal(b.num_computed_tokens_np, prior)
            upper = b.seq_lens_cpu_upper_bound.numpy()
            assert not np.shares_memory(upper, b.seq_lens_np)
            if used:
                assert np.shares_memory(upper, calls[-1][1]) == (i == 1)
            full = np.zeros(64, dtype=np.int32)
            full[:len(rows)] = lengths
            assert np.array_equal(b.seq_lens_np, full)
            assert np.array_equal(upper, full[:b.num_reqs_after_padding])
            assert np.array_equal(b.seq_lens.numpy(), upper)
            assert b.query_start_loc_np.tolist() == ([0, 64, 81, 96] if i == 0 else [0, 1, 2, 3, 4])
            expected_positions = np.concatenate([np.arange(x, y) for x, y in zip(prior, lengths)])
            assert np.array_equal(b.positions[:b.num_tokens].numpy(), expected_positions)
            expected_tokens = (torch.cat([pool.all_token_ids.gpu[r, :n] for r, n in zip(rows, steps)])
                               if i == 0 else pool.last_sampled_tokens[rows])
            assert torch.equal(b.input_ids[:b.num_tokens], expected_tokens)
            assert np.array_equal(b.logits_indices.numpy(), np.cumsum(steps) - 1)
            assert b.is_padding.tolist() == [False] * b.num_tokens + [True] * (padded - b.num_tokens)
            dig = hashlib.sha256()
            for field in (b.positions, b.input_ids, b.seq_lens_cpu_upper_bound, b.logits_indices,
                          b.query_start_loc, b.seq_lens, b.is_padding):
                dig.update(field.numpy().tobytes())
            receipts.append(dict(phase=phase, rows=rows, native=used, snapshot=upper.tolist(),
                                 computed=prior.tolist(), output_sha256=dig.hexdigest()))
            snapshots.append((b.num_computed_tokens_np, prior.copy(), upper, upper.copy()))
            pool.num_computed_tokens_np[rows] = lengths
            pool.num_computed_tokens.gpu.copy_(torch.from_numpy(pool.num_computed_tokens_np))
            pool.last_sampled_tokens.add_(3)
    obj.input_buffers.seq_lens_np.fill_(-1)
    for actual, expected, upper, frozen in snapshots:
        assert np.array_equal(actual, expected) and np.array_equal(upper, frozen)
    return receipts


def measure(runners, buffers):
    # Only host-side work is timed. The interpreter is used above for semantics.
    # Exclude device execution and its launch costs equally on both sides.
    calls = {}
    for name, cls in runners.items():
        obj = runner(cls, buffers)
        obj.req_states.num_computed_tokens_np.fill(90)
        args = schedule(obj, [3, 19], [1, 1], 4)
        env = obj._prepare_inputs_impl.__globals__
        env["prepare_pos_seq_lens"] = lambda *args: None
        env["combine_sampled_and_draft_tokens"] = lambda *args: None
        calls[name] = (obj._prepare_inputs_impl, args)
    loops = 400

    def sample(name):
        call, args = calls[name]
        start = thread_time_ns()
        for _ in range(loops):
            last = call(*args)
        elapsed = (thread_time_ns() - start) / loops
        assert last.attn_state == "DecodeOnly" and last.seq_lens_cpu_upper_bound.tolist() == [91, 91, 0, 0]
        return elapsed

    pairs = []
    gc.disable()
    try:
        for k in calls:
            sample(k)
        for index in range(21):
            order = list(calls)[::1 if index % 2 == 0 else -1]
            pairs.append({k: sample(k) for k in order})
    finally:
        gc.enable()
    diff = [x["original"] - x["candidate"] for x in pairs]
    return dict(scope="host prepare_inputs_impl, 2 decode rows padded to 4, no device launches",
                clock="thread_time_ns", calls_per_sample=loops, pairs=pairs,
                saved_ns=median(diff), faster_pairs=sum(d > 0 for d in diff),
                paired_percent=median(100 * d / x["original"] for d, x in zip(diff, pairs)),
                median_ns={k: median(x[k] for x in pairs) for k in calls})


def main(output):
    assert __debug__
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        classes, buffers = prepare(Path(tmp))
        receipts = {name: exercise(runner(cls, buffers), name == "candidate") for name, cls in classes.items()}
        a, b = receipts.values()
        assert [x["output_sha256"] for x in a] == [x["output_sha256"] for x in b]
        report = dict(arch=platform.machine(), vllm=VLLM, ascend=ASCEND["rev"], receipts=receipts)
        print(receipts, flush=True)
        report["timing"] = measure(classes, buffers)
        print(report["timing"])
        output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
