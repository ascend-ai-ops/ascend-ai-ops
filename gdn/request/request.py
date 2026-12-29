"""One 64-token prefill, then 15 one-token decode batches, with a physical state page."""
import ast
import ctypes as ct
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import tempfile
from time import thread_time_ns
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "1"
import numpy as np
import torch

GDN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(GDN / "lengths" / "graph"), str(GDN / "lengths"), str(GDN / "state")]
from check import extend
from consume import runner, schedule
from source import ASCEND, VLLM, MODE, extract, load, prepare
from state_source import modules

pages = load("state_page_consumer", GDN / "state" / "consume.py")
from replay import advance, build, data, digest, gate_reference

ARCH = platform.machine()
ROW = 2
SOURCE = "vllm_ascend/attention/gdn.py"


def indexer():
    url = f"https://raw.githubusercontent.com/{ASCEND['repo']}/{ASCEND['rev']}/{SOURCE}"
    src = subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3", url])
    assert hashlib.sha256(src).hexdigest() == "1eb17a21e46ed74c1dbbd54f5444b3a25131d79deb204b6cb4693e8a680c5caf"
    name = "_flatten_recurrent_state_indices"
    func, = [f for f in ast.parse(src).body if getattr(f, "name", None) == name]
    env = {"torch": torch}
    extract(SOURCE, [func], env)
    return env[name]


def worker(cls, buffers):
    obj = runner(cls, buffers)
    obj.max_num_reqs = 4
    obj.input_buffers = buffers(4, 512, obj.device)
    obj.req_states.prefill_len.gpu[ROW] = 64
    obj.req_states.num_computed_tokens_np = np.zeros(4, dtype=np.int32)
    obj.req_states.num_computed_tokens.gpu = torch.zeros(4, dtype=torch.int32)
    obj.req_states.req_id_to_index = {"r2": ROW}
    return obj


def batch(obj, prior):
    n = 1 if prior else 64
    sched, req, desc = schedule(obj, [ROW], [n], n)
    desc.cg_mode = MODE.FULL if prior else MODE.NONE
    desc.uniform_token_count = 1 if prior else None
    desc.num_reqs = 1 if prior else None
    assert req.has_prefill == (prior == 0)
    return sched, req, desc


def project(call, b):
    # A deterministic dependence on the actual input token and position.
    # This is a synthetic projection and readout, not model generation.
    n = b.num_tokens
    w, a, v, bias = data(n, n == 1)
    x = (b.input_ids.long() * 7 + b.positions * 13).view(-1, 1)
    a = (a.float() + (x % 31 - 15) / 32).bfloat16()
    v = (v.float() + (x % 23 - 11) / 32).bfloat16()
    args = (w, a, v, bias)
    g, beta = torch.empty(n, 32), torch.empty(n, 32, dtype=torch.bfloat16)
    counters = (ct.c_uint64 * 4)()
    assert call(*(t.data_ptr() for t in (*args, g, beta)), n, counters) == 0
    ref = gate_reference(args)
    assert torch.equal(beta, ref[1])
    torch.testing.assert_close(g.double(), ref[0], atol=3e-6, rtol=3e-6)
    return g, beta


def process(cls, buffers, state, call, flatten, optimized):
    obj = worker(cls, buffers)
    pool = obj.req_states
    physical, cache = pages.pages(pages.SHAPE)
    untouched = physical.clone()
    # A non-contiguous block-table column. Physical slot differs from request ID.
    table = torch.tensor([[2, 9], [0, 9], [3, 9], [1, 9]], dtype=torch.int32)
    records, held = [], []
    env = obj._prepare_inputs_impl.__globals__
    counts = {"_pack_gdn_lengths": 0, "_graph_query_start_loc": 0}

    def observe(name, fn):
        def wrapper(*args):
            out = fn(*args)
            assert out is not None
            counts[name] += 1
            return out
        return wrapper

    hooks = {k: observe(k, env[k]) for k in counts} if optimized else {}
    block = 8192 if optimized else 1024
    prior = 0
    with patch.dict(env, hooks):
        for j in range(16):
            b = obj._prepare_inputs_impl(*batch(obj, prior))
            n = 1 if j else 64
            assert b.attn_state == ("DecodeOnly" if j else "PrefillNoCache")
            assert b.num_reqs_after_padding == 1 and b.query_start_loc.tolist() == [0, n]
            assert obj.input_buffers.query_start_loc.tolist() == [0] + [n] * 5
            assert b.positions.tolist() == list(range(prior, prior + n))
            assert b.seq_lens.tolist() == b.seq_lens_cpu_upper_bound.tolist() == [prior + n]
            assert b.num_computed_tokens_np.tolist() == [prior] and b.logits_indices.tolist() == [n - 1]
            assert b.idx_mapping.tolist() == [ROW] and not b.is_padding.any()
            if j:
                assert b.input_ids.tolist() == [records[-1]["channel"]]
            else:
                assert torch.equal(b.input_ids, pool.all_token_ids.gpu[ROW, :n])
            held.append((prior, b.num_computed_tokens_np, b.seq_lens_cpu_upper_bound, b.query_start_loc_np))
            indices = table.index_select(0, b.idx_mapping.long())[:, 0]
            if not j:
                flags = torch.from_numpy(b.num_computed_tokens_np > 0)
                init, gather = pages.transfer(state, cache, indices, flags=flags, block=block)
                assert gather["elements"]["cache"] == gather["elements"]["ids"] == 0
                initial = init[0]
                assert initial.count_nonzero() == 0
            else:
                selected = flatten(indices, b.num_tokens)
                assert selected.tolist() == [3]
                initial = cache[selected.item()]
            g, beta = project(call, b)
            readout, final = advance(g, beta, initial.double(), int(b.positions[0]))
            if not j:
                _, scatter = pages.transfer(state, cache, indices, source=final.float().unsqueeze(0), block=block)
            else:
                cache[selected.item()].copy_(final)
            assert torch.equal(cache[3], final.float())
            assert torch.equal(physical[:3], untouched[:3]) and torch.equal(physical[3, -13:], untouched[3, -13:])
            last = readout[b.logits_indices.item()]
            channel = int(last.flatten().argmax())
            assert last.isfinite().all()
            records.append(dict(prior=prior, channel=channel, input=digest(b.input_ids, b.positions),
                                readout=digest(last), state=digest(physical)))
            pool.last_sampled_tokens[ROW] = channel
            prior = int(b.seq_lens.item())
            pool.num_computed_tokens_np[ROW] = prior
            pool.num_computed_tokens.gpu[ROW] = prior
    for old, snapshot, upper, query in held:
        n = 1 if old else 64
        assert snapshot.tolist() == [old] and upper.tolist() == [old + n] and query.tolist() == [0, n]
    assert prior == 79 and list(counts.values()) == ([16, 15] if optimized else [0, 0])
    return dict(steps=records, native_calls=counts, prefill_gather=gather, prefill_scatter=scatter)


def hosted_timing(classes, buffers):
    # Time a full sequence of 15 host preparations. Scheduler setup and device
    # launches are excluded. The counter is advanced before every host call.
    calls = {}
    for name, cls in classes.items():
        obj = worker(cls, buffers)
        env = obj._prepare_inputs_impl.__globals__
        env["prepare_pos_seq_lens"] = lambda *args: None
        env["combine_sampled_and_draft_tokens"] = lambda *args: None
        counters = obj.req_states.num_computed_tokens_np
        sequence = []
        for prior in range(64, 79):
            counters[ROW] = prior
            sequence.append((prior, batch(obj, prior)))
        calls[name] = obj._prepare_inputs_impl, counters, sequence
    loops = 25

    def sample(name):
        fn, counters, sequence = calls[name]
        start = thread_time_ns()
        for _ in range(loops):
            for prior, args in sequence:
                counters[ROW] = prior
                last = fn(*args)
        delta = (thread_time_ns() - start) / (loops * len(sequence))
        assert last.seq_lens_cpu_upper_bound.tolist() == [79] and last.attn_state == "DecodeOnly"
        return delta

    pairs = []
    gc.disable()
    try:
        for k in calls:
            sample(k)
        for j in range(21):
            pairs.append({k: sample(k) for k in list(calls)[::1 if j % 2 == 0 else -1]})
    finally:
        gc.enable()
    savings = [p["original"] - p["candidate"] for p in pairs]
    return dict(calls_per_sample=loops * 15, clock="thread_time_ns", pairs=pairs,
                median_ns={k: median(x[k] for x in pairs) for k in calls},
                saved_ns=median(savings), faster_pairs=sum(x > 0 for x in savings),
                paired_percent=median(100 * d / p["original"] for d, p in zip(savings, pairs)))


def main(output):
    assert __debug__
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        classes, buffers = prepare(root)
        classes["candidate"] = extend(root, classes["candidate"])
        states = modules(root / "io")
        meta = json.loads((GDN / "evidence" / ARCH / "ascendc.json").read_text())["live"]
        call = build(GDN / "bridge" / ARCH, root, "live", meta)
        flatten = indexer()
        results = {k: process(cls, buffers, states[k], call, flatten, k == "candidate")
                   for k, cls in classes.items()}
        assert results["original"]["steps"] == results["candidate"]["steps"]
        print([x["channel"] for x in results["candidate"]["steps"]], flush=True)
        report = dict(arch=ARCH, ascend=ASCEND["rev"], vllm=VLLM, gate=meta["sha256"],
                      variants=results, timing=hosted_timing(classes, buffers))
        print(report["timing"], flush=True)
        output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
