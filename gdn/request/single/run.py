"""Replay the real Ascend input entry and all sixteen consumers, never time the interpreter."""
import ast
from collections import Counter
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import request as req
import dispatch
from source import RUNNER, extract, load

import torch
import triton
import triton.language as tl


def variants(root):
    classes, buffers = req.prepare(root)
    host = req.extend(root, classes["candidate"])
    subprocess.run(["git", "apply", HERE / "single.patch"], cwd=root, check=True)
    parsed = ast.parse((root / RUNNER).read_text())
    cls, = [node for node in parsed.body if getattr(node, "name", None) == "NPUModelRunner"]
    public, = [f for f in cls.body if getattr(f, "name", None) == "prepare_inputs"]
    body, = [f for f in cls.body if getattr(f, "name", None) == "_prepare_inputs_impl"]
    choose, = [f for f in parsed.body if isinstance(f, ast.If) and "VLLM_ASCEND_SINGLE_DECODE" in ast.unparse(f.test)]
    stubs = {"vllm.triton_utils": SimpleNamespace(tl=tl, triton=triton)}
    with patch.dict(sys.modules, stubs):
        kernel = load("vllm_ascend.worker.v2.single_decode", HERE / "single_decode.py")
        env = dict(host._prepare_inputs_impl.__globals__, os=os, _single_decode=None)
        with patch.dict(os.environ, VLLM_ASCEND_SINGLE_DECODE="1"):
            extract(root / RUNNER, [choose, body, public], env)
        assert env["_single_decode"] is kernel._prepare_single_decode
    original = type("Host", (host,), {"prepare_inputs": env["prepare_inputs"]})
    fused = type("Single", (original,), {"_prepare_inputs_impl": env["_prepare_inputs_impl"]})
    return dict(host=original, single=fused), buffers


class Launch:
    def __init__(self, fn, counts):
        self.fn, self.counts = fn, counts

    def __getitem__(self, grid):
        assert grid == (1,)
        def submit(*args):
            self.counts["fused"] += 1
            assert len(args) == 12
            assert args[0].dtype == args[3].dtype == torch.int64
            assert args[3].shape == (4, 1) and all(t.is_contiguous() for t in args)
            observed = [[list(t.shape), str(t.dtype)] for t in args]
            if self.counts["fused"] == 1:
                self.signature = observed
            assert self.signature == observed
            return self.fn[grid](*args)
        return submit


def inspect_inputs(obj, b, n, prior, last, held):
    buf = obj.input_buffers
    assert b.attn_state == ("DecodeOnly" if prior else "PrefillNoCache")
    assert b.num_tokens == n and b.num_reqs == b.num_reqs_after_padding == 1
    assert b.idx_mapping.tolist() == [req.ROW] and b.expanded_idx_mapping is b.idx_mapping
    assert b.cu_num_logits.tolist() == b.cu_num_logits_np.tolist() == [0, 1]
    assert b.expanded_local_pos.tolist() == [0] and b.logits_indices.tolist() == [n - 1]
    assert b.logits_indices.dtype == b.positions.dtype == torch.int64
    assert b.input_ids.dtype == b.cu_num_logits.dtype == b.expanded_local_pos.dtype == torch.int32
    assert b.num_computed_tokens_np.tolist() == [prior]
    assert b.seq_lens.tolist() == b.seq_lens_cpu_upper_bound.tolist() == [prior + n]
    assert b.seq_lens_np.tolist() == buf.seq_lens.tolist() == [prior + n, 0, 0, 0]
    assert b.query_start_loc_np.tolist() == b.query_start_loc.tolist() == [0, n]
    assert buf.query_start_loc.tolist() == [0] + [n] * 5
    assert b.positions.tolist() == list(range(prior, prior + n))
    assert not b.is_padding.any() and buf.is_padding[n:].all()
    assert (buf.input_ids[n:] == -1).all() and (buf.positions[n:] == -2).all()
    assert b.input_ids.data_ptr() == buf.input_ids.data_ptr()
    assert b.positions.data_ptr() == buf.positions.data_ptr()
    assert b.is_padding.data_ptr() == buf.is_padding.data_ptr()
    if prior:
        assert b.input_ids.tolist() == [last]
    else:
        assert torch.equal(b.input_ids, obj.req_states.all_token_ids.gpu[req.ROW, :n])
    held.append((prior, n, b))
    return req.digest(buf.input_ids, buf.positions, buf.is_padding, buf.query_start_loc, buf.seq_lens,
                      b.cu_num_logits, b.expanded_local_pos, b.logits_indices, b.idx_mapping)


def run(cls, buffers, state, gate, flatten, enabled, engine=None):
    obj = req.worker(cls, buffers)
    assert not obj.input_buffers.use_upstream_inputs
    pool, buf = obj.req_states, obj.input_buffers
    pool.prefill_len.gpu = pool.prefill_len.gpu[:obj.max_num_reqs]
    pool.last_sampled_tokens = torch.arange(4, dtype=torch.int64).view(4, 1) + 8000
    pool.draft_tokens = torch.zeros((4, 0), dtype=torch.int64)
    physical, cache = req.pages.pages(req.pages.SHAPE)
    old = physical.clone()
    table = torch.tensor([[2, 9], [0, 9], [3, 9], [1, 9]], dtype=torch.int32)
    env = obj._prepare_inputs_impl.__globals__
    counts, held, steps = Counter(), [], []
    names = ("_pack_gdn_lengths", "_graph_query_start_loc", "prepare_pos_seq_lens",
             "combine_sampled_and_draft_tokens", "async_copy_to_gpu")

    def observe(name, fn):
        def wrapper(*args, **kwargs):
            key = name
            if name == "async_copy_to_gpu":
                key = "query_copy" if kwargs.get("out") is buf.query_start_loc else "row_copy"
            counts[key] += 1
            result = fn(*args, **kwargs)
            if name.startswith("_"):
                assert result is not None
            return result
        return wrapper

    hooks = {k: observe(k, env[k]) for k in names}
    if enabled:
        hooks["_single_decode"] = Launch(env["_single_decode"], counts)
    prior, channel = 0, None
    with patch.dict(env, hooks):
        for step in range(16):
            n = 1 if step else 64
            sched, batch, desc = req.batch(obj, prior)
            assert desc.cg_mode == (req.MODE.FULL if step else req.MODE.NONE)
            buf.input_ids.fill_(-1)
            buf.positions.fill_(-2)
            buf.is_padding.fill_(True)
            buf.seq_lens.fill_(-3)
            buf.query_start_loc.fill_(-4)
            before = counts.copy()
            b = obj.prepare_inputs(sched, batch, desc, 0)
            after = counts - before
            fused = int(enabled and step > 0)
            assert after["fused"] == fused and after["row_copy"] == 1
            assert after["query_copy"] == after["prepare_pos_seq_lens"] == 1 - fused
            assert after["combine_sampled_and_draft_tokens"] == 1 - fused
            assert after["_pack_gdn_lengths"] == 1 and after["_graph_query_start_loc"] == int(step > 0)
            fields = inspect_inputs(obj, b, n, prior, channel, held)
            indices = table.index_select(0, b.idx_mapping.long())[:, 0]
            if not step:
                flags = torch.from_numpy(b.num_computed_tokens_np > 0)
                initial, read = req.pages.transfer(state, cache, indices, flags=flags, block=8192)
                assert read["elements"]["cache"] == read["elements"]["ids"] == 0
                initial = initial[0]
                assert initial.count_nonzero() == 0
            else:
                selected = flatten(indices, b.num_tokens)
                assert selected.tolist() == [3]
                initial = cache[selected.item()]
            g, beta = req.project(gate, b)
            if engine is None:
                output, final = req.advance(g, beta, initial.double(), prior)
            else:
                output, final = engine.step(g, beta, initial, prior, cache, 3)
            if not step:
                req.pages.transfer(state, cache, indices, source=final.float().unsqueeze(0), block=8192)
            elif engine is None:
                cache[selected.item()].copy_(final)
            assert torch.equal(cache[3], final.float()) and output.isfinite().all()
            assert torch.equal(physical[:3], old[:3]) and torch.equal(physical[3, -13:], old[3, -13:])
            last = output[b.logits_indices.item()]
            channel = int(last.flatten().argmax())
            steps.append(dict(prior=prior, fields=fields, output=req.digest(output),
                              channel=channel, physical=req.digest(physical)))
            pool.last_sampled_tokens[req.ROW, 0] = channel
            prior = int(b.seq_lens.item())
            pool.num_computed_tokens_np[req.ROW] = prior
            pool.num_computed_tokens.gpu[req.ROW] = prior
    for prior, n, b in held:
        assert b.num_computed_tokens_np.tolist() == [prior]
        assert b.seq_lens_cpu_upper_bound.tolist() == [prior + n]
        assert b.query_start_loc_np.tolist() == [0, n]
        assert b.cu_num_logits.tolist() == [0, 1] and b.expanded_local_pos.tolist() == [0]
        assert b.logits_indices.tolist() == [n - 1]
    return dict(steps=steps, submissions=counts, recurrence=engine.report() if engine else None,
                signature=hooks["_single_decode"].signature if enabled else None)


def main(out, engine_factory=None):
    assert __debug__
    torch.set_num_threads(1)
    routing = dispatch.install(req)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        classes, buffers = variants(root)
        state = req.modules(root / "io")["candidate"]
        meta = json.loads((req.GDN / "evidence" / req.ARCH / "ascendc.json").read_text())["live"]
        gate = req.build(req.GDN / "bridge" / req.ARCH, root, "live", meta)
        flatten = req.indexer()
        results = {}
        for name, cls in classes.items():
            enabled = name == "single"
            engine = engine_factory(root / name, enabled) if engine_factory else None
            results[name] = run(cls, buffers, state, gate, flatten, enabled, engine)
            print(name, results[name]["submissions"], flush=True)
        assert results["host"]["steps"] == results["single"]["steps"]
        (out.parent / "signature.txt").write_text(json.dumps(results["single"]["signature"]) + "\n")
        report = dict(arch=platform.machine(), ascend=req.ASCEND["rev"], vllm=req.VLLM,
                      gate=meta["sha256"], dispatch=routing, variants=results)
        out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
