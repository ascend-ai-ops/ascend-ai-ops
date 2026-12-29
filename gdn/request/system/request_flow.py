"""Drive the same scheduled GDN request through staged sources and the CPU substitutions."""
import ctypes as ct
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
STAGE = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(STAGE / "lib"), str(HERE.parent / "single")]
import run as single
import torch
from stage import RUNNER, SINGLE, ATTENTION, PREPARE, VIEW
from source import load

PACKED = HERE.parent / "packed"
sys.path[:0] = [str(PACKED), str(PACKED / "heads")]
sources = load("gdn_inputs", PACKED / "source.py")
worker_source = sys.modules["source"]
try:
    sys.modules["source"] = sources
    chain = load("gdn_conv_pipeline", PACKED / "run.py")
finally:
    sys.modules["source"] = worker_source
import source_heads
from project import digest, entry, linear, packed_gate, weights

norm_src = load("gdn_rmsnorm", HERE.parent / "norm" / "source.py")
original_variants = single.variants
active = None


def verify_worker(root):
    classes, buffers = original_variants(root)
    assert (root / RUNNER).read_bytes() == (STAGE / "candidate" / RUNNER).read_bytes()
    assert (single.HERE / "single_decode.py").read_bytes() == (STAGE / "candidate" / SINGLE).read_bytes()
    scope = classes["single"]._prepare_inputs_impl.__globals__
    for name in ("_pack_gdn_lengths", "_graph_query_start_loc"):
        assert Path(scope[name].__self__.__file__).resolve().parent == STAGE / "lib"
    return classes, buffers


def gate_input(call, batch):
    return active.prepare(call, batch)


class Engine:
    def __init__(self, candidate, components):
        global active
        active = self
        self.candidate = candidate
        self.produce, self.rec, self.norm, self.conv, self.split = components
        self.norm.weight = weights()[0]
        self.history = torch.zeros(1, 3, 8192, dtype=torch.bfloat16)
        self.w = chain.samples((4, 8192), 35)
        self.steps = []
        self.next = 0
        self.feedback = None
        self.pending = None

    def prepare(self, gate, batch):
        n, pos = batch.num_tokens, self.next
        assert not self.pending and n == (1 if pos else 64)
        ids = batch.input_ids.to(torch.int64)
        assert batch.positions.tolist() == list(range(pos, pos+n))
        if pos:
            assert ids.tolist() == [self.feedback]
        mix = (ids*7 + batch.positions*13).view(-1, 1)
        seed = int(mix.sum())
        owner, qkvz, _, _ = chain.inputs(n, seed)
        qkvz[:, 8192:] = packed_gate(pos, n)[1].reshape(n, 4096)
        log_a, a, b, bias = chain.data(n, pos != 0)
        a = (a.float() + (mix % 31 - 15)/32).bfloat16()
        b = (b.float() + (mix % 23 - 11)/32).bfloat16()
        ba = torch.cat((b, a), 1)
        before = digest(owner)
        (x, z, b, a, core), info = chain.prepare(self.produce, qkvz, ba, self.candidate)
        y, counters = self.conv(x, self.w, self.history)
        assert not counters["z_read_elements"] and digest(owner) == before
        assert torch.equal(self.history[0, -1], x[-1])
        g = torch.empty(n, 32)
        beta = torch.empty_like(b)
        args = (log_a, a, b, bias)
        assert gate(*(t.data_ptr() for t in (*args, g, beta)), n, (ct.c_uint64 * 4)()) == 0
        ref = chain.gate_reference(args)
        torch.testing.assert_close(g.double(), ref[0], rtol=3e-6, atol=3e-6)
        assert torch.equal(beta, ref[1])
        record = dict(offset=pos, n=n, seed=seed, input=digest(ids), consumed=self.feedback,
                      conv=digest(y), history=digest(self.history), ba=digest(ba), qkvz=before,
                      g=digest(g), beta=digest(beta))
        self.pending = (y, z, core, record, info)
        return g, beta

    def step(self, g, beta, initial, offset, cache, slot):
        assert offset == self.next and slot == 3
        y, z, core, record, info = self.pending
        self.pending = None
        n = len(g)
        if not offset:
            assert not initial.count_nonzero()
            qkv = self.split[0](y, 16, 32)
            if self.candidate:
                assert all(t.stride()[1:] == (128,8192,1) for t in qkv)
            else:
                qkv = tuple(t.contiguous() for t in qkv)
            kwargs = {"grouped_final": True} if self.candidate else {}
            out, pages = self.rec.fused_recurrent_gated_delta_rule_fwd(
                *qkv, g[None], beta[None], chain.consumer.SCALE, initial[None],
                inplace_final_state=False, use_qk_l2norm_in_kernel=True, **kwargs)
            assert pages.shape == (1 if self.candidate else 64, 32, 128, 128)
            self.prefill = dict(state_bytes=pages.nbytes, qkv_bytes=info["qkv_copy_bytes"],
                                stride=info["qkv_stride"], route=info["route"])
            final = pages[-1]
        else:
            assert initial.data_ptr() == cache[slot].data_ptr() and info["route"] == "single_split"
            qkv = self.split[1](y, 2048, 4096, 128, 128)
            out, pages = self.rec.fused_recurrent_gated_delta_rule_fwd(
                *qkv, g[None], beta[None], chain.consumer.SCALE, cache, inplace_final_state=True,
                ssm_state_indices=torch.tensor([slot], dtype=torch.int32), use_qk_l2norm_in_kernel=True)
            assert pages.data_ptr() == cache.data_ptr()
            final = pages[slot]

        def project(rows):
            assert rows.data_ptr() == core.data_ptr() and rows.shape == (n, 4096)
            return linear(rows), None

        layer = SimpleNamespace(norm=self.norm, out_proj=project, num_v_heads=32, tp_size=1, head_v_dim=128)
        result = entry()(layer, out[0], z, core, n)
        self.feedback = int(result[-1].argmax())
        record.update(readout=digest(out), state=digest(final), norm=digest(core),
                      projected=digest(result), selected=self.feedback)
        self.steps.append(record)
        self.next += n
        return result, final

    def report(self):
        assert self.next == 79 and len(self.steps) == 16 and self.pending is None
        return dict(prefill=self.prefill, steps=self.steps)


@torch.no_grad()
def main(folder, tmp):
    assert __debug__
    torch.set_num_threads(1)
    producers = sources.variants(tmp)
    for name in (ATTENTION, VIEW):
        assert (tmp / "packed_candidate" / name).read_bytes() == (STAGE / "candidate" / name).read_bytes()
    assert (tmp / "packed_original" / PREPARE).read_bytes() == (STAGE / "candidate" / PREPARE).read_bytes()
    conv = chain.conv.build(tmp)
    split = chain.splitters(tmp)
    modules = [chain.consumer.module(tmp, False), source_heads.module(tmp)]

    def factory(root, candidate):
        label = "candidate" if candidate else "original"
        norm, _ = norm_src._pair(label, STAGE / label)
        return Engine(candidate, (producers[label], modules[int(candidate)], norm, conv, split))

    path = folder / "request.json"
    with patch.object(single, "variants", verify_worker), patch.object(single.req, "project", gate_input):
        single.main(path, factory)
    record = json.loads(path.read_text())
    a, b = [record["variants"][label] for label in ("host", "single")]
    assert a["recurrence"]["steps"] == b["recurrence"]["steps"]
    for row, outer in zip(a["recurrence"]["steps"], a["steps"], strict=True):
        assert row["selected"] == outer["channel"] and row["projected"] == outer["output"]
    print("checked", [s["channel"] for s in b["steps"]], flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        main(Path(sys.argv[2]), Path(temp))
