# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Use independent feedback and page storage across the two GDN norm paths."""
import ast
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REQUEST = HERE.parents[4]
sys.path.insert(0, str(REQUEST / "system"))
import request_flow as flow
from request_flow import single, torch, digest
from einops import rearrange
import backends
from backends import ARCH, read
import binding


def entries(root, report):
    # Keep the exact GDN projection and both real non-scatter statements.
    name = flow.ATTENTION
    old = root / "packed_original" / name
    new = root / "consumer" / name
    new.parent.mkdir(parents=True)
    assert backends.digest(old) == flow.sources.ORIGINAL[name]
    shutil.copyfile(old, new)
    delta = HERE / "consumer.patch"
    subprocess.run(["git", "apply", "--whitespace=error", delta], cwd=root / "consumer", check=True)
    report.update(plugin=flow.sources.REV, gdn=backends.digest(old), updated=backends.digest(new),
                  patch=backends.digest(delta), binding=backends.digest(HERE / "binding.py"))
    nodes = {s.lineno: s for s in ast.walk(ast.parse(old.read_bytes())) if isinstance(s, ast.stmt)}
    norm, *projection = [nodes[i] for i in (1422, 731, 736, 737)]
    assert [p.end_lineno for p in (norm, *projection)] == [1426, 735, 736, 749]
    target = ast.parse(new.read_bytes())
    joined, = [s for s in ast.walk(target) if isinstance(s, ast.If) and
               "try_gdn_a2_norm(" in ast.unparse(s.test)]
    assert len(joined.body) == 1 and ast.dump(joined.body[0]) == ast.dump(norm)
    for p in projection:
        assert any(ast.dump(n) == ast.dump(p) for n in ast.walk(target) if isinstance(n, type(p)))

    def extract(branch):
        func, = ast.parse("""
def execute(self, recurrent_out, z, core_attn_out, num_actual_tokens):
    input_is_scatter_ordered = use_combined_scatter = False
    pcp_group = None
    return out
""").body
        func.body[-1:-1] = [branch, *projection]
        env = dict(rearrange=rearrange, try_gdn_a2_norm=binding.try_gdn_a2_norm)
        single.extract(new, [func], env)
        return env["execute"]
    return extract(norm), extract(joined)


class Consumer:
    def __init__(self, entry, reference, model=None):
        self.entry, self.reference, self.model = entry, reference, model
        self.weight = flow.weights()[0]
        self.bias = self.group_size = None
        self.eps, self.activation, self.norm_before_gate = 1e-6, "silu", True
        self.layer = NS(tp_size=1, num_v_heads=32, num_k_heads=16, head_k_dim=128,
                        head_v_dim=128, gqa_interleaved_layout=False, norm=self)
        self.calls, self.triton, self.counts = [], [], Counter()
        self.stream = object()
        if model is not None:
            binding.prepare_replay(self.layer, {n: self.kernel(n) for n in (1, 64)},
                                   current_stream=lambda: self.stream)

    def forward_oot(self, x, z, out):
        self.triton.append(len(x))
        return self.reference[len(x)](x, z, self.weight, out)

    def kernel(self, n):
        def submit(x, z, w, out, stream):
            assert stream is self.stream and self.live is not None
            assert x.shape == out.shape == (32*n, 128) and z.shape == ((n-1)*96+32, 128)
            assert w.shape == (128,)
            assert [v.data_ptr() for v in (x, z, w, out)] == [v.data_ptr() for v in self.live]
            assert all(t.is_contiguous() for t in (x, z, w, out))
            self.counts.update(self.model.fn(*self.live))
            self.calls.append(dict(n=n, pitch=self.live[1].stride(0),
                                   storage_offset=self.live[1].storage_offset(), gate_rows=len(z)))
        return submit

    def execute(self, incoming, x, z, core, n):
        assert incoming.norm is self and not core.count_nonzero()
        before = [digest(t) for t in (x, z, self.weight)]
        self.live = x, z, self.weight, core[:n]
        projected = []

        def project(rows):
            assert rows.data_ptr() == core.data_ptr() and rows.shape == (len(core), 4096)
            assert rows[:n].isfinite().all() and rows[:n].count_nonzero() and not rows[n:].count_nonzero()
            projected.append(True)
            return incoming.out_proj(rows)

        self.layer.out_proj = project
        try:
            result = self.entry(self.layer, x, z, core, n)
        finally:
            del self.layer.out_proj
            self.live = None
        assert projected == [True] and before == [digest(t) for t in (x, z, self.weight)]
        assert result.shape == (len(core), 2560) and result.isfinite().all() and not result[n:].count_nonzero()
        self.last = x, z
        return result

    def padded(self):
        x, z = self.last
        assert len(x) == 1
        incoming = NS(norm=self, out_proj=lambda rows: (flow.linear(rows), None))
        a, b = [torch.zeros((4, 32, 128), dtype=x.dtype) for _ in range(2)]
        actual = self.execute(incoming, x, z, a, 1)
        assert len(self.calls) == 17 and not self.triton
        binding.disable(self.layer)
        reference = self.execute(incoming, x, z, b, 1)
        assert len(self.calls) == 17 and self.triton == [1]
        assert torch.equal(a, b) and torch.equal(actual, reference)
        return dict(rows=4, live=1, zero_tail=True, disabled_reached_triton=True,
                    core=digest(a), projection=digest(actual))


@torch.no_grad()
def main(root, folder):
    assert __debug__
    torch.set_num_threads(1)
    req = single.req
    route = single.dispatch.install(req)
    classes, buffers = flow.verify_worker(root)
    state = req.modules(root / "io")["candidate"]
    meta = read(req.GDN / "evidence" / ARCH / "ascendc.json")["live"]
    gate = req.build(req.GDN / "bridge" / ARCH, root, "live", meta)
    flatten = req.indexer()
    provide = flow.sources.variants(root)["original"]
    recurrent = flow.chain.consumer.module(root, False)
    split, conv = flow.chain.splitters(root), flow.chain.conv.build(root)
    sources = {}
    a, b = entries(root, sources)
    native = {n: backends.upstream(root, n, sources) for n in (1, 64)}
    model_root = root / "units"
    model_root.mkdir()
    units = backends.vector(model_root, sources, flow.load)
    ref, trial = Consumer(a, native), Consumer(b, native, units)
    variants = {}
    for label, op in (("original", ref), ("vector", trial)):
        engine = flow.Engine(False, (provide, recurrent, op, conv, split))
        with patch.object(req, "project", flow.gate_input), patch.object(flow, "entry", lambda: op.execute):
            result = single.run(classes["single"], buffers, state, gate, flatten, True, engine)
        rows = result["recurrence"]["steps"]
        assert len(rows) == 16 and [r["offset"] for r in rows] == [0, *range(64, 79)]
        for i, (row, ext) in enumerate(zip(rows, result["steps"], strict=True)):
            assert row["selected"] == ext["channel"] and row["projected"] == ext["output"]
            assert row["consumed"] == (rows[i-1]["selected"] if i else None)
        variants[label] = result
        print(label, [r["selected"] for r in rows], flush=True)
        (folder / f"{label}.json").write_text(json.dumps(result, indent=2) + "\n")
    assert route["calls"][:16] == route["calls"][16:] and len(route["calls"]) == 32
    assert ref.triton == [64] + [1]*15 and not trial.triton
    assert [r["n"] for r in trial.calls] == ref.triton
    assert trial.counts["aiv_tasks"] == 158 and trial.counts["written_elements"] == 79*4096
    left, right = variants.values()
    checkpoints = {}
    for name, result in variants.items():
        rows = result["recurrence"]["steps"]
        checkpoints[name] = [r for r in rows if r["offset"] in (73, 74)]
    fields = ("input", "consumed", "seed", "qkvz", "conv", "history", "readout", "state",
              "norm", "projected", "selected")
    mismatch = next((dict(offset=x["offset"], field=k, original=x[k], vector=y[k])
                     for x, y in zip(left["recurrence"]["steps"], right["recurrence"]["steps"], strict=True)
                     for k in fields if x[k] != y[k]), None)
    report = dict(arch=ARCH, equal_request=left == right, first_difference=mismatch, device_compile=False,
                  device_execution=False, signatures=list(trial.calls), counts=dict(trial.counts),
                  sources=sources, triton_calls=ref.triton, positions=checkpoints)
    report["padded"] = trial.padded()
    (folder / "feedback.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    assert left == right, mismatch


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[2]))
