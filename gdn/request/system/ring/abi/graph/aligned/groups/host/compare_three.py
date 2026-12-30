# SPDX-License-Identifier: Apache-2.0
"""Time the actual two host submissions on the upstream three-group path."""
import ast
from contextlib import ExitStack
from copy import copy
from hashlib import sha1, sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
HOST = HERE.parents[1] / "host"
sys.path[:0] = [str(HERE.parent), str(HOST / "original"), str(HOST)]
from group_source import stage, base, HYBRID
import compare as single
from compare import host, fixture, torch, triton

UPDATE = "vllm_ascend/ops/triton/mamba/graph_state.py"
POS, PAGES = 128, [11, 13, 17]


def load_helpers():
    # Reuse the tested case construction without importing the interpreter.
    path = HERE.parent / "replay.py"
    tree = ast.parse(path.read_bytes())
    fixture.req.extract(path, fixture.dispatch._select(tree, "make_case", "publish", "verify"), globals())


def graph_writer(root, receipt):
    url = f"https://raw.githubusercontent.com/vllm-project/vllm-ascend/{base.src.ASCEND}/{UPDATE}"
    raw = subprocess.check_output(["curl", "-q", "-fsS", "--max-time", "35", "--retry", "2", url])
    assert sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == receipt["updater_blob"]
    # Route CPU tensors through the original batched JIT branch. Only cold
    # pointer-table setup needs an unpinned CPU allocation on this runner.
    src = raw.decode()
    for old, new in (('if device.type == "cpu":', 'if device.type == "meta":'),
                     ('pin_memory=True', 'pin_memory=False')):
        assert src.count(old) == 1
        src = src.replace(old, new)
    path = root / UPDATE
    path.write_text(src)
    assert "PAD_SLOT_ID = -1\n" in (root / base.UTILS).read_text()
    with patch.dict(sys.modules, {"vllm.triton_utils": NS(tl=base.src.tl, triton=triton),
                                  "vllm.v1.attention.backends.utils": NS(PAD_SLOT_ID=-1)}):
        return base.src._module("_three_graph_writer", path)


def originals(candidate, root):
    # Restore every measured method from the original source. Keep only the
    # extra names required by the common AST loader. No original calls them.
    shutil.copytree(candidate, root)
    for folder, delta in ((HERE.parent, "three.patch"), (HERE.parents[1], "aligned.patch"),
                          (HERE.parents[2], "builder.patch")):
        subprocess.run(["git", "apply", "--reverse", folder / delta], cwd=root, check=True)
    pins = {base.BUILDER: base.PIN["original"][base.BUILDER], HYBRID: fixture.joined.PIN["original"][HYBRID]}
    for file, expected in pins.items():
        assert sha256((root / file).read_bytes()).hexdigest() == expected
    path = root / base.BUILDER
    raw = path.read_text()
    tree = ast.parse(raw)
    builder, = fixture.dispatch._select(tree, "AscendGDNAttentionMetadataBuilder")
    lines = raw.splitlines(True)
    lines.insert(builder.end_lineno, "\n    def try_prepare_aligned_single(self, *args):\n        raise AssertionError\n")
    path.write_text("".join(lines) + "\n_JOIN_ALIGNED_GDN = True\n_JOIN_THREE_GDN = False\n_SINGLE_GDN_GRAPH_INPUTS = True\n")
    with (root / HYBRID).open("a") as f:
        f.write("\nclass _PreparedGDNBatch(MambaHybridAttnMetadata):\n    pass\n")
    return pins


def observe(self, x, y, z, stream, function, packed, metadata, enter, leave, *values):
    c, tag = self.case, self.tag
    assert stream == 0 and not enter.calls and not leave.calls
    shapes = [[list(t.shape), str(t.dtype)] for t in values if isinstance(t, torch.Tensor)]
    c.events.append(dict(name=tag, grid=[x, y, z], tensors=shapes))
    ctx, b = c.ctx, c.args[0]
    if tag == "followers":
        assert (x, y, z) == (2, 1, 1)
        pointers, actual, rows, width, stride, column, pad, clear, value, block = values
        assert (actual, rows, width, stride, column, pad, clear, value, block) == (1, 1, 1, 1, 1, 0, 0, -1, 256)
        assert pointers is c.owners[0].graph_state_updater._pointers
        for i, row in enumerate(pointers.tolist(), 1):
            src, dst = ctx.aligned_state_indices[i], c.buffers[i][0]
            assert row == [src.data_ptr(), dst.data_ptr(), 0]
            dst.numpy()[0] = src.item() if src.numel() == 1 else src[0, 0].item()
        return
    if tag == "gather":
        assert (x, y, z) == (1, 3, 1)
        ptrs, seq, aligned, stride, step, n, maximum, slots, block = values
        assert (stride, step, n, maximum, slots, block) == (256, 1, 1, 4, 1, 128)
    else:
        assert tag == "three" and (x, y, z) == (1, 1, 1)
        ptrs, seq, query, aligned, first, bounds, lengths, second, third, maximum, block = values
        assert (maximum, block) == (4, 128) and query is b.query_start_loc
    assert aligned is ctx.aligned_state_indices and ptrs is ctx.aligned_index_block_table_ptrs and seq is b.seq_lens
    assert ptrs.tolist() == [c.tables[i].data_ptr() for i in c.ids]
    col = (seq.item() - 1) // block
    assert col == 1
    pages = [c.tables[i][0, col].item() for i in c.ids]
    assert pages == PAGES
    aligned.numpy()[:, 0, 0] = pages
    if tag == "three":
        for i, t in enumerate((first, second, third)):
            assert t is c.buffers[i][0]
            t.numpy()[0] = pages[i]
        assert bounds is c.buffers[0][1] and lengths is c.buffers[0][2]
        start, end = query.tolist()
        bounds.numpy()[:2] = (start, end)
        lengths.numpy()[:2] = (start, end - start)


def invoke(c):
    return c.state.prepare_attn(*c.args)[c.names[0][0]]


def check(c, prior):
    c.events = []
    publish(c, POS, PAGES)
    with patch.object(host.Target, "run", observe), fixture.Writes([v for group in c.buffers for v in group]) as writes:
        meta = c.state.prepare_attn(*c.args)
    result = verify(c, meta, POS, PAGES)
    assert result == prior["variants"]["candidate"][1]["output"]
    assert writes.counts == ({} if c.enabled else {"copy_": 3, "sub": 1}), writes.counts
    assert [e["name"] for e in c.events] == list(c.kernels)
    reference = prior["launches"][1] if c.enabled else prior["baseline_launches"]["gather"][1]
    assert c.events[0]["tensors"] == reference["tensors"]
    for cache, target in c.targets.values():
        assert list(cache.values()) == [target]
    return dict(result=result, jit=c.events, host_writes=dict(writes.counts))


@torch.inference_mode()
def main(work, out):
    arch = platform.machine()
    assert __debug__ and version("triton-ascend") == "3.6.0.post3" and os.environ["TRITON_INTERPRET"] == "0"
    torch.set_num_threads(1)
    receipt = HERE.parent / "evidence" / arch / "groups.json"
    prior = json.loads(receipt.read_bytes())
    assert prior["all_steps_match"] and prior["arch"] == arch
    load_helpers()
    target = host.GPUTarget("npu", "Ascend910B2", 0)
    driver = NS(active=NS(get_current_device=lambda: 0, get_current_stream=lambda device: 0,
                          get_current_target=lambda: target))
    with ExitStack() as stack:
        stack.enter_context(patch.object(host.jit, "driver", driver))
        stack.enter_context(patch.object(torch, "npu", NS(is_current_stream_capturing=lambda: False), create=True))
        stack.enter_context(patch.object(triton.compiler, "CompiledKernel", host.Target))
        stack.enter_context(patch.object(host, "invoke", invoke))
        root = work / "joined"
        ops, align = stage(root)
        assert all(sha256((root / f).read_bytes()).hexdigest() == s for f, s in prior["staged_sha256"].items())
        restored = originals(root, work / "original")
        writer = graph_writer(root, prior)
        data, trees = fixture.restore(), fixture.sources()
        assert data.prior == prior["prior"]
        cases, checks, profiles = {}, {}, {}
        for label, enabled in (("original", False), ("joined", True)):
            case = make_case(work / label, ops, align, trees, data, prior["plan"], writer.GDNGraphStateUpdater, enabled)
            cases[label] = case
            if not enabled:
                assert "_PreparedGDNBatch" not in case.state.prepare_attn.__code__.co_names
                assert "_SINGLE_GDN_GRAPH_INPUTS" not in case.backend.AscendGDNAttentionMetadataBuilder.build.__code__.co_names
            case.kernels = (dict(three=ops._aligned_three_gdn_graph) if enabled else
                            dict(gather=align._aligned_indices_kernel, followers=writer._graph_state_kernel))
            case.targets = {tag: host.install(fn, case, tag, stack) for tag, fn in case.kernels.items()}
            checks[label] = check(case, prior)
            host.window(case, 32)
            profiles[label] = host.profile(case)
        pointers = cases["original"].owners[0].graph_state_updater._pointers
        samples = single.paired(cases)
        for label, c in cases.items():
            assert check(c, prior) == checks[label]
        assert pointers is cases["original"].owners[0].graph_state_updater._pointers
    runs = samples["runs"]
    orders = [median(row["original"]["cpu_ns"] - row["joined"]["cpu_ns"] for row in runs[i::2]) for i in (0, 1)]
    result = dict(arch=arch, target=target.arch, torch=torch.__version__, backend=version("triton-ascend"),
                  source_sha256=sha256(receipt.read_bytes()).hexdigest(), restored=restored, checks=checks,
                  profiles=profiles, order_savings_ns=orders, warmup=32, device_execution=False,
                  timed_target="empty", original_leader_writes="synchronous CPU", pointer_cache_reused=True,
                  host_supported=samples["paired"]["cpu_ns"]["wins"] >= 7 and min(orders) > 0, **samples)
    (out / "three.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["paired"]))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[1]))
