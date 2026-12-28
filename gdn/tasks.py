"""Replay the pinned xLLM builder's control flow and copies, without device math."""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
from pathlib import Path
import platform
import re
import sys

HERE = Path(__file__).resolve().parent
SOURCE = "examples/xllm_kernels/fused_gdn_gating.py"
PATCH = HERE / "tilelang-tasks.patch"
CORES = 48  # detect_vec_core_num's fallback, not a hardware measurement


def patched(source):
    # Apply these two exact pinned hunks in memory, with no offset or fuzz.
    lines = source.splitlines(keepends=True)
    hunks = re.split(r"^@@ -(\d+),(\d+) \+\d+,\d+ @@\n", PATCH.read_text(), flags=re.M)
    assert len(hunks) == 7
    for start, count, data in (hunks[4:7], hunks[1:4]):
        at = int(start) - 1
        old = lines[at:at + int(count)]
        hunk = data.splitlines(keepends=True)
        assert old == [s[1:] for s in hunk if s.startswith((" ", "-"))]
        lines[at:at + len(old)] = [s[1:] for s in hunk if s.startswith((" ", "+"))]
    return "".join(lines)


class ControlFlow(ast.NodeTransformer):
    """Use Python iteration and branches for the DSL's structural constructs."""

    def visit_With(self, node):
        item, = node.items
        call = item.context_expr
        kind = call.func.attr
        if kind == "If":
            then, *other = node.body
            return self.generic_visit(ast.If(call.args[0], then.body, other[0].body if other else []))
        self.generic_visit(node)
        if kind == "Kernel":
            return ast.For(item.optional_vars, call, node.body, [])
        assert kind == "Scope"
        return node.body

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Call) and ast.unparse(node.value.func).startswith("T.tile."):
            return None
        return node


def builder(source):
    # Retain the actual JIT factory, specialization and runtime chunk math.
    code = source[source.index("DEFAULT_NUM_HEADS ="):source.index("def _torch_fused_gdn_gating(")]
    tree = ControlFlow().visit(ast.parse(code))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            node.decorator_list.clear()
    return compile(ast.fix_missing_locations(tree), SOURCE, "exec")


class Region:
    def __init__(self, name, rows, first=0):
        self.name, self.rows, self.first = name, rows, first

    def __getitem__(self, index):
        return Region(self.name, 1, index[0] if isinstance(index, tuple) else index)


class Trace:
    serial = staticmethod(range)
    if_then_else = staticmethod(lambda condition, yes, no: yes if condition else no)
    alloc_shared = alloc_ub = staticmethod(lambda shape, dtype: Region("ub", shape[0]))

    def __init__(self):
        self.coverage = {name: [] for name in ("a", "b", "g", "beta")}
        self.tasks = self.idle = self.reads = self.replicas = self.signals = 0

    def Kernel(self, blocks, is_npu):
        for cid in range(blocks):
            for vid in range(self.vec_num):
                self.weights, self.pending = [], None
                start = len(self.coverage["g"])
                yield cid, vid
                assert self.pending is None and self.weights == ["A_log", "dt_bias"]
                self.tasks += 1
                self.idle += start == len(self.coverage["g"])
                self.reads += len(self.weights)

    def notify(self, event):
        assert self.pending is None
        self.pending = event
        self.signals += 1

    def wait(self, event):
        assert self.pending == event
        self.pending = None

    def copy(self, src, dst):
        if src.name in ("A_log", "dt_bias"):
            self.weights.append(src.name)
        elif src.name == dst.name == "ub":
            self.replicas += 1
        else:
            gm, ub = (src, dst) if src.name != "ub" else (dst, src)
            self.coverage[gm.name].extend(range(gm.first, gm.first + ub.rows))


def replay(code, batch, capacity, rows, heads):
    trace = Trace()
    env = dict(T=trace, detect_vec_core_num=lambda: CORES,
               mte2_wait_mte3=trace.wait, mte3_notify_mte2=trace.notify)
    exec(code, env)
    trace.vec_num = env["VEC_NUM"]
    kernel = env["fused_gdn_gating_kernel_jit"](batch, capacity, heads)
    plan = inspect.getclosurevars(kernel).nonlocals
    args = [Region(name, capacity) for name in ("A_log", "a", "b", "dt_bias", "g", "beta")]
    kernel(*args, rows, 1.0, 20.0)
    for positions in trace.coverage.values():
        assert positions == list(range(rows))  # Detect skips, duplicates and writes into spare capacity.
    assert trace.tasks == plan["task_num"] == plan["cubecore_block_num"] * trace.vec_num
    assert trace.replicas == trace.reads * plan["rows_per_iter"]
    return dict(blocks=plan["cubecore_block_num"], tasks=trace.tasks, idle_tasks=trace.idle,
                rows_per_iter=plan["rows_per_iter"], bulk=plan["use_bulk_dma"],
                weight_row_reads=trace.reads, ub_row_copies=trace.replicas, event_pairs=trace.signals)


def main(root, output):
    if not __debug__:
        raise RuntimeError("validation requires Python assertions")
    pinned = json.loads((HERE / "sources.json").read_text())["tilelang"]
    source = (root / SOURCE).read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    assert digest == pinned["sha256"][SOURCE]
    before, after = builder(source.decode()), builder(patched(source.decode()))
    cases = []
    for batch, capacity, rows, heads in (
        (64, 64, 64, 32), (65, 65, 65, 32), (1, 1, 1, 32), (16, 16, 16, 24),
        (64, 129, 17, 32), (64, 129, 129, 32), (64, 262144, 4097, 32),
    ):
        baseline = replay(before, batch, capacity, rows, heads)
        candidate = replay(after, batch, capacity, rows, heads)
        for field in ("bulk", "rows_per_iter", "event_pairs"):
            assert candidate[field] == baseline[field]
        assert candidate["tasks"] - candidate["idle_tasks"] == baseline["tasks"] - baseline["idle_tasks"]
        assert candidate["idle_tasks"] <= baseline["idle_tasks"]
        if capacity == 262144:
            assert candidate == baseline and candidate["event_pairs"] > 0
        if capacity == 64:
            assert candidate["tasks"] == 2 and candidate["idle_tasks"] == 0
            assert candidate["weight_row_reads"] < baseline["weight_row_reads"]
        cases.append(dict(batch_size=batch, compile_max_batch=capacity, num_batches=rows,
                          heads=heads, baseline=baseline, candidate=candidate))
    report = dict(arch=platform.machine(), revision=pinned["rev"], source_sha256=digest,
                  patch_sha256=hashlib.sha256(PATCH.read_bytes()).hexdigest(),
                  simulated_vector_cores=CORES, cases=cases)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(cases[0]))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
