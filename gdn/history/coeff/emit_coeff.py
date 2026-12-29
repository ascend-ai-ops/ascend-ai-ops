"""Check grouped UB reads in the actual A2 compiler output, against the archived single-write run."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from emit import CALLER, KERNEL, PATCH, PATCHED_SHA, RAW_SHA, emit, prepare, sha
from first.emit_first import archive

BASE = HERE.parent / "generated"
COEFF = HERE / "coeff.patch"
ALL = "AscendC::PipeBarrier<PIPE_ALL>();"


def generate(root, output):
    prepare(root)
    subprocess.run(["git", "apply", "--unidiff-zero", PATCH], cwd=root, check=True)
    assert {path: sha((root / path).read_bytes()) for path in RAW_SHA} == PATCHED_SHA
    subprocess.run(["git", "apply", "--unidiff-zero", COEFF], cwd=root, check=True)
    patched = {path: sha((root / path).read_bytes()) for path in RAW_SHA}
    assert patched[CALLER] == PATCHED_SHA[CALLER] and patched[KERNEL] != PATCHED_SHA[KERNEL]
    return emit(root, output, "candidate"), patched


def group(code):
    # The only 16-trip loop is the four-row scaling group. End at the
    # matching brace so subsequent event waits are part of the comparison.
    loop, = re.finditer(r"for \(int32_t (\w+) = 0; \1 < 16; \+\+\1\) \{", code)
    depth = 1
    for end in range(loop.end(), len(code)):
        depth += (code[end] == "{") - (code[end] == "}")
        if depth == 0:
            return loop[1], code[loop.end():end], (code[:loop.end()], code[end:])
    raise ValueError("unterminated coefficient loop")


def inspect_group(var, body):
    # Compare the order of the actual loads and consumers, not their total
    # number alone. The old emitter reuses the same name in separate scopes.
    reads, rows, order = [], [], []
    for line in body.splitlines():
        line = line.strip()
        if line in ("", "{", "}"):
            continue
        if line == ALL:
            order.append("barrier")
            continue
        read = re.fullmatch(r"(?:float|auto) (\w+) = coeff_ub\.GetValue\((.+)\);", line)
        if read:
            reads.append((read[1], read[2]))
            order.append("read")
            continue
        mul = re.fullmatch(r"AscendC::Muls\(k_ub\[(.+?)\], k_ub\[\1\], (\w+), 128\);", line)
        if not mul:
            raise ValueError(f"unexpected coefficient operation: {line}")
        rows.append((mul[2], mul[1]))
        order.append("mul")

    def offsets(ops):
        return [re.sub(r"[()\s]", "", index) for _, index in ops]

    assert offsets(reads) == [f"{var}*4", *(f"{var}*4+{i}" for i in (1, 2, 3))]
    assert offsets(rows) == [f"{var}*512", *(f"{var}*512+{i}" for i in (128, 256, 384))]
    assert [r[0] for r in reads] == [r[0] for r in rows]
    return dict(order=order, reads=reads, rows=rows, locals=len({r[0] for r in reads}))


def ub_ranges(code):
    intervals = {}
    for name, size in (("coeff_ub", 64), ("k_ub", 8192)):
        offset, = re.findall(rf"auto {name} = ascend_ub\.GetWithOffset<float>\({size}, (\d+)\);", code)
        intervals[name] = [int(offset), int(offset) + size * 4]
    a, b = sorted(intervals.values())
    assert a[1] <= b[0]
    return intervals


def main(output):
    if not __debug__ or hasattr(torch, "npu"):
        raise RuntimeError("use the CPU-only history environment with assertions enabled")
    output.mkdir(exist_ok=True, parents=True)
    baseline = archive()  # Checks platform, wheel, pinned sources and both archived files.
    old = baseline["candidate"]
    with tempfile.TemporaryDirectory() as tmp:
        new, patched = generate(Path(tmp), output)
    before, after = [(folder / "candidate.cc").read_text() for folder in (BASE, output)]
    old_tir, new_tir = [(folder / "candidate.tir").read_text() for folder in (BASE, output)]
    old_var, old_body, old_rest = group(before)
    new_var, new_body, new_rest = group(after)
    assert old["shape"] == new["shape"] and old["options"] == new["options"] == {"single_history": True}
    assert old["launch"] == new["launch"] == "2" and old["ratio_1_2"] and new["ratio_1_2"]
    shape = new["shape"]
    chunks = shape["L"] // shape["C"]
    groups = shape["C"] // (2 * 4)
    assert chunks == 8 and groups == 16
    iterations = int(new["launch"]) * 2 * chunks * groups

    def count(body):
        sites = body.count(ALL)
        return dict(per_group=sites, per_chunk_per_aiv=sites * groups, total=sites * iterations)

    counts = dict(baseline=count(old_body), candidate=count(new_body))
    print("coefficient PIPE_ALL", counts, new_body, sep="\n", flush=True)
    base_ops = inspect_group(old_var, old_body)
    new_ops = inspect_group(new_var, new_body)
    checks = dict(
        coefficient_schedule=(base_ops["order"] == ["barrier", "read", "mul"] * 4
                              and new_ops["order"] == ["barrier"] + ["read"] * 4 + ["mul"] * 4
                              and new_ops["locals"] == 4),
        tir_explicit_barrier=(new_tir.count('T.ascend_pipe_barrier("ALL")')
                              == old_tir.count('T.ascend_pipe_barrier("ALL")') + 1),
        tir_muls=old_tir.count("T.ascend_muls(") == new_tir.count("T.ascend_muls(") == 5,
        outside_group_unchanged=old_rest == new_rest,
        same_ub_ranges=ub_ranges(before) == ub_ranges(after),
        same_copies_and_events=all(old[k] == new[k] for k in ("copy_sites", "cross_core_sites")),
        fewer_barriers=counts["baseline"]["total"] == 2048 and counts["candidate"]["total"] == 512,
    )
    report = {k: baseline[k] for k in ("arch", "repo", "rev", "version", "platform", "device_compile", "raw_sha256")}
    report.update(history_patch_sha256=baseline["patch_sha256"], patch_sha256=sha(COEFF.read_bytes()),
                  patched_sha256=patched, baseline_sha256=old["sha256"], baseline_tir_sha256=old["tir_sha256"],
                  candidate=new, ub_byte_intervals=ub_ranges(after), barrier_counts=counts,
                  group_iterations=iterations, baseline_operations=base_ops, candidate_operations=new_ops, checks=checks)
    (output / "coeff.json").write_text(json.dumps(report, indent=2) + "\n")
    assert all(checks.values()), checks


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
