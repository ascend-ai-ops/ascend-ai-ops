# SPDX-License-Identifier: MIT
"""Compile the A2 backend and compare the full units with the approved host generation."""
from difflib import unified_diff
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
HOST = HERE.parent
sys.path.insert(0, str(HOST))
import check_host as host

ARCH, SHAPES, vector, sha = host.ARCH, host.SHAPES, host.vector, host.sha
GENERATED = HOST / "evidence/generated"
DELTA = HERE / "lifetime.patch"
CUBE = """  AscendC::TBuf<AscendC::TPosition::A2> ascend_l0a;
  pipe.InitBuffer(ascend_l0a, 65536);
  AscendC::TBuf<AscendC::TPosition::B2> ascend_l0b;
  pipe.InitBuffer(ascend_l0b, 65536);
  AscendC::TBuf<AscendC::TPosition::A1> ascend_l1; pipe.InitBuffer(ascend_l1, 524032);
  AscendC::TBuf<AscendC::TPosition::CO1> ascend_l0c; pipe.InitBuffer(ascend_l0c, 131072);
"""
DESTROY = "  pipe.Destroy();\n"
EVENTS = (("MTE2_V", "1", "input_event"), ("V_MTE3", "2", "output_event"))


def pair(kind, event):
    return (f"    AscendC::SetFlag<AscendC::HardEvent::{kind}>({event});\n"
            f"    AscendC::WaitFlag<AscendC::HardEvent::{kind}>({event});\n")


def managed_pair(kind, name):
    return (f"    const auto {name} = pipe.AllocEventID<AscendC::HardEvent::{kind}>();\n"
            + pair(kind, name)
            + f"    pipe.ReleaseEventID<AscendC::HardEvent::{kind}>({name});\n")


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def verify_unit(mixed, generated, tokens):
    label, = [k for k, n in SHAPES if n == tokens]
    reference = (GENERATED / f"{label}.cc").read_bytes().decode()
    plans = host.verify_host(mixed, reference, tokens)
    # Apply the permitted edits to a comparison string, never to the generated file.
    expected = replace_once(reference, CUBE, "")
    expected = replace_once(expected, DESTROY, "")
    tail = "}\n\nvoid main_kernel_tiling()"
    expected = replace_once(expected, tail, DESTROY + tail)
    for kind, literal, name in EVENTS:
        expected = replace_once(expected, pair(kind, literal), managed_pair(kind, name))
    assert generated == expected, f"{label}: unexpected differences in complete source"
    assert generated.count("pipe.InitBuffer(") == generated.count("AscendC::TBuf<") == 1
    assert generated.count("ascend_ub.GetWithOffset") == 14 and generated.count(DESTROY) == 1
    assert generated.count("pipe.AllocEventID<") == generated.count("pipe.ReleaseEventID<") == 2
    markers = ("AscendC::TPipe pipe;", "pipe.InitBuffer(ascend_ub, 58304);", "ascend_ub.GetWithOffset",
               "copy_gm_to_ub", managed_pair("MTE2_V", "input_event"), "Cast(x32", "Cast(result",
               managed_pair("V_MTE3", "output_event"), "copy_ub_to_gm", DESTROY, "void main_kernel_tiling()")
    positions = [generated.index(s) for s in markers]
    assert positions == sorted(positions)
    return plans


def operations(unit, *, managed):
    # Include all views, addressing, loads, arithmetic, barriers, casts and stores.
    body = unit[unit.index("  const auto gdn_task"):unit.index("  }\n", unit.index("copy_ub_to_gm"))]
    for kind, literal, name in EVENTS:
        fragment = managed_pair(kind, name) if managed else pair(kind, literal)
        body = replace_once(body, fragment, "")
    return body.encode()


def update_pins(root, out, old, report):
    name = "vllm_ascend/ops/tilelang/gdn_a2_norm.py"
    target = root / name
    target.parent.mkdir(parents=True)
    shutil.copyfile(host.CONSUMER / "binding.py", target)
    assert sha(target) == report["previous_binding"]
    before = target.read_text()
    after = replace_once(before, "# delivery/evidence/*/delivery.json, manifest.generated.*.vector.sha256",
                         "# lifetime.json, kernels.*.sha256")
    for label, n in SHAPES:
        after = replace_once(after, f'    {n}: "{old["kernels"][label]["sha256"]}",',
                            f'    {n}: "{report["kernels"][label]["sha256"]}",')
    diff = unified_diff(before.splitlines(True), after.splitlines(True), f"a/{name}", f"b/{name}", n=1)
    path = out / "binding.patch"
    path.write_text("".join("\n" if line == " \n" else line for line in diff))
    subprocess.run(["git", "apply", "--whitespace=error", path], cwd=root, check=True)
    assert target.read_bytes() == after.encode()
    report.update(binding_patch=sha(path), binding=sha(target))
    subprocess.run(["git", "apply", "--reverse", path], cwd=root, check=True)
    assert sha(target) == report["previous_binding"]


def main(root, out):
    out.mkdir(exist_ok=True)
    receipt = HOST / "evidence" / ARCH / "host.json"
    prior = json.loads(receipt.read_bytes())
    assert prior["stage"] == "verified" and prior["arch"] == ARCH and prior["patch"] == sha(host.DELTA)
    report = dict(arch=ARCH, host=sha(receipt), host_patch=sha(host.DELTA), patch=sha(DELTA),
                  sources=vector.native.SOURCES, kernels={}, device_compile=False,
                  device_execution=False, device_timing=False, event_execution_verified=False)

    def checkpoint(stage):
        report["stage"] = stage
        (out / "lifetime.json").write_text(json.dumps(report, indent=2) + "\n")
        print(stage, flush=True)

    checkpoint("checking the approved input units and request receipts")
    reserve, old = host.archived(report)
    for key in ("feedback", "vector", "reserve", "previous_binding", "launches"):
        assert report[key] == prior[key], key
    for label, _ in SHAPES:
        assert sha(GENERATED / f"{label}.cc") == prior["kernels"][label]["sha256"]

    checkpoint("staging the two pinned backend units")
    tl, kernel, files, _ = vector.stage(root, out, reserve, report)
    for key in ("allowlist", "original", "codegen_h", "patches"):
        assert report[key] == prior[key] == old[key], key
    source = root / "tilelang"
    assert {p.name: sha(p) for p in files} == old["units"]
    subprocess.run(["git", "apply", "--whitespace=error", host.DELTA], cwd=source, check=True)
    assert {p.name: sha(p) for p in files} == prior["units"]
    subprocess.run(["git", "apply", "--whitespace=error", DELTA], cwd=source, check=True)
    # Reuse the actual builds, lowering, mixed checks and epsilon rejection.
    with patch.object(vector, "verify_unit", verify_unit):
        vector.generate(root, out, tl, kernel, files, reserve, report, checkpoint)
    assert report["units"]["rt_mod_ascend.cc"] == prior["units"]["rt_mod_ascend.cc"]
    for key in ("libs", "abi", "native_calls", "same_layout_fallback"):
        assert report[key] == prior[key], key

    checkpoint("comparing every data operation and preparing binding pins")
    for label, _ in SHAPES:
        item = report["kernels"][label]
        baseline = prior["kernels"][label]
        assert json.loads(json.dumps(item)) == dict(old["kernels"][label], sha256=item["sha256"])
        original = (GENERATED / f"{label}.cc").read_bytes().decode()
        path = out / f"{label}.cc"
        assert sha(path) == item["sha256"] != baseline["sha256"]
        candidate = path.read_bytes().decode()
        data = operations(candidate, managed=True)
        assert data == operations(original, managed=False)
        body = candidate.split(") {\n", 1)[1].split("void main_kernel_tiling()", 1)[0]
        item.update(host_sha256=baseline["sha256"], body_sha256=sha256(body.encode()).hexdigest(),
                    operations_sha256=sha256(data).hexdigest(), ub_bytes=58304, cube_buffers=0,
                    event_pairs=[e[0] for e in EVENTS])
    subprocess.run(["git", "apply", "--reverse", DELTA], cwd=source, check=True)
    assert {p.name: sha(p) for p in files} == prior["units"]
    update_pins(root, out, old, report)
    checkpoint("verified")


if __name__ == "__main__":
    assert __debug__
    vector.torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[1]).resolve())
