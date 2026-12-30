# SPDX-License-Identifier: MIT
"""Check the A2 vector launch against the same original 58304-byte kernel."""
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

import torch
import units

HERE = Path(__file__).resolve().parent
RESERVE = HERE.parent
sys.path.insert(0, str(RESERVE / "native"))
import native
sys.path.insert(0, str(RESERVE))
import check as replay

emit, bridge = native.emit, replay.bridge
ARCH, SHAPES = native.ARCH, (("prefill", 64), ("decode", 1))
ATTRIBUTE = "tl.gdn_norm_16x128_vector"
GENERATED = RESERVE / "evidence/generated"


def apply_delta(root, name):
    subprocess.run(["git", "apply", "--unidiff-zero", "--whitespace=error", HERE / name],
                   cwd=root, check=True)


def stage(root, out, prior, report):
    tile = replay.ARCHIVE / ARCH / "tile.json"
    assert emit.sha(tile) == prior["tile_sha256"]
    manifest = json.loads(tile.read_text())
    meta = dict(release=emit.RELEASE, version=manifest["version"])
    tl, old, _ = emit.prepare(root, out, meta)
    assert all(manifest[k] == v for k, v in meta.items())
    # Preserve the verified header and manifest for the original CPU bridge.
    base = root / "base"
    (base / emit.HEADER).parent.mkdir(parents=True)
    for name in (emit.HEADER, "scale.inc", emit.LICENSE.name):
        shutil.copyfile(out / name, base / name)
    shutil.copyfile(tile, base / "tile.json")
    for label, _ in SHAPES:
        shutil.copyfile(replay.ARCHIVE / f"{label}.cc", base / f"{label}.cc")

    files = native.acquire(root, prior)
    src = root / "tilelang"
    apply_delta(src, "vector.patch")
    allowlist = units.install(src)
    assert {k: v["sha256"] for k, v in prior["kernels"].items()} == units.PINS
    report.update(allowlist=emit.sha(allowlist), original=meta,
                  codegen_h=emit.sha(src / "src/target/codegen_ascend.h"),
                  patches={p.name: emit.sha(p) for p in sorted(HERE.glob("*.patch"))})
    return tl, old, files, base


def launch(code):
    blocks, = re.findall(r"main_kernel<<<([0-9]+), nullptr, stream>>>", code)
    assert code.count("<<<") == 1
    if 'extern "C" __global__ __vector__ void main_kernel(' in code:
        assert "KERNEL_TASK_TYPE" not in code and "GetSubBlockIdx" not in code
        per_block, cube = 1, 0
    else:
        assert 'extern "C" __global__ __aicore__ void main_kernel(' in code
        assert code.count("KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);") == 1
        per_block, cube = 2, 1
    return dict(blocks=int(blocks), vectors_per_block=per_block,
                planned_aiv=int(blocks) * per_block, planned_aic=int(blocks) * cube)


def verify_unit(mixed, vector, tokens):
    # An independent comparison oracle. Neither translation unit is edited.
    expected = mixed
    for before, after in (
        ("__global__ __aicore__", "__global__ __vector__"),
        ("  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n", ""),
        ("  auto cid = AscendC::GetBlockIdx();\n  if ASCEND_IS_AIV {\n    cid = cid / 2;\n  }",
         "  const auto gdn_task = AscendC::GetBlockIdx();\n  auto cid = gdn_task / 2;"),
        ("auto vid = AscendC::GetSubBlockIdx();", "auto vid = gdn_task % 2;"),
        (f"main_kernel<<<{tokens},", f"main_kernel<<<{tokens * 2},"),
    ):
        assert expected.count(before) == 1
        expected = expected.replace(before, after)
    assert vector == expected, "unexpected change outside the reviewed task mapping"
    old, new = launch(mixed), launch(vector)
    assert old["blocks"] == tokens and new["blocks"] == 2 * tokens
    assert old["planned_aiv"] == new["planned_aiv"] == 2 * tokens
    return old, new


def vector_lower(tl, kernel, tokens):
    fn = kernel.build(tokens).with_attr(native.ATTRIBUTE, 1).with_attr(ATTRIBUTE, 1)
    with (patch("tilelang.utils.target.check_npu_availability", return_value=True) as select,
          tl.tvm.transform.PassContext(opt_level=3, config=kernel.PASS_CONFIGS)):
        result = tl.lower(fn, target="ascendc", platform="A2",
                          enable_device_compile=False, enable_host_codegen=False)
        assert select.called and int(result.device_mod["main"].attrs[ATTRIBUTE]) == 1
    return result


def verify_fallback(root, tl, report):
    # Same four BF16 arguments, layout, flags and launch. Only epsilon differs.
    text = (root / "kernel.py").read_text()
    original = "T.tile.add(norm, norm, 1e-6)"
    assert text.count(original) == 1
    path = root / "changed_epsilon.py"
    path.write_text(text.replace(original, "T.tile.add(norm, norm, 2e-6)"))
    spec = importlib.util.spec_from_file_location("gdn_epsilon_guard", path)
    other = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = other
    spec.loader.exec_module(other)
    result = vector_lower(tl, other, 1)
    expected = (root / "decode.cc").read_text()
    assert expected.count("1.000000e-06f") == 1
    assert result.kernel_source == expected.replace("1.000000e-06f", "2.000000e-06f")
    report["same_layout_fallback"] = launch(result.kernel_source)


def generate(root, out, tl, old, files, prior, report, checkpoint):
    handle, build = native.compile_plugin(root, files, tl, report, checkpoint)
    assert handle
    ffi = tl.tvm._ffi
    stock = ffi.get_global_func(native.TARGET)
    seen = []

    def invoke(mod, target, platform_name):
        seen.append(mod["main"])
        return build(mod, target, platform_name)

    ffi.register_func(native.TARGET, invoke, override=True)
    try:
        for label, tokens in SHAPES:
            checkpoint("lowering " + label)
            prev = prior["kernels"][label]
            before = native.lower(tl, old, root, GENERATED, label, tokens, prev["sha256"], True)
            captured = native.describe(seen[-1])
            assert captured["layout"] == before["layout"]
            artifact = vector_lower(tl, old, tokens)
            source, script = out / f"{label}.cc", out / f"{label}.tir"
            source.write_bytes(artifact.kernel_source.encode())
            script.write_text(artifact.device_mod.script())
            assert int(seen[-1].attrs[ATTRIBUTE]) == 1
            assert native.describe(seen[-1]) == native.describe(artifact.device_mod["main"]) == captured
            mixed, vector = verify_unit((root / source.name).read_text(), source.read_text(), tokens)
            report["kernels"][label] = dict(sha256=emit.sha(source), tir_sha256=emit.sha(script),
                tokens=tokens, previous_sha256=before["sha256"], layout=before["layout"],
                mixed=mixed, vector=vector)
        checkpoint("checking an unapproved function")
        verify_fallback(root, tl, report)
        assert len(seen) == 5
        report["native_calls"] = len(seen)
    finally:
        ffi.register_func(native.TARGET, stock, override=True)


class ConsumerNorm(replay.Norm):
    def forward_oot(self, x, z, out):
        self.output = super().forward_oot(x, z, out)
        return self.output


def build_replay(base, folder, tmp, kernels):
    # Copy only the CPU headers. Keep their relative includes so the same
    # checked arithmetic, TBuf, packed-Z, and output observers run in both modes.
    tmp.mkdir()
    cpu = tmp / "cpu"
    gdn = RESERVE.parents[3]
    for path in ("ascendc", "request/norm/tile", "request/norm/tile/repeat",
                 "request/norm/tile/compact", "request/norm/tile/scratch"):
        (cpu / path).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(gdn / path / "replay.h", cpu / path / "replay.h")
    apply_delta(cpu, "replay.patch")

    # Supply actual launch constants to replay.h before it enters the task loop.
    # reserve/observe.h includes this file through the existing -I tmp flag.
    header = []
    for label, tokens in SHAPES:
        path = folder / f"{label}.cc"
        assert emit.sha(path) == kernels[label]["sha256"]
        spec = launch(path.read_text())
        header.extend([f"#if NORM_TOKENS == {tokens}",
                       f"#define GDN_LAUNCH_BLOCKS {spec['blocks']}",
                       f"#define GDN_AIV_PER_BLOCK {spec['vectors_per_block']}", "#endif"])
    header.append('#include "cpu/request/norm/tile/scratch/replay.h"')
    (tmp / "replay.h").write_text("\n".join(header) + "\n")
    with patch.object(bridge, "_compile", replay.compiler(folder, kernels)):
        return ConsumerNorm(bridge.build(base, tmp))


@torch.no_grad()
def compare(root, out, base, prior, report):
    bindings = {name: dict(sha256=item["sha256"],
                           baseline_sha256=prior["kernels"][name]["baseline_sha256"])
                for name, item in report["kernels"].items()}
    before = build_replay(base, root, root / "previous", prior["kernels"])
    after = build_replay(base, out, root / "candidate", bindings)
    steps = []
    assert [item["offset"] for item in prior["steps"]] == [0, *range(64, 79)]
    for old in prior["steps"]:
        off = old["offset"]
        inp = Path("inputs") / f"gdn-readouts-{ARCH}" / f"x-{off}.bf16"
        x = torch.frombuffer(bytearray(inp.read_bytes()), dtype=torch.bfloat16).view(
            64 if off == 0 else 1, 32, 128)
        assert replay.digest(x) == old["x"]
        left, a = replay.consume(x, off, before, "rne")
        right, b = replay.consume(x, off, after, "rne")
        assert a == b and a["norm"] == old["norm"] and before.traffic == after.traffic
        assert before.output.numel() == after.output.numel() == x.numel()
        assert torch.equal(before.output.view(torch.int16), after.output.view(torch.int16))
        assert torch.equal(left.view(torch.int16), right.view(torch.int16))
        steps.append(dict(offset=off, x=a["x"], norm=a["norm"], projected=a["projected"],
                          selected=a["selected"], archived_projection_match=a["projected"] == old["projected"]))
    assert dict(before.totals) == dict(after.totals) == prior["counts"]
    tasks = after.totals["aiv_tasks"]
    assert tasks == 158 and after.totals["written_elements"] == 79 * 4096
    plan = {}
    for mode in ("mixed", "vector"):
        plan[mode] = {key: sum(report["kernels"][label][mode][key] * count
                               for label, count in (("prefill", 1), ("decode", 15)))
                      for key in ("planned_aiv", "planned_aic")}
        assert plan[mode]["planned_aiv"] == tasks
    assert plan["mixed"]["planned_aic"] == 79 and plan["vector"]["planned_aic"] == 0
    report.update(steps=steps, counts=after.totals, aiv_replayed=tasks, ub_bytes=58304,
                  launches=len(steps), source_plan=plan)


def main(root, out):
    out.mkdir(exist_ok=True)
    record = RESERVE / "evidence" / ARCH / "reserve.json"
    prior = json.loads(record.read_text())
    prev = json.loads((RESERVE / "native/evidence" / ARCH / "native.json").read_text())
    assert prior["arch"] == prev["arch"] == ARCH and prev["prior"] == emit.sha(record)
    assert prior["release"] == emit.RELEASE and prev["stage"] == "verified"
    report = dict(arch=ARCH, prior=emit.sha(record), sources=native.SOURCES, kernels={},
                  attribute=ATTRIBUTE, device_compile=False, device_timing=False,
                  device_schedule_verified=False)

    def checkpoint(stage):
        report["stage"] = stage
        (out / "vector.json").write_text(json.dumps(report, indent=2) + "\n")
        print(stage, flush=True)

    checkpoint("staging original and opt-in sources")
    tl, old, files, base = stage(root, out, prior, report)
    generate(root, out, tl, old, files, prior, report, checkpoint)
    assert report["libs"] == prev["libs"] and report["abi"] == prev["abi"]
    checkpoint("replaying 79 rows through the original projection")
    compare(root, out, base, prior, report)
    checkpoint("verified")


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[1]).resolve())
