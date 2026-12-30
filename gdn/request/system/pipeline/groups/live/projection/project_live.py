# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Pass live migrated GDN readouts to the released adapter and final vector consumer."""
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

from einops import rearrange

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import handoff as live
from handoff import ARCH, consume, fixture, torch, replay
NORM = consume.REQUEST / "norm"
VECTOR = NORM / "tile/reserve/vector"
CO, FINAL = VECTOR / "consumer", VECTOR / "host/lifetime"
sys.path[:0] = [str(HERE), str(CO)]
import aiv
import backends

project = fixture.req.load("live_projection", NORM / "project.py")
GDN = project.GDN
BIND = "vllm_ascend/ops/tilelang/gdn_a2_norm.py"
read, sha = backends.read, backends.digest
prior = HERE.parent / "evidence" / ARCH


def install(work, stage, installed, sources):
    receipt = read(FINAL / "kit/evidence/x86_64/delivery.json")
    manifest = receipt["manifest"]
    spec = manifest["consumer"]
    assert spec["revision"] == project.ASCEND == live.src.ASCEND
    assert GDN == replay.base.ATTENTION and sha(stage / GDN) == spec["upstream"]["original"][GDN]
    old = work / "packed_original" / GDN
    old.parent.mkdir(parents=True)
    shutil.copyfile(stage / GDN, old)
    binding_path = installed / BIND
    binding_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(CO / "binding.py", binding_path)
    subprocess.run(["git", "apply", "--whitespace=error", FINAL / "evidence/generated/binding.patch"],
                   cwd=installed, check=True)
    assert sha(binding_path) == spec["upstream"]["vector"][BIND]
    binding = fixture.req.load("live_a2_norm", binding_path)
    assert binding._SOURCES == {k: manifest["generated"][name]["vector"]["sha256"]
                                for k, name in ((1, "decode"), (64, "prefill"))}
    assert binding._SOURCES[1] == sha(FINAL / "evidence/generated/decode.cc")

    # Isolate the two consumer definitions from the older standalone driver's imports.
    path = CO / "feedback.py"
    flow = NS(ATTENTION=GDN, sources=NS(ORIGINAL=spec["upstream"]["original"], REV=project.ASCEND),
              weights=project.weights, linear=project.linear)
    ns = dict(flow=flow, HERE=CO, backends=backends, binding=binding, single=fixture.req, ast=ast,
              torch=torch, rearrange=rearrange, Counter=Counter, NS=NS, digest=project.digest,
              subprocess=subprocess, shutil=shutil)
    fixture.req.extract(path, fixture.dispatch._select(ast.parse(path.read_bytes()), "entries", "Consumer"), ns)
    reference, vector = ns["entries"](work, sources)
    sources["binding_base"] = sources.pop("binding")
    shutil.copyfile(work / "consumer" / GDN, installed / GDN)
    kernel = live.execute.plugin.KERNEL
    assert not (installed / kernel).exists()
    shutil.copyfile(stage.parent / kernel, installed / kernel)
    pins = read(HERE.parents[1] / "evidence/x86_64/three.json")["manifest"]["sources"]
    merged = {name: row["patched"] for name, row in pins.items()}
    merged.update(spec["upstream"]["vector"])
    merged[kernel] = read(prior / "wide.json")["target"]["kernel_sha256"]
    assert len(merged) == 10 and all(sha(installed / k) == v for k, v in merged.items())
    sources.update(installed=merged, kit=receipt["sha256"], binding=sha(binding_path))
    native = {1: backends.upstream(work, 1, sources)}
    fn = aiv.build(work / "aiv")
    sources["aiv"] = fn.sources
    return ns["Consumer"](reference, native), ns["Consumer"](vector, native, NS(fn=fn))


def compare(ops, x, z):
    results = []
    for op in ops:
        layer = NS(norm=op, out_proj=lambda rows: (project.linear(rows), None))
        core = torch.zeros_like(x)
        output = op.execute(layer, x, z, core, 1)
        results.append((core, output))
    report = {}
    for name, left, right in zip(("norm", "projection"), *results, strict=True):
        bits = left.view(torch.int16) != right.view(torch.int16)
        report[name] = dict(reference=project.digest(left), vector=project.digest(right),
                            elements=left.numel(), differing=int(bits.sum()),
                            max_abs=(left.float() - right.float()).abs().max().item())
    return report


@torch.no_grad()
def main(root, out):
    assert __debug__
    helpers, caller = consume.helpers, consume.consume
    handoff = read(prior / "wide.json")
    expected = [(s["position"], g) for s in handoff["steps"] for g in s["groups"]]
    rows, sources, ops = [], {}, []

    def setup(stage, trees):
        handles = helpers(stage, trees)
        ops.extend(install(root, stage, root / "plugin/candidate", sources))
        return handles

    def forward(api, update, recurrent, common, backend, item, bank, page):
        pos, old = expected[len(rows)]
        assert page == old["page"] and old["gid"] == len(rows) % 3
        qkv = common[0]
        assert qkv.stride() == (12288, 1) and qkv.storage_offset() == 0 and qkv.shape == (1, 8192)
        # GDN's synthetic QKV input is a slice of a live [1,12288] owner.
        # Keep its actual final 4096 BF16 elements as Z instead of generating a second input.
        z = qkv.as_strided((1, 32, 128), (12288, 128, 1), 8192)
        assert z.data_ptr() == qkv.data_ptr() + qkv.nbytes

        def observe(*args, **kwargs):
            result, state = recurrent.fused_recurrent_gated_delta_rule_fwd(*args, **kwargs)
            assert result.shape == (1, 1, 32, 128) and project.digest(result) == old["readout"]
            assert kwargs["ssm_state_indices"].tolist() == [page]
            checks = compare(ops, result[0], z)
            rows.append(dict(position=pos, layer=old["layer"], group=old["gid"], page=page,
                             readout=old["readout"], gate=project.digest(z), **checks))
            return result, state

        return caller(api, update, NS(fused_recurrent_gated_delta_rule_fwd=observe),
                      common, backend, item, bank, page)

    with patch.object(consume, "helpers", setup), patch.object(consume, "consume", forward):
        live.main(root, out)
    assert read(out / "handoff.json") == read(prior / "handoff.json")
    left, right = ops
    assert len(rows) == 6 and left.triton == [1] * 6 and not right.triton
    assert len(right.calls) == 6 and all(r["storage_offset"] == 8192 for r in right.calls)
    assert right.counts["aiv_tasks"] == 12 and right.counts["written_elements"] == 6 * 4096
    exact = all(r[k]["differing"] == 0 for r in rows for k in ("norm", "projection"))
    report = dict(arch=ARCH, sources=sources, prior=sha(prior / "wide.json"), steps=rows,
                  original_calls=left.triton, vector_calls=right.calls, counts=dict(right.counts),
                  fallback_calls=right.triton, exact=exact, device_execution=False)
    (out / "projection.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    assert exact, "see projection.json for per-layer differences"
    print("Six migrated GDN readouts match through the final AIV projection", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[1]))
