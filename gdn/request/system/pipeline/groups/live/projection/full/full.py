# SPDX-License-Identifier: Apache-2.0
"""Pin the recorded RMSNorm arguments and replay across the actual graph-manager boundary."""
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from project_live import live, project, consume, fixture, torch, ARCH, NORM, read, sha
import adapter
import backends
import manager

source = fixture.req.load("full_norm_source", NORM / "source.py")
SWITCH = "VLLM_ASCEND_GDN_TRITON_DECODE"
PIN = {source.LAYER: "aa50e5360bc72e90b41256392f2eb2578e79c9a6a33094dd1624da9b8841e6af",
       source.KERNEL: "7507958c28460521ba08d5dfd495de4914ea455788ca46b0402c07b72531ddc5"}


def install(root, folder):
    original, candidate = source._prepare(root).values()
    assert source.REV == live.src.ASCEND
    for name in PIN:
        target = folder / name
        assert not target.exists()
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(original / name, target)
    subprocess.run(["git", "apply", "--whitespace=error", HERE / "decode.patch"], cwd=folder, check=True)
    assert all(sha(folder / name) == expected for name, expected in PIN.items())
    # The only difference from the previously lowered kernel file is a stricter
    # eligibility check OUTSIDE the Triton function, disabling the prefill path.
    old = (candidate / source.KERNEL).read_bytes()
    guard = b"and (M, N) in ((32, 128), (2048, 128))"
    assert old.count(guard) == 1
    assert old.replace(guard, b"and (M, N) == (32, 128)") == (folder / source.KERNEL).read_bytes()


def compile_decode(root):
    code = adapter.restore("candidate1")
    body = adapter.host(code, False)
    assert code.count("bufferization.materialize_in_destination") == 1
    assert "arith.divsi" not in code and "arith.remsi" not in code
    ll, lib = root / "decode.ll", root / "decode.so"
    ir = subprocess.check_output(["mlir-opt-19", *("--" + p for p in adapter.PASSES)], input=body.encode())
    subprocess.run(["mlir-translate-19", "--mlir-to-llvmir", "-o", ll], input=ir, check=True)
    subprocess.run(["clang-19", "-O2", "-fPIC", "-shared", "-ffp-contract=off", "-rtlib=compiler-rt",
                    "-Wl,-Bsymbolic,-z,defs", ll, "-L/usr/lib/llvm-19/lib", "-Wl,-rpath,/usr/lib/llvm-19/lib",
                    "-lmlir_c_runner_utils", "-lm", "-o", lib], check=True)
    fn = getattr(ct.CDLL(str(lib)), "_mlir_ciface_" + adapter.ENTRY)
    fn.argtypes = [ct.POINTER(adapter.MemRef)] * 6 + [adapter.I64]*4 + [adapter.I32]*2 + [ct.c_float] + [adapter.I32]*6
    fn.restype = None
    return fn, dict(adapter=sha256(code.encode()).hexdigest(), llvm=sha(ll), patch=sha(HERE / "decode.patch"),
                    installed=PIN, revision=source.REV)


class Recorded:
    """Hold all six input/output descriptors, including the adapter's two unused scratch arguments."""

    def __init__(self, folder, fn, enabled):
        with patch.dict(os.environ, {SWITCH: str(int(enabled))}):
            norm, mod = source._pair("capture", folder)
        norm.weight = project.weights()[0]
        self.x = torch.zeros((1, 32, 128), dtype=torch.bfloat16)
        self.y = torch.empty_like(self.x)
        packed = torch.zeros((1, 12288), dtype=self.x.dtype)
        self.z = packed.as_strided((1, 32, 128), (12288, 128, 1), 8192)
        self.projected = torch.empty((1, 2560), dtype=self.x.dtype)
        self.recorded, self.replays = [], 0
        self.fn, self.enabled = fn, enabled

        def projection(rows):
            assert rows.data_ptr() == self.y.data_ptr() and rows.shape == (1, 4096)
            self.rows = rows
            return self.projected, None

        layer = NS(norm=norm, out_proj=projection, tp_size=1, num_v_heads=32, head_v_dim=128)
        with patch.object(mod, adapter.ENTRY, self):
            output = project.entry()(layer, self.x, self.z, self.y, 1)
        assert len(self.recorded) == 1 and output.data_ptr() == self.projected.data_ptr()

    def __getitem__(self, grid):
        assert grid == (1, 1)
        return self.record

    def record(self, x, y, weight, bias, z, mean, rstd, *args, **kw):
        assert not self.recorded and bias is mean is None
        assert (rstd is None) == self.enabled
        assert all(t.data_ptr() == view.data_ptr() for t, view in
                   zip((x, y, weight, z), (self.x, self.y, project.weights()[0], self.z), strict=True))
        assert all(t.is_contiguous() and t.dtype == torch.bfloat16 for t in (x, y, weight, z))
        assert args == (128, 128, 128, z.stride(0), 32, 128, 1e-6)
        assert kw == dict(Z_HEADS=0 if self.enabled else 32, GDN_DECODE=self.enabled,
                          BLOCK_M=32 if self.enabled else 64, BLOCK_N=128,
                          NORM_BEFORE_GATE=True, IS_RMS_NORM=True, ACTIVATION=0)
        self.recorded.append(dict(grid=[1, 1], flags=kw, strides=list(args[:4]), offset=z.storage_offset(),
                                  stats_bytes=0 if rstd is None else rstd.nbytes))
        self.buffers = [torch.zeros(64, dtype=torch.uint8) for _ in range(2)] + [x, y, weight, z]
        self.desc = [adapter.MemRef(t.data_ptr(), t.data_ptr(), 0, t.numel(), 1) for t in self.buffers]
        self.scalars = (*args, 1, 1, 1, 0, 0, 0)

    def run(self):
        assert self.enabled and len(self.recorded) == 1
        self.y.fill_(torch.nan)
        self.fn(*(ct.byref(v) for v in self.desc), *self.scalars)
        assert self.y.isfinite().all() and not any(t.count_nonzero() for t in self.buffers[:2])
        self.projected.copy_(project.linear(self.rows))
        self.replays += 1


@torch.no_grad()
def main(root, out):
    assert __debug__
    prior = HERE.parent / "evidence" / ARCH / "projection.json"
    reference = read(prior)
    assert reference["exact"] and len(reference["steps"]) == 6
    helpers, caller = consume.helpers, consume.consume
    folder = root / "plugin/candidate"
    calls, results, info, original = [], [], {}, {}

    def replay_ops():
        for call in calls:
            call.run()

    def setup(stage, trees):
        api = helpers(stage, trees)
        install(root, folder)
        fn, info["sources"] = compile_decode(root)
        # A runner label can select different microarchitectures. Compare the
        # unchanged projection on this host, and also retain the cross-host digest.
        original["fn"] = backends.upstream(root, 1, info["sources"])
        info["disabled"] = Recorded(folder, fn, False).recorded[0]
        assert info["disabled"]["stats_bytes"] == 128
        calls.extend(Recorded(folder, fn, True) for _ in range(3))
        assert len({b.data_ptr() for c in calls for b in (c.x, c.z, c.y, c.projected)}) == 12
        info["launches"] = [c.recorded[0] for c in calls]
        info["replay"], info["manager"] = manager.build(fixture, replay_ops, calls[-1].projected)
        return api

    def forward(api, update, recurrent, common, backend, item, bank, page):
        old = reference["steps"][len(results)]
        i = old["group"]
        assert old["page"] == page and i == len(results) % 3
        slot = calls[i]

        def observe(*args, **kwargs):
            x, state = recurrent.fused_recurrent_gated_delta_rule_fwd(*args, **kwargs)
            z = common[0].as_strided((1, 32, 128), (12288, 128, 1), 8192)
            assert project.digest(x) == old["readout"] and project.digest(z) == old["gate"]
            slot.x.copy_(x[0])
            slot.z.copy_(z)
            return x, state

        result = caller(api, update, NS(fused_recurrent_gated_delta_rule_fwd=observe),
                        common, backend, item, bank, page)
        assert result["readout"] == project.digest(slot.x)
        results.append(dict(position=old["position"], group=i, page=page, readout=result["readout"]))
        if i == 2:
            hidden = info["replay"]()
            assert hidden.data_ptr() == slot.projected.data_ptr() and hidden.shape == (1, 2560)
            for j, call in enumerate(calls):
                idx = len(results) - 3 + j
                expected = reference["steps"][idx]
                before = torch.empty_like(call.y)
                original["fn"](call.x, call.z, project.weights()[0], before)
                baseline = project.linear(before.view(1, 4096))
                assert project.digest(before) == expected["norm"]["reference"]
                for name, t, ref in (("norm", call.y, before), ("projection", call.projected, baseline)):
                    identity = project.digest(t)
                    assert torch.equal(t.view(torch.int16), ref.view(torch.int16)), (idx, name, identity)
                    results[idx][name] = identity
                    results[idx][name + "_local_reference"] = project.digest(ref)
                    results[idx][name + "_prior_match"] = identity == expected[name]["reference"]
                assert project.digest(call.x) == expected["readout"] and project.digest(call.z) == expected["gate"]
        return result

    with patch.object(consume, "helpers", setup), patch.object(consume, "consume", forward):
        live.main(root, out)
    del info["replay"]
    assert len(results) == 6 and all(c.replays == 2 and len(c.recorded) == 1 for c in calls)
    report = dict(arch=ARCH, prior=sha(prior), results=results, matching_outputs=True, calls_per_layer=2,
                  removed_rstd_writes_bytes=6 * 128, device_capture=False, device_execution=False, **info)
    (out / "full.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[1]))
