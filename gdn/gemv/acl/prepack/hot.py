"""Only time exact matches to warmed vLLM CPU handlers in a process without logging."""
import ast
from contextlib import ExitStack
import ctypes as ct
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from types import SimpleNamespace

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from compare import compare, measure
from fixture import MID, DIGESTS, digest, down_weight, forward, projections, source
from host import FLAGS


def eager_activation():
    path = "vllm/model_executor/layers/activation.py"
    DIGESTS[path] = "99a7c8b835cc8d7cf9b290c8f73de6f4542261a7581f8b90df3dff2293af66ae"
    cls, = [c for c in source(path).body if getattr(c, "name", None) == "SiluAndMul"]
    fn, = [f for f in cls.body if getattr(f, "name", None) == "forward_native"]
    env = dict(torch=torch, F=F)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), path, "exec"), env)
    return env[fn.name].__func__


def api(root):
    lib = ct.CDLL(str(root / "libprepack.so"))
    ptr = ct.c_void_p
    for name, restype, args in (
        ("create", ptr, [ptr, ct.c_int, ct.c_int]), ("run", ct.c_int, [ptr] * 3),
        ("storage", ptr, [ptr]), ("bytes", ct.c_size_t, [ptr]),
        ("is_nd", ct.c_int, [ptr]), ("destroy", None, [ptr]), ("error", ct.c_char_p, []),
    ):
        fn = getattr(lib, "prepack_" + name)
        fn.argtypes, fn.restype = args, restype
    return lib


class Packed:
    def __init__(self, lib, w, stack):
        self.lib = lib
        self.n, self.k = w.shape
        assert w.dtype == torch.bfloat16 and w.is_contiguous()
        self.handle = lib.prepack_create(w.data_ptr(), self.n, self.k)
        if not self.handle:
            raise RuntimeError(lib.prepack_error())
        stack.callback(lib.prepack_destroy, self.handle)

    def layout(self):
        h = self.handle
        p, n, nd = self.lib.prepack_storage(h), self.lib.prepack_bytes(h), self.lib.prepack_is_nd(h)
        if not p or not n or nd not in (0, 1):
            raise RuntimeError(self.lib.prepack_error())
        return p, dict(bytes=n, original_order=bool(nd))

    def __call__(self, x):
        assert x.shape == (1, self.k) and x.is_contiguous() and x.dtype == torch.bfloat16
        y = torch.empty((1, self.n), dtype=torch.bfloat16)
        if self.lib.prepack_run(self.handle, x.data_ptr(), y.data_ptr()):
            raise RuntimeError(self.lib.prepack_error())
        return y


def native(root):
    so = root / "eager.so"
    subprocess.run(["g++", "-O3", "-std=c++17", "-fno-fast-math", "-ffp-contract=off",
                    *FLAGS, "-fPIC", "-shared", HERE / "eager.cc", "-lm", "-o", so], check=True)
    fn = ct.CDLL(str(so)).project_eager
    fn.argtypes, fn.restype = [ct.c_void_p] * 4, ct.c_int
    return fn


def run(root, out, trace, stack):
    lib = api(root)
    eager = eager_activation()
    model = forward()
    x, w = projections()
    z = x[None, :]
    gate = Packed(lib, w, stack)
    down = Packed(lib, down_weight(), stack)
    weights = {"gate": gate, "down": down}
    layer = SimpleNamespace(gate_up_proj=lambda t: (gate(t), None), act_fn=eager,
                            down_proj=lambda t: (down(t), None), expert_gate=None)

    def library():
        return model(layer, z)

    initial = {k: v.layout() for k, v in weights.items()}
    expected = library()
    ready = {k: v.layout() for k, v in weights.items()}
    if trace:
        print("BEGIN hot", flush=True)
        library()
        library()
        print("END hot", flush=True)
        return
    lines = (out / "dispatch.txt").read_text().splitlines()
    events = [s for s in lines if "primitive,exec,cpu," in s]
    matmuls = [s for s in events if ",matmul," in s]
    primitive = (len(matmuls) == 4 and all("acl" in s.lower() for s in matmuls)
                 and all(sum(shape in line for line in matmuls) == 2
                         for shape in ("1x2560:2560x18432", "1x9216:9216x2560")))
    reorders = sum(",reorder," in s for s in events)
    projection = gate(z)
    activation = eager(projection)
    assert torch.equal(down(activation).view(torch.int16), expected.view(torch.int16))
    fn = native(root)
    scratch = torch.empty_like(projection)
    check = torch.empty_like(activation)
    assert fn(z.data_ptr(), w.data_ptr(), scratch.data_ptr(), check.data_ptr()) == 0

    def paired():
        y = torch.empty((1, MID), dtype=torch.bfloat16)
        if fn(z.data_ptr(), w.data_ptr(), None, y.data_ptr()):
            raise RuntimeError("NEON projection failed")
        return down(y)

    got = paired()
    checks = {k: compare(a.flatten(), b.flatten()) for k, a, b in (
        ("projection", scratch, projection), ("activation", check, activation), ("down", got, expected))}
    exact = not any(c["bitwise_different"] for c in checks.values())
    stable = ready == {k: v.layout() for k, v in weights.items()}
    allowed = stable and not reorders and primitive and exact
    timing = measure(dict(prepacked=library, paired=paired), expected) if allowed else None
    assert not allowed or ready == {k: v.layout() for k, v in weights.items()}
    data = dict(arch=platform.machine(), torch=torch.__version__, flags=FLAGS,
                gate_weight_sha256=digest(w), output_sha256=digest(expected),
                original_bytes={"gate": w.nbytes, "down": down_weight().nbytes},
                layout={k: dict(initial=initial[k][1], warm=ready[k][1],
                                retained_on_first_use=initial[k][0] == ready[k][0]) for k in weights},
                stable=stable, two_hot_calls_matmuls=len(matmuls), acl_matmuls=primitive,
                hot_reorders=reorders, comparisons=checks, exact=exact,
                direct_nd_reuse=ready["gate"][1]["original_order"] and ready["gate"][1]["bytes"] == w.nbytes,
                timing=timing)
    print(checks, timing and timing["summary"], flush=True)
    (out / "hot.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    assert __debug__ and platform.machine() == "aarch64"
    torch.set_num_threads(1)
    trace = sys.argv[1] == "trace"
    assert trace == (os.environ.get("ONEDNN_VERBOSE") == "1")
    with ExitStack() as stack:
        run(Path(sys.argv[2]).resolve(), Path(sys.argv[3]), trace, stack)
