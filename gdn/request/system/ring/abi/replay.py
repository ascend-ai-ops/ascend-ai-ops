"""Run stable FLA UPDATE with real PyTorch handles and a deferred CPU ACL stand-in."""
import concurrent.futures
import ctypes as ct
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rows/tile/hybrid"))
import shared

torch = shared.torch
PREFIX = "torch_custom/fla_npu/csrc"
REV = shared.tile.upstream.REV
PIN = json.loads((HERE / "pin.json").read_text())
FIELDS = ("rank_reads", "out_rank_reads", "created", "destroyed",
          "stride0", "storage_offset", "storage_elements", "queued_consumptions")


def fetch(root, path):
    data = subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3",
        f"https://raw.githubusercontent.com/flashserve/flash-linear-attention-npu/{REV}/{path}"])
    assert hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == PIN["original"][path], path
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def compile_abi(root, candidate):
    if candidate:
        subprocess.run(["git", "apply", "--whitespace=error", HERE / "reuse.patch"], cwd=root, check=True)
        assert shared.sha(root / PREFIX / "src/stable_causal_conv1d_common.cpp") == PIN["updated"]
    src = root / PREFIX
    lib = Path(torch.__file__).parent / "lib"
    target = root / "capture.so"
    subprocess.run(["g++", "-std=c++17", "-O2", "-fPIC", "-shared", "-fvisibility=hidden",
                    "-fno-gnu-unique", "-DFLA_STABLE_NO_DEBUG_PROBE", "-I", src,
                    "-I", src / "include", "-I", src / "include/torch_stable_abi",
                    HERE / "capture.cc", "-L", lib, "-Wl,--no-as-needed",
                    "-Wl,--wrap=aoti_torch_get_dim", "-Wl,-z,defs", "-ltorch_cpu", "-lc10",
                    "-ltorch", "-ldl", "-o", target], check=True)
    fn = ct.CDLL(str(target)).capture_update
    fn.restype = ct.c_int
    fn.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p), ct.c_void_p,
                   ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64)]
    return fn


def allocate(shape):
    assert tuple(shape) == (32, 128, 128)
    engine = shared.flow.active
    storage = torch.full((128 + 4 * shared.PITCH,), 37, dtype=torch.uint8)
    raw = storage[64:-64].view(4, shared.PITCH)
    conv, state = shared.factory(raw.flatten(), [(4,3,8192), (4,*shape)],
                                 [torch.bfloat16, torch.float32], shared.PITCH)
    assert conv.storage_offset() == 32 and conv.stride() == (shared.PITCH // 2, 8192, 1)
    assert conv.data_ptr() % 32 == 0 and state.data_ptr() == conv.data_ptr() + 49152
    conv.zero_()
    state.copy_(shared.old_pages(shape)[1])
    engine.shared, engine.history, engine.storage = (raw, conv), conv[3:], storage
    return raw, state


def bind(fn, candidate, checks):
    unpack = ct.pythonapi.PyCapsule_GetPointer
    unpack.argtypes, unpack.restype = [ct.py_object, ct.c_char_p], ct.c_void_p

    def launch(ring, x, w, pages, y, counts):
        storage = shared.flow.active.storage
        q = torch.tensor([0,1], dtype=torch.int32)
        idx = torch.tensor([3], dtype=torch.int32)
        tensors = [x,w,pages,q,idx,y]
        addresses = (ct.c_void_p * 7)(*(t.data_ptr() for t in tensors), storage.data_ptr())
        capsules = torch._C._aoti.unsafe_alloc_void_ptrs_from_tensors(tensors)
        handles = (ct.c_void_p * 6)(*(unpack(c, None) for c in capsules))
        report = (ct.c_uint64 * len(FIELDS))()
        rc = fn(handles, addresses, ring, counts, report)
        assert rc == 0 and storage[:64].eq(37).all() and storage[-64:].eq(37).all()
        assert list(report) == [7-int(candidate), 2-int(candidate), 6, 6,
                                shared.PITCH//2, 32, storage.numel()//2, 1], list(report)
        checks.append(dict(zip(FIELDS,report,strict=True)))
        return rc
    return launch


def main(root, folder):
    base = root / "stable"
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda name: fetch(base, name), PIN["original"]))
    updated = root / "modified"
    shutil.copytree(base, updated)
    functions = [compile_abi(base,False), compile_abi(updated,True)]
    checks = [[],[]]
    loader = shared.flow.load

    def load(name, path):
        if name not in ("slot_False","slot_True"):
            return loader(name, path)
        candidate = name == "slot_True"
        # Replace only the CPU bridge's call site, preserving its byte and event checks.
        old = """call(x.data_ptr(), w.data_ptr(), pages.data_ptr(), y.data_ptr(), x.stride(0),
                pages.stride(0), counts)"""
        s = path.read_text()
        assert s.count(old) == 1
        path.write_text(s.replace(old, "invoke_stable(call, x, w, pages, y, counts)"))
        module = loader(name,path)
        module.invoke_stable = bind(functions[candidate], candidate, checks[candidate])
        return module

    with patch.object(shared, "shared_pages", allocate), patch.object(shared.flow, "load", load):
        shared.main(folder,root)
    p = folder / "shared.json"
    data = json.loads(p.read_text())
    for label, calls in zip(("original", "candidate"), checks, strict=True):
        assert len(calls) == 15 and all(item == calls[0] for item in calls)
        data["variants"][label]["abi"] = dict(calls=len(calls), per_decode=calls[0])
    data["stable"] = dict(pin=shared.sha(HERE/"pin.json"), patch=shared.sha(HERE/"reuse.patch"),
                          updated=PIN["updated"], runtime="deferred CPU stand-in", torch=torch.__version__)
    (folder/"abi.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print("verified stable ABI", [v[0] for v in checks])
    p.unlink()


if __name__ == "__main__":
    assert __debug__
    with tempfile.TemporaryDirectory() as temp:
        main(Path(temp), Path(sys.argv[2]))
