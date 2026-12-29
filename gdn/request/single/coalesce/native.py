# SPDX-License-Identifier: Apache-2.0
"""Lower both adapter modules to native code and reproduce archived input buffers."""
import ctypes as ct
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess


EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"
ENTRY = "_prepare_single_decode"
GUARD = 64
I8, I32, I64 = ct.c_uint8, ct.c_int32, ct.c_int64
# Rank-one storage backing each argument of the adapter. Sampled is a dense [4,1].
ARGS = (
    ("lock", I8, 64), ("workspace", I8, 64),
    ("mapping", I64, 1), ("computed", I32, 4), ("prefill", I32, 4), ("sampled", I64, 4),
    ("positions", I64, 512), ("seq", I32, 4), ("query", I32, 6), ("tokens", I32, 512),
    ("cu", I32, 2), ("local", I32, 1), ("logits", I64, 1), ("padding", I8, 512),
)
FIELD_ORDER = ("tokens", "positions", "padding", "query", "seq", "cu", "local", "logits", "mapping")
PASSES = (
    "empty-tensor-to-alloc-tensor", "one-shot-bufferize", "promote-buffers-to-stack",
    "convert-linalg-to-loops", "expand-strided-metadata", "lower-affine", "convert-scf-to-cf",
    "llvm-request-c-wrappers", "finalize-memref-to-llvm", "convert-arith-to-llvm",
    "convert-cf-to-llvm", "convert-func-to-llvm", "reconcile-unrealized-casts",
)


class MemRef(ct.Structure):
    # The LLVM C wrapper takes pointers to these descriptors and six scalar i32s.
    _fields_ = [("allocated", ct.c_void_p), ("aligned", ct.c_void_p),
                ("offset", I64), ("size", I64), ("stride", I64)]


def _host_module(text):
    # Only discard metadata on the module and signature. Leave the entire SSA
    # body, including the conditional sampled-token load and store, unchanged.
    header = re.fullmatch(
        r'\s*module\s*(?:attributes\s*\{\s*hacc\.target\s*=\s*'
        r'#hacc\.target<"Ascend910B2">\s*\}\s*)?\{\s*func\.func\s+@'
        + ENTRY + r'\s*\(([^)]*)\)\s*(?:attributes\s*\{([^}]*)\}\s*)?(\{.*)',
        text, flags=re.DOTALL)
    if not header:
        raise ValueError("unexpected single-decode module header")
    args, attributes, body = header.groups()
    for attr in (attributes or "").split(","):
        assert attr.partition("=")[0].strip() in {
            "", "SyncBlockLockArgIdx", "WorkspaceArgIdx", "global_kernel", "mix_mode", "parallel_mode"}
    args = re.sub(r"\s*\{\s*tt\.tensor_kind\s*=\s*[01]\s*:\s*i32\s*\}", "", args)
    abi = [arg.partition(":")[2].strip() for arg in args.split(",")]
    assert abi == [f"memref<?xi{8 * ct.sizeof(t)}>" for _, t, _ in ARGS] + ["i32"] * 6
    assert body.count("scf.if") == 1
    return "module {\n  func.func @" + ENTRY + "(" + args + ") " + body


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compile(tmp, name, path):
    host = tmp / (name + ".host.mlir")
    llvm = tmp / (name + ".llvm.mlir")
    ir = tmp / (name + ".ll")
    lib = tmp / (name + ".so")
    host.write_text(_host_module(path.read_text()))
    subprocess.run(["mlir-opt-19", host, *("--" + p for p in PASSES), "-o", llvm], check=True)
    subprocess.run(["mlir-translate-19", "--mlir-to-llvmir", llvm, "-o", ir], check=True)
    subprocess.run(["clang-19", "-O2", "-fPIC", "-shared", "-Wl,-Bsymbolic,-z,defs",
                    ir, "-o", lib], check=True)
    fn = getattr(ct.CDLL(str(lib.resolve())), "_mlir_ciface_" + ENTRY)
    fn.argtypes = [ct.POINTER(MemRef)] * len(ARGS) + [I32] * 6
    fn.restype = None
    hashes = dict(source=_sha(path), host=_sha(host), llvm_dialect=_sha(llvm),
                  llvm_ir=_sha(ir), shared_library=_sha(lib))
    return fn, hashes


def _archive():
    arch = platform.machine()
    assert arch in ("aarch64", "x86_64") and ct.sizeof(MemRef) == 40
    path = EVIDENCE / arch / "single.json"
    record = json.loads(path.read_text())
    assert record["arch"] == arch
    single = record["variants"]["single"]
    types = {I8: "torch.bool", I32: "torch.int32", I64: "torch.int64"}
    assert single["signature"] == [
        [[4, 1] if key == "sampled" else [size], types[ty]] for key, ty, size in ARGS[2:]]
    steps = single["steps"]
    assert steps == record["variants"]["host"]["steps"]
    assert [s["prior"] for s in steps] == [0, *range(64, 79)]
    assert single["submissions"]["fused"] == 15
    return steps, _sha(path)


def _invoke(fn, prior, channel):
    # Row two is deliberately different from the leading request and padding.
    # All output destinations start dirty, including both constant-filled tails.
    prompt = prior == 63
    inputs = dict(mapping=[2], computed=[19, 31, prior, 47], prefill=[20, 32, 64, 48],
                  sampled=[8000, 8001, channel, 8003], positions=[-2] * 512,
                  tokens=[123456 if prompt else -1] + [-1] * 511, padding=[1] * 512)
    outputs = dict(positions=[prior], seq=[prior + 1, 0, 0, 0], query=[0, 1, 1, 1, 1, 1],
                   cu=[0, 1], local=[0], logits=[0], padding=[0])
    if not prompt:
        outputs["tokens"] = [channel]
    storage, descriptors, expected = {}, [], {}
    for idx, (key, ty, size) in enumerate(ARGS):
        width = ct.sizeof(ty) * size
        raw = ct.create_string_buffer(2 * GUARD + width)
        ct.memset(raw, 0x90 + idx, ct.sizeof(raw))
        data = (ty * size).from_buffer(raw, GUARD)
        if key in inputs:
            data[:] = inputs[key]
        address = ct.addressof(data)
        storage[key] = raw
        descriptors.append(MemRef(address, address, 0, size, 1))
        golden = bytearray(raw.raw)
        if key in outputs:
            values = outputs[key]
            (ty * len(values)).from_buffer(golden, GUARD)[:] = values
        expected[key] = golden
    # Single-program launch dimensions and IDs. These scalars are unused here.
    fn(*(ct.byref(desc) for desc in descriptors), 1, 1, 1, 0, 0, 0)
    for key, raw in storage.items():
        assert raw.raw == expected[key], (key, prior, channel)
    # Exactly req.digest in run.py, including all 511 inactive slots.
    digest = hashlib.sha256()
    for key in FIELD_ORDER:
        digest.update(storage[key].raw[GUARD:-GUARD])
    return dict(prior=prior, sampled=channel, fields=digest.hexdigest(),
                input_id=I32.from_buffer(storage["tokens"], GUARD).value)


def check(tmp: Path, original: Path, optimized: Path) -> dict:
    if not __debug__:
        raise RuntimeError("native checks require Python assertions")
    steps, archive = _archive()
    compiled, results = {}, {}
    for name, path in (("original", original), ("coalesced", optimized)):
        fn, compiled[name] = _compile(tmp, name, path)
        records = []
        for previous, current in zip(steps, steps[1:]):
            actual = _invoke(fn, current["prior"], previous["channel"])
            assert actual["fields"] == current["fields"], (name, actual, current["fields"])
            records.append(actual)
        guard = _invoke(fn, 63, steps[0]["channel"])
        assert guard["input_id"] == 123456
        results[name] = dict(decode=records, prompt_guard=guard)
    assert results["original"] == results["coalesced"]
    return dict(archive_sha256=archive, compiled=compiled, passes=PASSES,
                guard_bytes_each_side=GUARD, guarded_memrefs=len(ARGS),
                calls_per_version=16, **results["original"])
