"""Execute TileLang's emitted history kernel, then pass its outputs to upstream chunk_o."""
import ast
import ctypes as ct
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import torch

HERE = Path(__file__).resolve().parent
GENERATED = HERE / "generated"
ARCH = platform.machine()
COUNTERS = ("scratch_write_bytes", "history_write_bytes", "final_write_bytes", "state_read_bytes", "events",
            "w_read_bytes", "ws1_read_write_bytes", "ws_products")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tensor_digest(t):
    return digest(t.contiguous().view(torch.uint8).numpy().tobytes())


def reference(item, part, sha):
    path = f"examples/linear_attention_and_rnn/opt_gdn/opt_gdn_chunk_{part}.py"
    url = f"https://raw.githubusercontent.com/{item['repo']}/{item['rev']}/{path}"
    src = subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3", url])
    assert digest(src) == sha
    name = "ref_chunk_" + part
    tree = ast.parse(src)
    fn, = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    # Use only the reference function. Its zero/mask allocations stay on the CPU.
    body = ast.get_source_segment(src.decode(), fn)
    assert body.count(".npu()") == 2
    env = {"torch": torch}
    exec(compile(body.replace(".npu()", ""), path, "exec"), env)
    return env[name]


def compile_kernel(tmp, item, name, folder=GENERATED):
    code = (folder / (name + ".cc")).read_text()
    assert digest(code.encode()) == item["sha256"] and item["ratio_1_2"] and item["launch"] == "2"
    kernel = code[code.index('extern "C" __global__'):code.index("void main_kernel_tiling()")]
    src = tmp / (name + ".cpp")
    target = tmp / (name + ".so")
    src.write_text('#include "history.h"\n' + kernel)
    subprocess.run(["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-fno-strict-aliasing",
                    "-fPIC", "-shared", "-pthread", "-Wl,-Bsymbolic", "-I", HERE,
                    src, "-o", target], check=True)
    call = ct.CDLL(str(target)).replay
    call.argtypes = [ct.c_void_p] * 11 + [ct.c_int, ct.POINTER(ct.c_uint64)]
    call.restype = ct.c_int
    return call


def inputs():
    gen = torch.Generator().manual_seed(2048)
    def matrix(scale):
        return (torch.randint(-15, 16, (1, 2, 1024, 128), generator=gen) / scale).half()
    g = -torch.randint(1, 8, (1, 2, 8, 128), generator=gen).float().cumsum(-1) / 1024
    return matrix(512), matrix(512), matrix(512), matrix(128), g.view(1, 2, 1024)


def main(output):
    assert __debug__
    torch.set_num_threads(1)
    meta = json.loads((GENERATED / ARCH / "history.json").read_text())
    assert meta["arch"] == ARCH and meta["patch_sha256"] == digest((HERE / "history.patch").read_bytes())
    h_sha, = [v for k, v in meta["raw_sha256"].items() if k.endswith("_chunk_h.py")]
    o_sha = "c0eaca1a4d3d440744da22c3761070966e4f3d6f90ae423eabe5e0d07189385c"
    chunk_h = reference(meta, "h", h_sha)
    chunk_o = reference(meta, "o", o_sha)
    q, k, w, u, g = inputs()
    s_ref, v_ref, fs_ref = chunk_h(k, w, u, g, 128)
    o_ref = chunk_o(q, k, v_ref, s_ref, g, 128)
    assert torch.count_nonzero(s_ref[:, :, 1:]) and not torch.equal(v_ref[:, :, 128:], u[:, :, 128:])
    result = dict(arch=ARCH, source=meta["rev"], chunk_o_sha256=o_sha,
                  inputs=[tensor_digest(t) for t in (q, k, w, u, g)], variants={})
    with tempfile.TemporaryDirectory() as tmp:
        for index, name in enumerate(("original", "candidate")):
            call = compile_kernel(Path(tmp), meta[name], name)
            work = [torch.zeros((2, 128, 128), dtype=torch.float16) for _ in range(4)]
            # The caller promises only an all-zero first page and zero scratch.
            # Other output locations start poisoned so skipped writes cannot pass.
            s = torch.full_like(s_ref, torch.nan)
            s[:, :, 0].zero_()
            v, fs = torch.full_like(v_ref, torch.nan), torch.full_like(fs_ref, torch.nan)
            args = (k, w, u, g, *work, s, v, fs)
            assert all(t.is_contiguous() and t.device.type == "cpu" for t in args)
            metrics = (ct.c_uint64 * len(COUNTERS))()
            assert call(*(t.data_ptr() for t in args), index, metrics) == 0
            assert list(metrics) == [0 if index else 458752, 458752, 65536, 524288, 64, 524288, 1048576, 16]
            if index:
                assert work[2].count_nonzero() == 0
            else:
                assert torch.equal(work[2], s[0, :, -1])
            assert s[:, :, 0].count_nonzero() == 0
            out = chunk_o(q, k, v, s, g, 128)
            record = dict(events_and_bytes=dict(zip(COUNTERS, metrics)), hashes={}, reference_max_abs={})
            for label, actual, expected in (("history", s, s_ref), ("new_v", v, v_ref),
                                            ("final", fs, fs_ref), ("output", out, o_ref)):
                # Sequential FP32 dot products and CPU half matmul can differ
                # at rounding boundaries. The two replay kernels must be bitwise identical.
                torch.testing.assert_close(actual.float(), expected.float(), atol=2e-4, rtol=2e-3)
                record["hashes"][label] = tensor_digest(actual)
                record["reference_max_abs"][label] = (actual.float() - expected.float()).abs().max().item()
            result["variants"][name] = record
            print(name, record, flush=True)
    a, b = result["variants"].values()
    assert a["hashes"] == b["hashes"]
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
