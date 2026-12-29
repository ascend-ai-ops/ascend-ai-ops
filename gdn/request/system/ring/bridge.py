"""Compile the pinned FLA UPDATE and replay one row against a four-page cache."""
import ctypes as ct
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import tempfile

import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fla_ring_sources", HERE / "source.py")
sources = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sources)
CHANNELS = 8192
COUNTERS = ("tasks", "x_live_read_bytes", "weight_read_bytes", "history_read_bytes",
            "output_elements", "state_written_elements", "z_read_elements",
            "set_flags", "wait_flags", "mte2_v_sets", "mte2_v_waits",
            "state_sets", "state_waits", "input_sets", "input_waits",
            "ring_slots_checked", "ring_elements_checked", "history_slots_on_input_wait",
            "mte2_copies", "mte3_copies")


def _compile(header: Path, tmp: Path, candidate: bool):
    if header.name != "causal_conv1d.h":
        raise ValueError("expected a staged FLA causal_conv1d.h")
    tmp.mkdir(parents=True, exist_ok=True)
    label = "candidate" if candidate else "original"
    work = Path(tempfile.mkdtemp(prefix=f"ring-{label}-", dir=tmp.resolve()))
    # Preserve all five FLA headers verbatim. Only the host registration macros,
    # CANN includes and the separate FN-only implementation are out of scope.
    for path, digest in sources.PIN.items():
        if not path.startswith(sources.KERNEL):
            continue
        name = Path(path).name
        data = (header.parent / name).read_bytes()
        allowed = {digest}
        if path == sources.HEADER:
            allowed = {sources.CANDIDATE} if candidate else {sources.ORIGINAL, sources.CANDIDATE}
        if hashlib.sha256(data).hexdigest() not in allowed:
            raise ValueError(f"unexpected {label} FLA source {name}")
        (work / name).write_bytes(data)
    stubs = {"kernel_operator.h": "", "kernel_tiling/kernel_tiling.h": "",
             "causal_conv1d_fn_tasks.h": "",
             "ascendc/host_api/tiling/template_argument.h":
                 "#define ASCENDC_TPL_ARGS_DECL(...)\n#define ASCENDC_TPL_SEL(...)\n"}
    for name, code in stubs.items():
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code)
    flags = ["-DFLA_GDN_A2_MERGE_RING_EVENT=1"] if candidate else []
    target = work / "ring.so"
    subprocess.run(["g++", "-std=c++20", "-O2", "-fno-fast-math", "-ffp-contract=off",
                    "-fPIC", "-shared", "-Wl,-Bsymbolic", "-Wl,-z,defs", "-D__NPU_ARCH__=2201",
                    *flags, "-I", work, HERE / "ring.cc", "-o", target], check=True)
    call = ct.CDLL(str(target)).replay_ring
    call.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.POINTER(ct.c_uint64)]
    call.restype = ct.c_int
    return call


def build(header: Path, tmp: Path, candidate: bool):
    call = _compile(header, tmp, candidate)

    @torch.no_grad()
    def replay(x: torch.Tensor, w: torch.Tensor, history: torch.Tensor):
        if any(t.device.type != "cpu" or t.layout != torch.strided or t.dtype != torch.bfloat16
               or t.requires_grad or t.is_neg() for t in (x, w, history)):
            raise ValueError("expected CPU BF16 inference tensors")
        if (x.shape != (1, CHANNELS) or x.stride(1) != 1 or x.stride(0) not in (CHANNELS, 12288)
                or w.shape != (4, CHANNELS) or not w.is_contiguous()
                or history.shape != (1, 3, CHANNELS) or not history.is_contiguous()):
            raise ValueError("invalid single-row UPDATE layout")
        for tensor in (x, w):
            if (history.data_ptr() < tensor.data_ptr() + tensor.nbytes
                    and tensor.data_ptr() < history.data_ptr() + history.nbytes):
                raise ValueError("history overlaps a convolution input")
        storage = x.untyped_storage()
        if (x.data_ptr() != storage.data_ptr() + 2 * x.storage_offset()
                or 2 * (x.storage_offset() + CHANNELS) > storage.nbytes()):
            raise ValueError("invalid QKV view base or extent")
        # Stage the caller's single line at physical page 3. Page 0 is null.
        pages = torch.empty((4, 3, CHANNELS), dtype=torch.bfloat16, device="cpu")
        for page in range(3):
            pages[page].fill_(-91 - page)
        pages[3:].copy_(history)
        y = torch.empty((1, CHANNELS), dtype=torch.bfloat16, device="cpu")
        counts = (ct.c_uint64 * len(COUNTERS))()
        if call(x.data_ptr(), w.data_ptr(), pages.data_ptr(), y.data_ptr(), x.stride(0), counts):
            raise RuntimeError("FLA UPDATE replay failed")
        if any(not torch.all(pages[page] == -91 - page) for page in range(3)):
            raise RuntimeError("unselected cache page modified")
        tasks = CHANNELS // 512
        state = 0 if candidate else tasks
        flags, m2 = 6 * tasks + state, 2 * tasks + state
        expected = [tasks, x.nbytes, w.nbytes, history.nbytes, y.numel(), history.numel(), 0,
                    flags, flags, m2, m2, state, state, tasks, tasks, 4 * tasks, 4 * CHANNELS,
                    3 * (tasks - state), 8 * tasks, 4 * tasks]
        if list(counts) != expected:
            raise RuntimeError(f"unexpected FLA UPDATE transfers or events {list(counts)}")
        history.copy_(pages[3:])
        info = dict(zip(COUNTERS, counts, strict=True))
        info.update(unselected_pages_checked=3, x_token_stride=x.stride(0),
                    base_dim=512, tile_step=4096)
        return y, info

    return replay
