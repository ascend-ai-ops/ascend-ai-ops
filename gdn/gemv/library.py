"""Compare the paired kernel to the ordinary two-linear CPU consumer on one runner."""
import gc
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter_ns, thread_time_ns
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from fixture import MID, consume, digest, down, forward, logits, projections, swiglu
from host import ARCH, FLAGS, prepare


def main(out):
    assert __debug__
    torch.set_num_threads(1)
    x, w = projections()
    x = x[None, :]
    layer = SimpleNamespace(gate_up_proj=lambda z: (F.linear(z, w), None),
                            act_fn=lambda y: swiglu(y, "rne"), down_proj=lambda t: (down(t), None),
                            expert_gate=None)
    upstream = forward()
    packed = F.linear(x, w)
    expected = upstream(layer, x)
    reference = layer.act_fn(packed)
    torch.testing.assert_close(reference[0], swiglu(logits().bfloat16(), "rne"), rtol=0, atol=0)
    with tempfile.TemporaryDirectory() as tmp:
        native, _ = prepare(Path(tmp), out)
        # All large inputs and weights are reused. Each call returns a new output.
        # Include torch.empty, pointer extraction and the ctypes call in the candidate.
        def paired():
            y = torch.empty((1, MID), dtype=torch.bfloat16)
            status = native(x.data_ptr(), w.data_ptr(), None, y.data_ptr(), 1)
            if status:
                raise RuntimeError(status)
            return down(y)

        def library():
            return upstream(layer, x)

        assert torch.equal(library(), expected) and torch.equal(paired(), expected)
        assert consume(reference[0])["down"]["mismatched"] == 0
        variants = dict(library=library, paired=paired)

        def sample(name):
            fn = variants[name]
            a, b = perf_counter_ns(), thread_time_ns()
            y = fn()
            cpu, wall = thread_time_ns() - b, perf_counter_ns() - a
            assert torch.equal(y.view(torch.int16), expected.view(torch.int16))
            return dict(cpu=cpu, wall=wall)

        pairs = []
        gc.disable()
        try:
            for name in variants:
                sample(name)
            for i in range(21):
                pairs.append({k: sample(k) for k in list(variants)[::1 if i % 2 == 0 else -1]})
        finally:
            gc.enable()
        from statistics import median
        summary = {}
        for key in ("cpu", "wall"):
            a, b = [[p[k][key] for p in pairs] for k in variants]
            savings = [x-y for x, y in zip(a, b)]
            summary[key] = dict(library_ns=median(a), paired_ns=median(b), saved_ns=median(savings),
                                faster_pairs=sum(x > 0 for x in savings),
                                saved_pct=median(100*d/x for d, x in zip(savings, a)))
        record = dict(arch=ARCH, flags=FLAGS, output_sha256=digest(expected),
                      torch=torch.__version__, torch_threads=torch.get_num_threads(),
                      cpu_capability=torch.backends.cpu.get_cpu_capability(), summary=summary, paired_ns=pairs)
        print(summary, flush=True)
        (out / "library.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
