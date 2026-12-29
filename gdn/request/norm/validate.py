"""Follow packed GDN z and a 16:32 head map to the output projection and next input."""
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "single"))
# Import this first so the two existing input preparation modules bind as before.
import run
import torch
from project import consume, digest, weights

consumer = run.load("gdn_recurrent", HERE.parent / "recurrent" / "consumer.py")
norm_source = run.load("gdn_norm_source", HERE / "source.py")
projections = consumer._projections
reference = consumer._reference
accesses = consumer._accesses


def grouped_inputs(offset, n):
    q, k, v = projections(offset, n)
    return q[:, :16].contiguous(), k[:, :16].contiguous(), v


def grouped_reference(q, k, *args):
    return reference(q.repeat_interleave(2, dim=1), k.repeat_interleave(2, dim=1), *args)


def grouped_addresses(*args):
    for name, start, length in accesses(*args):
        if name in ("q", "k"):
            # Head 2h and head 2h+1 read K/Q head h. Token stride is 16 heads.
            assert start % 128 == 0 and length == 128
            start = (start // 256) * 128
        yield name, start, length


class Normalized:
    def __init__(self, root, candidate, variants, captures):
        self.candidate = candidate
        self.obj, mod = variants["candidate" if candidate else "original"]
        self.obj.weight = weights()[0]
        self.mod = mod
        self.kernel = mod._layer_norm_fwd_1pass_kernel_npu.fn.fn
        self.recurrent = consumer.Engine(root, False)
        self.records, self.captures = [], captures

    @torch.no_grad()
    def step(self, g, beta, initial, offset, cache, slot):
        with patch.multiple(consumer, _projections=grouped_inputs, _reference=grouped_reference,
                            _accesses=grouped_addresses):
            x, final = self.recurrent.step(g, beta, initial, offset, cache, slot)
        seen = []
        live = len(x)
        def observe(*args, **kw):
            source, y, weight, bias, z, mean, rstd = args[:7]
            assert source.data_ptr() == x.data_ptr() and weight.data_ptr() == self.obj.weight.data_ptr()
            assert z.ndim == 3 and z.storage_offset() == 8192
            assert z.stride()[-2:] == (128, 1) and (live == 1 or z.stride(0) == 12288)
            assert mean is None and bias is None and kw["NORM_BEFORE_GATE"] and kw["IS_RMS_NORM"]
            assert (rstd is None) == self.candidate
            assert kw["BLOCK_M"] == (32 if self.candidate and live == 1 else 64)
            seen.append((rstd, y, kw["BLOCK_M"], kw["Z_HEADS"]))

        with patch.object(self.kernel, "pre_run_hooks", [observe]):
            projected, record = consume(x, offset, self.obj, "truncate")
        (stats, output, rows, heads), = seen
        assert record["norm"] == digest(output)
        if stats is not None:
            assert stats.shape == (live * 32,) and stats.isfinite().all()
        record.update(stats_bytes=0 if stats is None else stats.nbytes, block_rows=rows, z_heads=heads)
        if self.candidate:
            prior = self.captures[offset]
            for key in ("x", "gate", "norm", "projected", "selected"):
                assert record[key] == prior[key], (key, offset)
        else:
            self.captures[offset] = record
            # Local CPU tensor data for the second DSL in this same hosted job.
            # No raw tensors are uploaded or taken from a live service.
            torch.save(x, Path(os.environ["RUNNER_TEMP"]) / f"observed-{offset}.pt")
        self.records.append(record)
        return projected, final

    def report(self):
        steps = self.recurrent.report()
        assert len(self.records) == 16
        saved = sum(s["stats_bytes"] for s in self.records)
        assert saved == (0 if self.candidate else 79 * 32 * 4)
        return dict(recurrent=steps, normalization=self.records, stats_bytes=saved,
                    qk_heads=16, value_heads=32, out_weight=digest(weights()[1]))


def main(out):
    assert __debug__
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as temp:
        variants = norm_source.variants(Path(temp))
        captures = {}
        run.main(out, lambda root, candidate: Normalized(root, candidate, variants, captures))
        # Independent call outside the out= inference path still needs statistics.
        _, mod = variants["candidate"]
        x = torch.ones((32, 128), dtype=torch.bfloat16)
        y, mean, rstd = mod.layer_norm_fwd_npu(x, weights()[0], None, 1.e-6, z=x,
                                             is_rms_norm=True, norm_before_gate=True)
        assert mean is None and rstd.shape == (32,) and rstd.isfinite().all()
        assert y.shape == x.shape and y.isfinite().all()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
