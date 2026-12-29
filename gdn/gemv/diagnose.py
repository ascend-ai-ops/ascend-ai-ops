"""Locate an observed direct BF16 mismatch before allowing any CPU library timing."""
import json
from pathlib import Path
import platform
import sys
import tempfile

import torch
from torch.nn import functional as F
from fixture import MID, projections, logits, digest, down, round_bf16, swiglu
from host import prepare


def error(a, b):
    assert a.shape == b.shape and a.isfinite().all() and b.isfinite().all()
    delta = a.float() - b.float()
    return dict(different=int((a != b).sum()), max_abs=delta.abs().max().item(),
                relative_l2=(delta.norm()/b.float().norm()).item())


def main(out):
    assert __debug__ and platform.machine() == "aarch64"
    torch.set_num_threads(1)
    x, w = projections()
    direct = F.linear(x[None, :], w)[0]
    exact = logits()
    target = exact.bfloat16()
    # Independent integer dot on every row. Use chunks to bound temporary storage.
    xi = (x.float()*64).to(torch.int64)
    rows = torch.cat([((part.float()*512).to(torch.int64) * xi).sum(-1) for part in w.split(256)])
    assert torch.equal(rows.float()/32768, exact)
    with tempfile.TemporaryDirectory() as tmp:
        fn, _ = prepare(Path(tmp), out)
        native = torch.empty_like(direct)
        separate = torch.empty(MID, dtype=torch.bfloat16)
        pair = torch.empty_like(separate)
        assert fn(x.data_ptr(), w.data_ptr(), native.data_ptr(), separate.data_ptr(), 0) == 0
        assert fn(x.data_ptr(), w.data_ptr(), None, pair.data_ptr(), 1) == 0
        assert torch.equal(native, target) and torch.equal(pair, separate)
    activation = swiglu(direct, "rne")
    expected = swiglu(target, "rne")
    assert torch.equal(expected, pair)
    # The second row is a duplicate used only to probe shape-dependent CPU dispatch.
    two = F.linear(x.repeat(2, 1), w)
    assert torch.equal(two[0], two[1])
    report = dict(arch=platform.machine(), torch=torch.__version__, weight_sha256=digest(w),
                  capabilities=torch.backends.cpu.get_cpu_capability(),
                  integer_reference_matches_float=True,
                  direct_vs_exact_rne=error(direct, target),
                  direct_vs_exact_truncated=error(direct, round_bf16(exact, "truncate")),
                  same_values_m2_vs_rne=error(two[0], target), m2_vs_m1=error(two[0], direct),
                  direct_activation_vs_reference=error(activation, expected),
                  native_vs_integer_rne=error(native, target),
                  native_activation_vs_reference=error(pair, expected),
                  direct_down_vs_native=error(down(activation[None, :]), down(pair[None, :])),
                  exact_replacement=torch.equal(native, direct) and torch.equal(pair, activation))
    print(report, flush=True)
    (out / "diagnose.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
