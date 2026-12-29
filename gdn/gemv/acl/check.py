"""One fixed prediction of the default Arm BF16 projection, without dispatch changes."""
import json
import mmap
from pathlib import Path
import platform
import re
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fixture import HIDDEN, MID, digest, down, logits, projections, swiglu

ACL_VERSION = "v52.6.0"
ACL_COMMIT = "007264fa740de5723ebddef16b7bb3657692c088"
BLOCKS, WIDTH = 4, 640


def wheel_acl():
    # SConscript embeds arm_compute::build_information() as a C++ string.
    # Read only the version and revision, never the build arguments.
    version = commit = "unknown"
    path = Path(torch.__file__).resolve().parent / "lib" / "libarm_compute.so"
    try:
        with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
            match = re.search(rb"arm_compute_version=(v?\d+\.\d+\.\d+) Build options: ", data)
            if match:
                version = match[1].decode("ascii")
                tail = data[match.end():match.end() + 8192].split(b"\0", 1)[0]
                revision = re.search(rb" Git hash=(?:b['\"])?([0-9a-f]{40})\b", tail)
                if revision:
                    commit = revision[1].decode("ascii")
    except (OSError, ValueError):
        pass
    return dict(version=version, commit=commit,
                version_matches=None if version == "unknown" else version == ACL_VERSION,
                commit_matches=None if commit == "unknown" else commit == ACL_COMMIT)


def rne(value):
    # Finite FP32 dyadic sums. Round ties to the even high half.
    bits = value.contiguous().view(torch.int32).long() & 0xffffffff
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
    return rounded.short().view(torch.bfloat16)


def references(x, w):
    # Chunk only output rows to bound scratch memory. K boundaries are fixed.
    xi = (x.float() * 64).int()
    parts = []
    for rows in w.split(256):
        wi = (rows.float() * 512).int()
        terms = (wi * xi).reshape(-1, BLOCKS, WIDTH)
        parts.append(terms.sum(-1, dtype=torch.int32))
    partials = torch.cat(parts)
    exact = logits()
    assert torch.equal(exact, partials.sum(1).float() / 32768)
    once = rne(exact)
    assert torch.equal(once.view(torch.int16), exact.bfloat16().view(torch.int16))
    state = torch.zeros_like(exact, dtype=torch.bfloat16)
    for block in partials.unbind(1):
        state = rne(state.float() + block.float() / 32768)
    return state, once


def consume(projection):
    activation = swiglu(projection, "rne")
    output = down(activation[None, :])[0]
    stages = dict(projection=projection, activation=activation, down=output)
    for tensor, size in zip(stages.values(), (2 * MID, MID, HIDDEN), strict=True):
        assert tensor.shape == (size,) and tensor.dtype == torch.bfloat16
        assert tensor.isfinite().all()
    return stages


def compare(actual, reference):
    a, b = actual.view(torch.int16), reference.view(torch.int16)
    indices = torch.nonzero(a != b).flatten()
    first = None
    if indices.numel():
        i = int(indices[0])
        first = dict(index=i, actual_bits=int(a[i]) & 0xffff, reference_bits=int(b[i]) & 0xffff)
    diff = actual.float() - reference.float()
    return dict(elements=a.numel(), bitwise_different=indices.numel(),
                different=int((actual != reference).sum()), first_difference=first,
                max_abs=diff.abs().max().item(),
                relative_l2=(diff.norm() / reference.float().norm()).item())


def main(folder):
    if not __debug__ or platform.machine() != "aarch64":
        raise RuntimeError("Requires an AArch64 CPU with Python assertions enabled")
    torch.set_num_threads(1)
    x, w = projections()
    assert HIDDEN == BLOCKS * WIDTH == 2560 and MID == 9216
    backend = torch.backends.mkldnn
    print("BEGIN default projection", flush=True)
    direct = F.linear(x[None, :], w)[0]
    print("END default projection", flush=True)
    blocked, once = references(x, w)
    results = dict(direct=consume(direct), blocked=consume(blocked), fp32=consume(once))
    checks = {}
    for a, b in (("direct", "blocked"), ("direct", "fp32"), ("blocked", "fp32")):
        checks[f"{a}_vs_{b}"] = {
            stage: compare(tensor, results[b][stage]) for stage, tensor in results[a].items()
        }
    if any(item["bitwise_different"] for item in checks["direct_vs_blocked"].values()):
        verdict = "rejected"
    elif checks["direct_vs_fp32"]["projection"]["bitwise_different"] == 0:
        verdict = "inconclusive"
    else:
        verdict = "matched"
    report = dict(
        arch=platform.machine(), torch=torch.__version__, acl=wheel_acl(),
        mkldnn=dict(available=backend.is_available(), enabled=backend.enabled,
                    acl=backend.is_acl_available()),
        input_sha256=digest(x), weight_sha256=digest(w),
        prediction=dict(blocks=BLOCKS, width=WIDTH, rounding="bf16_rne_after_each_block",
                        source_version=ACL_VERSION, source_commit=ACL_COMMIT),
        integer_reference_matches_float=True,
        sha256={name: {stage: digest(t) for stage, t in stages.items()}
                for name, stages in results.items()},
        comparisons=checks, verdict=verdict,
    )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "acl.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
