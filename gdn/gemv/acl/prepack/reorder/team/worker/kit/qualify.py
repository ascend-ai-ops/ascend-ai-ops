# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Read one worker's original oneDNN trace. Emit counts only, without log contents."""
import json
from pathlib import Path
import sys

WEIGHTS = (("2560", "18432"), ("9216", "2560"))
PREFILL, DECODE = "BA4b4a", "BA16a32b2a"


def scan(lines):
    stats = {f"{k}x{n}": dict(to_decode=0, to_prefill=0, acl=0, sve=0) for k, n in WEIGHTS}
    for line in lines:
        tail = line.partition("primitive,exec,cpu,")[2].strip()
        if not tail or "bf16" not in tail:
            continue
        # Reports may retain the timing field or drop it during archival.
        shape = tail.split(",")[-1]
        if "x" not in shape:
            shape = tail.split(",")[-2]
        for k, n in WEIGHTS:
            key = f"{k}x{n}"
            counts = stats[key]
            if tail.startswith("reorder,") and shape == key:
                for a, b, direction in ((PREFILL, DECODE, "to_decode"), (DECODE, PREFILL, "to_prefill")):
                    if f"src:bf16::blocked:{a}::f0 dst:bf16::blocked:{b}::f0" in tail:
                        counts[direction] += 1
            for m, impl, layout, name in ((64, "gemm:acl", PREFILL, "acl"), (1, "brg:sve_128", DECODE, "sve")):
                if (tail.startswith(f"matmul,{impl},") and shape == f"{m}x{k}:{key}"
                        and f"wei:bf16:a:blocked:{layout}::f0" in tail):
                    counts[name] += 1
    return dict(observed=all(min(counts.values()) > 0 for counts in stats.values()), counts=stats)


if __name__ == "__main__":
    with Path(sys.argv[1]).open(errors="replace") as trace:
        report = scan(trace)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["observed"] else 2)
