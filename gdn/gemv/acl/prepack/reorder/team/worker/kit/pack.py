# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Assemble an independently reversible Arm CPU source patch, no native rebuild."""
from difflib import unified_diff
from hashlib import sha256
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZipInfo

from qualify import scan

HERE = Path(__file__).resolve().parent
WORKER, TEAM, REORDER = HERE.parents[:3]
GDN = next(p for p in HERE.parents if p.name == "gdn")
TRACE = WORKER / "evidence/aarch64"
REV = "82b186332050086d6d5abc711168eef352d83d9a"
CPP, HEADER = "csrc/cpu/dnnl_helper.cpp", "csrc/cpu/ArmBlockedReorder.h"


def digest(data):
    return sha256(data).hexdigest()


def check():
    build = json.loads((TRACE / "build.json").read_bytes())
    assert build["sources"]["vllm-project/vllm"] == REV and build["target"] == "_C_SVE128"
    assert build["compile"] == digest((WORKER / "compile.py").read_bytes())
    assert (WORKER / "build/evidence/aarch64/build.json").read_bytes() == (TRACE / "build.json").read_bytes()
    result = json.loads((TRACE / "worker.json").read_bytes())
    timed = json.loads((WORKER / "timing/evidence/aarch64/timing.json").read_bytes())
    fallback = json.loads((TEAM / "control/evidence/x86_64/control.json").read_bytes())
    assert result["status"] == "verified" and result["equal_projections"] == 12
    assert result["reorders"] == [12, 4] and result["matmuls"] == [12, 12] and all(result["checks"].values())
    assert timed["vllm"] == REV and timed["status"] == "measured" and len(timed["pairs"]) == 8
    assert fallback["identical_libraries"] and fallback["equal_projections"] == fallback["fallback_calls"] == 12
    verified = {}
    for label in ("original", "candidate"):
        record = json.loads((TRACE / (label + ".json")).read_bytes())
        worker = record["worker"]
        assert worker["threads"] == 3 and worker["acl"] and worker["omp"] == "3"
        assert worker["sha256"] == build["variants"][label]["libraries"][worker["extension"]]
        assert all(timed["workers"][label][key] == v for key, v in worker.items())
        assert all(row[label]["token_ids"] == [r["token_ids"] for r in result["requests"]] for row in timed["pairs"])
        trace = (TRACE / (label + ".txt")).read_text().splitlines()
        verified[label] = scan(trace)
        assert verified[label]["observed"] == (label == "original")
    return build, dict(qualification=verified, worker=result, timing_ns=timed["summary_ns"], fallback=fallback)


def diff(name, before, after):
    header = f"diff --git a/{name} b/{name}\n"
    if before is None:
        header += "new file mode 100644\n"
    delta = unified_diff((before or b"").decode().splitlines(True), after.decode().splitlines(True),
                         "a/" + name if before is not None else "/dev/null", "b/" + name)
    return (header + "".join(delta)).encode()


def main(root, out):
    build, checked = check()
    cpp, header = root / CPP, root / HEADER
    cpp.parent.mkdir(parents=True)
    url = f"https://raw.githubusercontent.com/vllm-project/vllm/{REV}/{CPP}"
    raw = subprocess.check_output(["curl", "-q", "-fsS", "--max-time", "35", "--retry", "2", url])
    assert digest(raw) == build["variants"]["original"]["source"]
    cpp.write_bytes(raw)
    shutil.copyfile(REORDER / header.name, header)
    for item in (REORDER / "blocked.patch", TEAM / "team.patch"):
        subprocess.run(["git", "apply", "--whitespace=error", item], cwd=root, check=True)
    anchor = "#if defined(VLLM_ARM_BF16_BLOCKED_REORDER)"
    assert cpp.read_text().count(anchor) == 1
    cpp.write_text(cpp.read_text().replace(anchor, "#define VLLM_ARM_BF16_BLOCKED_REORDER 1\n"
                                           "#define VLLM_ARM_BF16_REORDER_TEAM 1\n" + anchor))
    installed = {CPP: digest(cpp.read_bytes()), HEADER: digest(header.read_bytes())}
    assert installed[CPP] == build["variants"]["candidate"]["source"]
    material = {"arm.patch": diff(CPP, raw, cpp.read_bytes()) + diff(HEADER, None, header.read_bytes()),
                "installed.sha256": "".join(f"{sha}  {key}\n" for key, sha in installed.items()).encode(),
                "README.md": (HERE / "README.md").read_bytes(), "qualify.py": (HERE / "qualify.py").read_bytes(),
                "LICENSE.vllm": (GDN / "LICENSE.vllm").read_bytes(), "LICENSE": (GDN.parent / "LICENSE").read_bytes(),
                "LICENSE-SCOPE.md": (GDN.parent / "LICENSE-SCOPE.md").read_bytes()}
    report = dict(sources=build["sources"], installed=installed, original=digest(raw), evidence=checked,
                  files={k: digest(v) for k, v in material.items()})
    material["manifest.json"] = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    path = out / "gdn-arm-worker.zip"
    with ZipFile(path, "w") as z:
        for name in sorted(material):
            info = ZipInfo(name)
            info.external_attr = 0o100644 << 16
            z.writestr(info, material[name])
    with ZipFile(path) as z:
        assert z.testzip() is None
        z.extractall(root / "kit")
    cpp.write_bytes(raw)
    header.unlink()
    delta = root / "kit/arm.patch"
    subprocess.run(["git", "apply", "--whitespace=error", delta], cwd=root, check=True)
    subprocess.run(["sha256sum", "-c", root / "kit/installed.sha256"], cwd=root, check=True)
    subprocess.run(["git", "apply", "--reverse", delta], cwd=root, check=True)
    assert cpp.read_bytes() == raw and not header.exists()
    report.update(arch=platform.machine(), restored=True, sha256=digest(path.read_bytes()))
    (out / "arm.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    assert __debug__
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[1]))
