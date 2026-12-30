"""Build cumulative FLA stable ABI source patches and verify rollback from the ZIP."""
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from stage import apply_patch, digest

HERE = Path(__file__).resolve().parent
ABI = HERE.parent
sys.path.insert(0, str(ABI.parent))
import source

PIN = json.loads((ABI / "pin.json").read_text())
SRC = "torch_custom/fla_npu/csrc/"
COMMON = SRC + "src/stable_causal_conv1d_common.cpp"
EXEC = SRC + "include/stable/exec.h"
UPDATE = SRC + "src/stable_causal_conv1d_update.cpp"
VENDOR = SRC + "include/torch_stable_abi/"
DOCS = ("LICENSE", "NOTICE", "LICENSES/BSD-3-Clause.txt",
        "LICENSES/CANN-Open-Software-License-Agreement-Version-2.0.txt",
        VENDOR + "LICENSE", VENDOR + "README.md", VENDOR + "MANIFEST.sha256")
CONTEXT = {"vllm-project/vllm-ascend": "5275f4bf77327d27259ec55a613039cce1b95772",
           "vllm-project/vllm": "82b186332050086d6d5abc711168eef352d83d9a",
           "pytorch/pytorch": "v2.9.0 (headers)", "torch": "2.10.0+cpu"}
# Production hashes from pin.json, owner/verify.py and owner/workspace/verify.py.
SERIES = (
    ("reuse", ABI, "abi", 52662290208, PIN["updated"]),
    ("owner", ABI / "owner", "owner", 52666005146,
     "7f75a1de43095ec3b0579d549fa42911423374f8e75b4bc89f86d32a2f3f18de"),
    ("workspace", ABI / "owner/workspace", "workspace", 52669308644,
     "3e8044a9cd84172d732223fa50762125a45e98fcf25f75bab9b4801d7373de7c"),
)
WORKSPACE_EXEC = "7a962af708fe92bd9b36f1f65230e37eae49bfa05e844d4e325fbf4696f48758"


def fetch(root, name):
    raw = f"https://raw.githubusercontent.com/{source.REPO}/{source.REV}/{name}"
    data = subprocess.check_output(["curl", "-fsS", "--max-time", "45", "--retry", "3", raw])
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    assert blob == PIN["original"][name], name
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def provenance(root, label, report, run, files, patches, prior):
    folder = root / "evidence"
    index = json.loads((folder / "index.json").read_text())
    assert index["run"] == f"https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/{run}"
    prefix = "gdn-abi" if label == "reuse" else "gdn-abi-" + label
    artifacts = {item["name"]: item for item in index["artifacts"]}
    records = {}
    for arch in ("aarch64", "x86_64"):
        path = folder / arch / (report + ".json")
        data = json.loads(path.read_text())
        stable = data["stable"]
        assert data["arch"] == arch and data["fla"] == source.REV and not data["device_compile"]
        assert data["ascend"] == CONTEXT["vllm-project/vllm-ascend"]
        assert data["dispatch"]["vllm"] == CONTEXT["vllm-project/vllm"]
        assert stable["torch"] == CONTEXT["torch"] and stable["pin"] == digest(ABI / "pin.json")
        assert stable["updated"] == files[COMMON] and stable["patch"] == patches["reuse"]
        if prior:
            assert stable["prior_manifest"] == prior[arch]["sha256"]
            assert stable["owner_patch"] == patches["owner"] and stable["reuse_sha256"] == PIN["updated"]
        if label == "workspace":
            assert stable["exec_sha256"] == files[EXEC] and stable["workspace_patch"] == patches[label]
            assert stable["device_workspace_measured"] is False
        candidate = data["variants"]["candidate"]
        assert len(candidate["request"]["steps"]) == 16 and candidate["abi"]["calls"] == 15
        assert candidate["abi"]["per_decode"]["out_rank_reads"] == 1
        if label == "owner":
            counts = candidate["abi"]["handles_total"]
            assert counts["output_new"] == counts["output_delete"] == 0
        if label == "workspace":
            counts = candidate["workspace"]["totals"]
            assert counts["empty_new"] == counts["empty_delete"] == 0
            assert counts["allocated"] == counts["released_after_enqueue"] == 1
        records[arch] = dict(artifact=artifacts[f"{prefix}-{arch}"], sha256=digest(path),
                             path=str(path.relative_to(ABI.parents[4])))
    return dict(run=index["run"], records=records)


def export(work, base, package):
    for name in (COMMON, EXEC, UPDATE, *DOCS):
        fetch(base, name)
    for name in DOCS:
        target = package / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base / name, target)
    for name in ("README.md", "stage.py"):
        shutil.copyfile(HERE / name, package / name)
    (package / "ascend-ai-ops").mkdir()
    for name in ("LICENSE", "LICENSE-SCOPE.md"):
        shutil.copyfile(ABI.parents[4] / name, package / "ascend-ai-ops" / name)

    tree = shutil.copytree(base, work / "series")
    original = {name: digest(base / name) for name in (COMMON, EXEC)}
    stages = {"original": dict(files=original, flags=[])}
    prior, patches = {}, {}
    for label, root, report, run, expected in SERIES:
        delta = root / (label + ".patch")
        patches[label] = digest(delta)
        apply_patch(tree, delta)
        files = {name: digest(tree / name) for name in original}
        assert files[COMMON] == expected
        assert files[EXEC] == (WORKSPACE_EXEC if label == "workspace" else original[EXEC])
        evidence = provenance(root, label, report, run, files, patches, prior)
        prior = evidence["records"]
        cumulative = package / f"to-{label}.patch"
        with cumulative.open("w") as out:
            for name in original:
                out.writelines(difflib.unified_diff(
                    (base / name).read_text().splitlines(True), (tree / name).read_text().splitlines(True),
                    "a/" + name, "b/" + name))
        flags = ["-DFLA_STABLE_DEFER_UPDATE_WORKSPACE=1"] if label == "workspace" else []
        stages[label] = dict(files=files, flags=flags, patch=cumulative.name, evidence=evidence,
                             input_patch=str(delta.relative_to(ABI.parents[4])), input_sha256=patches[label])
    manifest = dict(repo=source.REPO, revision=source.REV, context=CONTEXT, stages=stages,
                    pin_sha256=digest(ABI / "pin.json"),
                    unchanged={name: digest(base / name) for name in (UPDATE, *DOCS)},
                    bundle={str(p.relative_to(package)): digest(p) for p in sorted(package.rglob("*")) if p.is_file()})
    (package / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(work, out):
    if not __debug__:
        raise RuntimeError("source checks require Python assertions")
    out.mkdir(parents=True, exist_ok=True)
    base, package, unpacked = work / "original", work / "package", work / "unpacked"
    manifest = export(work, base, package)
    target = out / "gdn-fla-stable-abi.zip"
    with zipfile.ZipFile(target, "w") as archive:
        for name in sorted([*manifest["bundle"], "manifest.json"]):
            item = zipfile.ZipInfo(name)
            item.external_attr = 0o100644 << 16
            archive.writestr(item, (package / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(target) as archive:
        archive.extractall(unpacked)
    checks = {}
    for label, *_ in SERIES:
        tree = shutil.copytree(base, work / label)
        command = [sys.executable, unpacked / "stage.py", tree]
        checks[label] = []
        for action, before, after in [(["apply", label], "original", label), (["rollback"], label, "original")]:
            result = json.loads(subprocess.check_output(command + action))
            assert result == dict(action=action[0], before=before, after=after)
            checks[label].append(result)
        for name in (COMMON, EXEC, UPDATE, *DOCS):
            assert (tree / name).read_bytes() == (base / name).read_bytes()
    report = dict(sha256=digest(target), checks=checks, manifest=manifest)
    (out / "delivery.json").write_text(json.dumps(report, indent=2) + "\n")
    print(target.name, report["sha256"], checks, flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        main(Path(temp).resolve(), Path(sys.argv[1]).resolve())
