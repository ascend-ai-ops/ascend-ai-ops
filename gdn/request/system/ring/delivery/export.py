"""Build cumulative FLA patches, apply each from scratch and check the handoff offline."""
from hashlib import sha256
import difflib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
RING = HERE.parent
sys.path.insert(0, str(RING))
import source


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main(work, out):
    assert __debug__
    base, test = source.prepare(work)
    base = base.parents[len(Path(source.HEADER).parts)-1]
    test = test.parents[len(Path(source.HEADER).parts)-1]
    delivery = work / "package"
    delivery.mkdir()
    for doc in ("README.md", "verify.py"):
        shutil.copyfile(HERE / doc, delivery / doc)
    for file in source.PIN:
        if not file.startswith(source.KERNEL):
            (delivery / file).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(base / file, delivery / file)
    stages = dict(original=dict(files=source.PIN, flags=[]))
    flags = []
    for label, root, report, macro in (
        ("events", RING, "ring.json", "MERGE_RING_EVENT"),
        ("rows", RING / "rows", "rows.json", "RING_ROWS"),
        ("tile", RING / "rows/tile", "compact.json", "COMPACT_UPDATE"),
        ("hybrid", RING / "rows/tile/hybrid", "shared.json", "HYBRID_SLOT"),
    ):
        if label != "events":
            subprocess.run(["git", "apply", root / f"{label}.patch"], cwd=test, check=True)
        flags.append(f"-DFLA_GDN_A2_{macro}=1")
        files = {file:digest(test / file) for file in source.PIN}
        changes = [k for k in files if files[k] != source.PIN[k]]
        update = source.KERNEL + "causal_conv1d_update.h"
        assert changes == ([source.HEADER, update] if label in ("tile", "hybrid") else [source.HEADER])
        for arch in ("aarch64", "x86_64"):
            evidence = read(root / "evidence" / arch / report)
            assert evidence["candidate_header"] == files[source.HEADER]
            assert evidence.get("candidate_update", source.PIN[update]) == files[update]
            assert evidence["sources"] == source.PIN
        patch = delivery / f"{label}.patch"
        delta = []
        for file in changes:
            delta.extend(difflib.unified_diff((base/file).read_text().splitlines(True),
                                             (test/file).read_text().splitlines(True),
                                             "a/"+file, "b/"+file))
        patch.write_text("".join(delta))
        stages[label] = dict(files=files, flags=list(flags), patch=patch.name,
                             evidence=read(root / "evidence/index.json")["run"])
    bundle = {str(f.relative_to(delivery)):digest(f) for f in sorted(delivery.rglob("*")) if f.is_file()}
    manifest = dict(repo=source.REPO, revision=source.REV, stages=stages, bundle=bundle)
    (delivery / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    target = out / "gdn-fla-update.zip"
    with zipfile.ZipFile(target, "w") as archive:
        for name in sorted([*bundle,"manifest.json"]):
            item = zipfile.ZipInfo(name)
            item.external_attr = 0o100644 << 16
            archive.writestr(item,(delivery/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    check = work / "unpacked"
    with zipfile.ZipFile(target) as archive:
        archive.extractall(check)
    for label, meta in stages.items():
        root = work / f"check-{label}"
        shutil.copytree(base,root)
        if label != "original":
            subprocess.run(["git","apply","--whitespace=error",check/meta["patch"]],cwd=root,check=True)
        subprocess.run([sys.executable,check/"verify.py",root,label],check=True)
    report = dict(arch=platform.machine(), sha256=digest(target), manifest=manifest)
    (out/"delivery.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        main(Path(temp),Path(sys.argv[1]).resolve())
