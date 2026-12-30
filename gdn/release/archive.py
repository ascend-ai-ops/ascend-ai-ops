# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Bundle existing Actions artifacts without rebuilding or executing any models."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
GDN = HERE.parent
WORKER = GDN / "gemv/acl/prepack/reorder/team/worker"
V2 = GDN / "request/system/pipeline/groups"
GROUPS = GDN / "request/system/ring/abi/graph/aligned/groups"
MOVE = GROUPS / "consume/migrate/ascend"
AIV = GDN / "request/norm/tile/reserve/vector/host/lifetime"
PROJECT = V2 / "live/projection"
FULL = PROJECT / "full"
KITS = (
    ("arm", WORKER / "kit", "arm.json", "gdn-arm-worker.zip"),
    ("v2", V2, "three.json", "gdn-v2-three.zip"),
    ("a2", AIV / "kit", "delivery.json", "gdn-a2-vector-kit.zip"),
)


def digest(data):
    return sha256(data).hexdigest()


def collect(inputs):
    files = {"README.md": (HERE / "README.md").read_bytes()}
    for path in (GDN.parent / "LICENSE", GDN.parent / "LICENSE-SCOPE.md", GDN / "LICENSE.vllm",
                 GDN / "LICENSE.tilelang", GDN / "LICENSE.triton"):
        files["licenses/" + path.name] = path.read_bytes()

    def evidence(tag, folder, names):
        root = folder / "evidence"
        for path in sorted(root.rglob("*")):
            if path.name in names and path.is_file() and not path.is_symlink():
                files[f"evidence/{tag}/{path.relative_to(root).as_posix()}"] = path.read_bytes()

    for tag, base, record, kit in KITS:
        evidence(tag, base, {"index.json", record})
        folder = inputs if inputs else base / "evidence/generated"
        raw = (folder / kit).read_bytes()
        manifest = json.loads(files[f"evidence/{tag}/x86_64/{record}"])
        if digest(raw) != manifest["sha256"]:
            raise ValueError(f"wrong source kit: {kit}")
        with ZipFile(io.BytesIO(raw)) as z:
            if z.testzip() is not None:
                raise ValueError(f"corrupt kit: {kit}")
        files[f"{tag}/{kit}"] = raw

    for tag, base, names in (
        ("arm-time", WORKER / "timing", {"timing.json"}),
        ("v2-host", GROUPS / "host", {"three.json"}),
        ("migration", MOVE, {"lower.json", "wide.json", "original.json"}),
        ("lifetime", AIV, {"lifetime.json"}),
        ("capture", V2 / "live/capture", {"capture.json", "wide.json", "handoff.json"}),
        ("projection", PROJECT, {"projection.json", "wide.json", "handoff.json"}),
        ("full", FULL, {"full.json", "failure.md"}),
    ):
        evidence(tag, base, names | {"index.json", "runner.txt"})
    files["full/decode.patch"] = (FULL / "decode.patch").read_bytes()
    files["migration/wide.patch"] = (MOVE / "wide.patch").read_bytes()
    for arch, stage in (("aarch64", "first"), ("x86_64", "paired")):
        prior = files[f"evidence/projection/{arch}/projection.json"]
        result = json.loads(prior)
        rec = json.loads(files[f"evidence/full/{stage}/{arch}/full.json"])
        if (not result["exact"] or len(result["steps"]) != 6 or result["fallback_calls"]
                or rec["prior"] != digest(prior) or not rec["matching_outputs"]
                or rec["manager"]["replays"] != 2 or rec["sources"]["patch"] != digest(files["full/decode.patch"])):
            raise ValueError(f"source or consumer evidence mismatch for {arch}")
    for tag, index in (("full", "full/paired"), ("projection", "projection")):
        revisions = {a["sha"] for a in json.loads(files[f"evidence/{index}/index.json"])["artifacts"]}
        rev, = revisions
        files[tag + "/source-commit.txt"] = (rev + "\n").encode()
    files["SHA256SUMS"] = "".join(f"{digest(v)}  {k}\n" for k, v in sorted(files.items())).encode()
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kits", type=Path, help="folder containing the three original inner ZIP files")
    parser.add_argument("output", type=Path, help="directory for the verified aggregate and its checksum")
    args = parser.parse_args()
    files = collect(args.kits)
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        for name, data in sorted(files.items()):
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(buf) as z:
        if z.testzip() is not None or any(z.read(k) != v for k, v in files.items()):
            raise ValueError("archive verification failed")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "gdn-cpu-handoff.zip"
    path.write_bytes(buf.getvalue())
    checksum = digest(path.read_bytes())
    path.with_suffix(".zip.sha256").write_text(f"{checksum}  {path.name}\n")
    print(checksum, path, len(files))


if __name__ == "__main__":
    main()
