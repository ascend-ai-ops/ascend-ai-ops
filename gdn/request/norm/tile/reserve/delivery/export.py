# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Package only reviewed source, then check forward and reverse application offline."""
import ast
from hashlib import sha1, sha256
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
RESERVE = HERE.parent
TILE = RESERVE.parent
GDN = TILE.parents[2]
SCRATCH = TILE / "scratch"
NATIVE = RESERVE / "native"
REPO = "tile-ai/tilelang-ascend"
REV = "89a9364e47a341fffdd65ed94786b1d4f9b6a78c"
CODE = "src/target/codegen_ascend.cc"
HEADER = "src/tl_templates/ascend/common.h"
BLOBS = {CODE: "fe969cd501464375cf839f1e4dda99f78f7ea5e2",
         HEADER: "bb5c485db9081462a4e31fd606558dcd78565d8a",
         "LICENSE": "5104c90367b39d1372f0eb17efdf1be794b96ff1"}
BASE = "example/base/gdn/kernel.py"
TUNED = "example/tuned/gdn/kernel.py"
ARCHES = ("aarch64", "x86_64")
ATTRIBUTE = "tl.gdn_norm_16x128_ub"


def blob(data):
    return sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def apply(root, patches, *, reverse=False, kernel=False):
    args = ["git", "apply", "--whitespace=error"]
    if reverse:
        args.append("--reverse")
    if kernel:
        args.append("--unidiff-zero")
    for flags in (["--check"], []):
        subprocess.run([*args, *flags, *patches], cwd=root, check=True)


def sources(upstream, package):
    for name in ("LICENSE", "LICENSE-SCOPE.md", "ANTHROPIC-POLICY.md"):
        copy(GDN.parent / name, package / name)
    for name in ("README.md", "frontend.py", "verify.py"):
        copy(HERE / name, package / name)
    for patch in (SCRATCH / "common.patch", SCRATCH / "kernel.patch", RESERVE / "codegen.patch"):
        copy(patch, package / "patches" / patch.name)
    copy(GDN / "LICENSE.tilelang", package / "LICENSE.tilelang")
    copy(TILE / "kernel.py", package / BASE)
    copy(TILE / "kernel.py", package / TUNED)
    apply((package / TUNED).parent, [package / "patches/kernel.patch"], kernel=True)
    for name, pin in BLOBS.items():
        if name == "LICENSE":
            data = (package / "LICENSE.tilelang").read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/{REPO}/{REV}/{name}"
            data = subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3", url])
        assert blob(data) == pin
        path = upstream / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    original = {name: digest(upstream / name) for name in BLOBS}
    apply(upstream, [package / "patches/common.patch", package / "patches/codegen.patch"])
    patched = {name: digest(upstream / name) for name in BLOBS}
    return dict(original=original, patched=patched)


def evidence(arch, package, upstream):
    compiler = NATIVE / "evidence" / arch / "native.json"
    replay = RESERVE / "evidence" / arch / "reserve.json"
    tile = SCRATCH / "evidence" / arch / "tile.json"
    norm = SCRATCH / "evidence" / arch / "scratch.json"
    a, b, c = map(read, [compiler, replay, tile])
    assert a["arch"] == b["arch"] == c["arch"] == arch
    assert a["prior"] == digest(replay) and b["tile_sha256"] == digest(tile)
    assert b["archive_sha256"] == digest(norm) and a["sources"]["tilelang"] == [REPO, REV]
    assert c["release"] == b["release"] == REV
    assert a["stage"] == "verified" and a["native_calls"] == 2 and a["reused_consumers"]
    assert not a["device_compile"] and not b["device_compile"] and not b["timing"]
    assert b["tasks"] == 158 and len(b["steps"]) == 16 and len(b["counts"]) == 21
    assert [s["offset"] for s in b["steps"]] == [0, *range(64, 79)]
    assert b["counts"]["repeat_written_elements"] == 79 * 4096
    assert c["license_sha256"] == digest(package / "LICENSE.tilelang")
    assert b["codegen_blob"] == BLOBS[CODE] and c["template_blob"] == BLOBS[HEADER]
    assert b["codegen_sha256"] == a["units"]["codegen_ascend.cc"] == upstream["patched"][CODE]
    assert c["template_original_sha256"] == upstream["original"][HEADER]
    assert a["template"] == c["template_sha256"] == upstream["patched"][HEADER]
    assert b["patch_sha256"] == digest(package / "patches/codegen.patch")
    assert c["template_patch_sha256"] == digest(package / "patches/common.patch")
    assert c["patch_sha256"] == digest(package / "patches/kernel.patch")
    assert c["kernel_sha256"] == digest(package / BASE)
    assert c["patched_kernel_sha256"] == digest(package / TUNED)
    output = {}
    for label, tokens in (("prefill", 64), ("decode", 1)):
        before = SCRATCH / "evidence" / f"{label}.cc"
        after = RESERVE / "evidence/generated" / f"{label}.cc"
        wheel, native, replayed = a["wheel"][label], a["native"][label], b["kernels"][label]
        assert native["tokens"] == wheel["tokens"] == tokens
        assert native["flag"] == wheel["flag"] == 1 and native["platform"] == wheel["platform"] == "A2"
        assert wheel["layout"] == native["layout"] and len(native["layout"]) == 14
        assert max(offset + size for _, offset, size in native["layout"]) == 58304
        assert replayed["drift_fell_back"] and replayed["reservations"] == tokens * 2
        assert digest(before) == replayed["baseline_sha256"] == wheel["sha256"] == c[label]["sha256"]
        assert digest(after) == replayed["sha256"] == native["sha256"]
        assert wheel["ub_bytes"] == b["ub_capacity_before"] == 196352
        assert native["ub_bytes"] == b["ub_capacity_after"] == 58304
        # The wheel kept the full reservation despite the attribute. The prior
        # unmarked candidate emitter was separately checked against these bytes.
        old, new = b"InitBuffer(ascend_ub, 196352)", b"InitBuffer(ascend_ub, 58304)"
        assert before.read_bytes().count(old) == 1
        assert before.read_bytes().replace(old, new) == after.read_bytes()
        output[label] = dict(tokens=tokens,
                             disabled=dict(bytes=196352, sha256=digest(before)),
                             enabled=dict(bytes=58304, sha256=digest(after)))
    return output, a["sources"], dict(wheel_version=c["version"], abi=a["abi"],
                                      native=digest(compiler), replay=digest(replay), tile=digest(tile))


def frontend(package):
    code = (package / "frontend.py").read_text()
    key = f'fn = fn.with_attr("{ATTRIBUTE}", 1)'
    assert code.count(key) == 1 and code.index(key) < code.index("tilelang.lower(")
    for name in ("frontend.py", "verify.py", BASE, TUNED):
        ast.parse((package / name).read_text(), filename=name)
    return dict(entry="frontend.py", attribute=ATTRIBUTE, line=code[:code.index(key)].count("\n") + 1,
                option="--reserve", default=False, target="ascendc", platform="A2")


def pack(package, target, manifest):
    bundle = {}
    for path in sorted(package.rglob("*")):
        if path.is_file():
            assert path.suffix in ("", ".tilelang", ".py", ".patch", ".md")
            text = path.read_text()
            assert not any(prefix in text for prefix in ("/Users/", "/home/runner/", "/private/var/", "/tmp/"))
            bundle[path.relative_to(package).as_posix()] = digest(path)
    manifest["bundle"] = bundle
    (package / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    # Store text verbatim so even different zlib versions yield identical files.
    with zipfile.ZipFile(target, "w") as archive:
        for name in sorted([*bundle, "manifest.json"]):
            entry = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, (package / name).read_bytes(), compress_type=zipfile.ZIP_STORED)


def roundtrip(kit, root, work):
    def check(stage):
        subprocess.run([sys.executable, kit / "verify.py", root, stage], check=True)

    patches = [kit / "patches/common.patch", kit / "patches/codegen.patch"]
    check("patched")
    apply(root, patches[::-1], reverse=True)
    check("original")
    apply(root, patches)
    check("patched")
    apply(root, patches[::-1], reverse=True)
    check("original")
    path = work / "kernel/kernel.py"
    copy(kit / BASE, path)
    apply(path.parent, [kit / "patches/kernel.patch"], kernel=True)
    assert digest(path) == digest(kit / TUNED)
    apply(path.parent, [kit / "patches/kernel.patch"], reverse=True, kernel=True)
    assert digest(path) == digest(kit / BASE)


def main(output, work):
    package, upstream = work / "package", work / "upstream"
    stages = sources(upstream, package)
    evidence_by_arch = {}
    for arch in ARCHES:
        generated, dependencies, facts = evidence(arch, package, stages)
        if evidence_by_arch:
            assert generated == expected and dependencies == pins
        expected, pins = generated, dependencies
        evidence_by_arch[arch] = facts
    runs = {label: read(path / "evidence/index.json")["run"] for label, path in (
        ("replay", RESERVE), ("native", NATIVE), ("scratch", SCRATCH))}
    patches = {
        "common": dict(target=HEADER, sha256=digest(package / "patches/common.patch")),
        "codegen": dict(target=CODE, sha256=digest(package / "patches/codegen.patch")),
        "kernel": dict(target=BASE, sha256=digest(package / "patches/kernel.patch"), unidiff_zero=True),
    }
    kernel = dict(base=BASE, tuned=TUNED, base_sha256=digest(package / BASE), tuned_sha256=digest(package / TUNED))
    manifest = dict(repo=REPO, revision=REV, upstream=stages, patches=patches, kernel=kernel,
                    frontend=frontend(package), generated=expected, pins=pins, evidence=evidence_by_arch, runs=runs)
    target = output / "gdn-tilelang-ub.zip"
    pack(package, target, manifest)
    kit = work / "unpacked"
    with zipfile.ZipFile(target) as archive:
        archive.extractall(kit)
    roundtrip(kit, upstream, work)
    result = dict(arch=platform.machine(), sha256=digest(target), manifest=manifest,
                  apply_and_revert=True, replay_reused=True, device_compile=False)
    (output / "delivery.json").write_text(json.dumps(result, indent=2) + "\n")
    print(target.name, result["sha256"], flush=True)


if __name__ == "__main__":
    assert __debug__
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(sys.argv[1]).resolve(), Path(tmp))
