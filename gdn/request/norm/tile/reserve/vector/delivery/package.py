# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Build and round-trip the source kit using archived CPU results only."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import zipfile

from kit import HEADER

HERE = Path(__file__).resolve().parent
VECTOR = HERE.parent
RESERVE = VECTOR.parent
sys.path.insert(0, str(VECTOR))
import units
sys.path.insert(0, str(RESERVE / "delivery"))
import export as base
from export import copy, digest, read

BASE_ARCHIVE = base.HERE / "evidence/generated/gdn-tilelang-ub.zip"
BASE_PIN = "6bad13bb94caeca5d9cba9c829e7c995dbf2a972d50b49f9ee3ba77cc995a80f"
CODEGEN_H = "src/target/codegen_ascend.h"
TARGET = "src/target/rt_mod_ascend.cc"
BLOBS = {**base.BLOBS, CODEGEN_H: "0daa8649393089840a8e083de4716563354b7165",
         TARGET: "e1d47f08dd37dd6a30e0a73887d5930a4bea0af2"}
ATTRIBUTE = "tl.gdn_norm_16x128_vector"
LABELS = (("prefill", 64), ("decode", 1))


def archived_base(work):
    if BASE_ARCHIVE.is_file():
        return BASE_ARCHIVE
    # Source-only checkouts may omit *.zip. Rebuild just the stored bytes
    # from the archived manifest and original files, then enforce the same pin.
    seed = work / "seed"
    original = read(base.HERE / "evidence/aarch64/delivery.json")["manifest"]
    for name in ("LICENSE", "LICENSE-SCOPE.md", "ANTHROPIC-POLICY.md"):
        copy(base.GDN.parent / name, seed / name)
    for name in ("README.md", "frontend.py", "verify.py"):
        copy(base.HERE / name, seed / name)
    for patch in (base.SCRATCH / "common.patch", base.SCRATCH / "kernel.patch", RESERVE / "codegen.patch"):
        copy(patch, seed / "patches" / patch.name)
    copy(base.GDN / "LICENSE.tilelang", seed / "LICENSE.tilelang")
    for name in (base.BASE, base.TUNED):
        copy(base.TILE / "kernel.py", seed / name)
    base.apply((seed / base.TUNED).parent, [seed / "patches/kernel.patch"], kernel=True)
    target = work / BASE_ARCHIVE.name
    base.pack(seed, target, original)
    return target


def reuse(package):
    source = archived_base(package.parent)
    assert digest(source) == BASE_PIN
    with zipfile.ZipFile(source) as archive:
        prior = json.loads(archive.read("manifest.json"))
        assert prior["repo"] == base.REPO and prior["revision"] == base.REV
        assert sorted(archive.namelist()) == sorted([*prior["bundle"], "manifest.json"])
        for arch in base.ARCHES:
            old = read(base.HERE / "evidence" / arch / "delivery.json")
            assert old["arch"] == arch and old["manifest"] == prior
            assert old["sha256"] == BASE_PIN and old["apply_and_revert"]
        for name, expected in prior["bundle"].items():
            data = archive.read(name)
            assert sha256(data).hexdigest() == expected
            if name not in ("README.md", "frontend.py", "verify.py"):
                path = package / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
    for name in ("README.md", "frontend.py", "kit.py"):
        copy(HERE / name, package / name)
    copy(VECTOR / "vector.patch", package / "patches/vector.patch")
    return prior


def sources(package, root, prior):
    # Only the five files touched or pinned by the two stages are fetched.
    for name, pin in BLOBS.items():
        if name == "LICENSE":
            data = (package / "LICENSE.tilelang").read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/{base.REPO}/{base.REV}/{name}"
            data = subprocess.check_output(["curl", "-fsSL", "--retry", "3", "--max-time", "45", url])
        assert base.blob(data) == pin
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)

    def snapshot():
        result = {name: digest(root / name) for name in BLOBS}
        result[HEADER] = digest(root / HEADER) if (root / HEADER).exists() else None
        return result

    original = snapshot()
    base.apply(root, [package / "patches/common.patch", package / "patches/codegen.patch"])
    reserve = snapshot()
    for stage, hashes in (("original", original), ("patched", reserve)):
        assert all(hashes[k] == v for k, v in prior["upstream"][stage].items())
    base.apply(root, [package / "patches/vector.patch"], kernel=True)
    generated = units.install(root)
    assert generated == root / HEADER
    copy(generated, package / "generated/gdn_vector_units.h")
    return {"original": original, "reserve": reserve, "vector": snapshot()}


def test_registration(root):
    # The private plugin used a separate TVM registry key. Keep the upstream
    # key in the deliverable, and bind those exact bytes to the tested copy.
    source = (root / TARGET).read_bytes()
    official = b'TVM_REGISTER_GLOBAL("target.build.tilelang_ascend")'
    private = b'TVM_REGISTER_GLOBAL("target.build.tilelang_ascend_gdn_reserve")'
    assert source.count(official) == 1 and private not in source
    return sha256(source.replace(official, private)).hexdigest()


def evidence(arch, package, prior, stages, plugin_sha):
    generated, pins, facts = base.evidence(arch, package, {
        "original": stages["original"], "patched": stages["reserve"]})
    assert generated == prior["generated"] and facts == prior["evidence"][arch]
    path = VECTOR / "evidence" / arch / "vector.json"
    v = read(path)
    assert v["arch"] == arch and v["sources"] == pins == prior["pins"]
    assert v["prior"] == facts["replay"] and v["stage"] == "verified" and v["native_calls"] == 5
    assert not v["device_compile"] and not v["device_schedule_verified"] and not v["device_timing"]
    assert v["allowlist"] == stages["vector"][HEADER] == digest(package / "generated/gdn_vector_units.h")
    assert v["units"] == {"codegen_ascend.cc": stages["vector"][base.CODE], "rt_mod_ascend.cc": plugin_sha}
    assert v["codegen_h"] == stages["vector"][CODEGEN_H]
    assert v["patches"]["vector.patch"] == digest(package / "patches/vector.patch")
    assert v["patches"]["replay.patch"] == digest(VECTOR / "replay.patch")
    assert v["original"]["license_sha256"] == digest(package / "LICENSE.tilelang")
    assert v["original"]["template_sha256"] == stages["vector"][base.HEADER]
    assert v["original"]["patched_kernel_sha256"] == digest(package / base.TUNED)
    assert v["attribute"] == ATTRIBUTE and v["ub_bytes"] == 58304
    assert v["same_layout_fallback"] == v["kernels"]["decode"]["mixed"]
    assert v["source_plan"] == {
        "mixed": {"planned_aiv": 158, "planned_aic": 79},
        "vector": {"planned_aiv": 158, "planned_aic": 0}}
    native = read(base.NATIVE / "evidence" / arch / "native.json")
    original = read(RESERVE / "evidence" / arch / "reserve.json")
    assert v["abi"] == native["abi"] and v["libs"] == native["libs"]
    assert v["counts"] == original["counts"] and v["aiv_replayed"] == 158 and v["launches"] == 16
    for step, old in zip(v["steps"], original["steps"], strict=True):
        assert all(step[k] == old[k] for k in ("offset", "x", "norm"))
        assert step["archived_projection_match"] == (step["projected"] == old["projected"])
    outputs = {}
    for label, tokens in LABELS:
        item = v["kernels"][label]
        assert item["tokens"] == tokens and item["layout"] == native["native"][label]["layout"]
        assert item["previous_sha256"] == generated[label]["enabled"]["sha256"] == units.PINS[label]
        outputs[label] = {}
        for mode, folder, key in (("mixed", RESERVE, "previous_sha256"), ("vector", VECTOR, "sha256")):
            src = folder / "evidence/generated" / f"{label}.cc"
            text = src.read_text()
            blocks = tokens * (1 if mode == "mixed" else 2)
            assert digest(src) == item[key] and item[mode]["blocks"] == blocks
            assert text.count(f"main_kernel<<<{blocks}, nullptr, stream>>>") == 1
            assert text.count("pipe.InitBuffer(ascend_ub, 58304);") == 1
            assert ("__global__ __vector__" in text) == (mode == "vector")
            outputs[label][mode] = dict(sha256=digest(src), bytes=58304, **item[mode])
    return outputs, dict(**facts, vector=digest(path))


def frontend(package):
    code = (package / "frontend.py").read_text()
    attrs = {}
    for key in (base.ATTRIBUTE, ATTRIBUTE):
        call = f'fn = fn.with_attr("{key}", 1)'
        assert code.count(call) == 1 and code.index(call) < code.index("tilelang.lower(")
        attrs[key] = code[:code.index(call)].count("\n") + 1
    assert "def lower(kernel, tokens, vector=False):" in code
    for name in ("frontend.py", "kit.py", base.BASE, base.TUNED):
        ast.parse((package / name).read_text(), filename=name)
    return dict(entry="frontend.py", default="mixed", option="--vector", attributes=attrs,
                target="ascendc", platform="A2")


def pack(package, output, doc):
    bundle = {}
    for path in sorted(package.rglob("*")):
        if not path.is_file():
            continue
        assert path.suffix in ("", ".tilelang", ".py", ".patch", ".md", ".h")
        assert not any(part in path.read_text() for part in ("/Users/", "/home/runner/", "/private/var/", "/tmp/"))
        bundle[path.relative_to(package).as_posix()] = digest(path)
    doc["bundle"] = bundle
    (package / "manifest.json").write_text(json.dumps(doc, sort_keys=True, indent=2) + "\n")
    target = output / "gdn-tilelang-vector.zip"
    with zipfile.ZipFile(target, "w") as archive:
        for name in sorted([*bundle, "manifest.json"]):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (package / name).read_bytes(), compress_type=zipfile.ZIP_STORED)
    return target


def main(output, work):
    package, root = work / "package", work / "upstream"
    prior = reuse(package)
    stages = sources(package, root, prior)
    plugin_sha = test_registration(root)
    facts, expected = {}, None
    for arch in base.ARCHES:
        kernels, facts[arch] = evidence(arch, package, prior, stages, plugin_sha)
        assert expected is None or kernels == expected
        expected = kernels
    runs = dict(**prior["runs"], base_package=read(base.HERE / "evidence/index.json")["run"],
                vector=read(VECTOR / "evidence/index.json")["run"])
    assert runs["vector"].endswith("/52669454550")
    patches = dict(prior["patches"])
    patches["vector"] = dict(targets=[CODEGEN_H, base.CODE, TARGET], unidiff_zero=True,
                             sha256=digest(package / "patches/vector.patch"))
    header = dict(target=HEADER, packaged="generated/gdn_vector_units.h", sha256=stages["vector"][HEADER])
    doc = dict(repo=base.REPO, revision=base.REV, upstream=stages, pins=prior["pins"],
               base_package_sha256=BASE_PIN, patches=patches, kernel=prior["kernel"],
               generated_header=header, frontend=frontend(package), generated=expected,
               evidence=facts, runs=runs, private_test_registry_sha256=plugin_sha)
    target = pack(package, output, doc)
    kit = work / "unpacked"
    with zipfile.ZipFile(target) as archive:
        archive.extractall(kit)
    # Verify the actual unpacked entry points, including removal and creation
    # of the generated header. No TileLang build or consumer replay is run.
    for action in ("vector", "rollback", "restore", "prepare", "install"):
        subprocess.run([sys.executable, kit / "kit.py", root, action], check=True)
    subprocess.run([sys.executable, kit / "frontend.py", "--help"], check=True)
    result = dict(arch=platform.machine(), sha256=digest(target), manifest=doc, apply_and_revert=True,
                  header_roundtrip=True, replay_reused=True, device_compile=False)
    (output / "delivery.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / (target.name + ".sha256")).write_text(f"{digest(target)}  {target.name}\n")
    print(target.name, digest(target), flush=True)


if __name__ == "__main__":
    assert __debug__
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(sys.argv[1]).resolve(), Path(tmp))
