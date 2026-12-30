# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Assemble the final sources without a wheel, prior ZIP, build or operator run."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
LIFE, HOST, VECTOR = HERE.parents[:3]
CONSUMER = VECTOR / "consumer"
DELIVERY = VECTOR / "delivery"
GENERATED = LIFE / "evidence/generated"
sys.path.insert(0, str(DELIVERY))
import package as previous
from package import base, copy, digest, read

PLUGIN = "5275f4bf77327d27259ec55a613039cce1b95772"
GDN = "vllm_ascend/attention/gdn.py"
BINDING = "vllm_ascend/ops/tilelang/gdn_a2_norm.py"
ARCHIVE = "gdn-a2-vector-kit.zip"


def fetch(repo, rev, name, path, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-fsSL", "--max-time", "60", "--retry", "3",
                    f"https://raw.githubusercontent.com/{repo}/{rev}/{name}", "-o", path], check=True)
    assert digest(path) == expected


def compare_receipts(doc, kit):
    records = {}
    for arch in base.ARCHES:
        src = LIFE / "evidence" / arch / "lifetime.json"
        h = HOST / "evidence" / arch / "host.json"
        c = CONSUMER / "evidence" / arch / "feedback.json"
        life, host, feedback = map(read, (src, h, c))
        assert life["arch"] == host["arch"] == feedback["arch"] == arch
        assert life["stage"] == host["stage"] == "verified"
        assert life["host"] == digest(h) and life["feedback"] == digest(c) == host["feedback"]
        assert feedback["equal_request"] and feedback["first_difference"] is None
        assert life["patch"] == digest(LIFE / "lifetime.patch")
        assert life["host_patch"] == host["patch"] == digest(HOST / "host.patch")
        assert life["binding_patch"] == digest(GENERATED / "binding.patch")
        assert life["sources"] == doc["pins"] and life["native_calls"] == 5
        assert not any(life[k] for k in ("device_compile", "device_execution", "device_timing"))
        for label, tokens in previous.LABELS:
            k = life["kernels"][label]
            assert k["sha256"] == digest(GENERATED / f"{label}.cc")
            assert k["host_sha256"] == host["kernels"][label]["sha256"]
            assert k["tokens"] == tokens and k["vector"]["blocks"] == tokens * 2
            assert k["cube_buffers"] == 0 and k["ub_bytes"] == 58304
            assert k["event_pairs"] == ["MTE2_V", "V_MTE3"]
            assert k["previous_sha256"] == doc["generated"][label]["mixed"]["sha256"]
        fields = (life["kernels"], life["units"], life["binding"], life["allowlist"],
                  life["codegen_h"], host["units"], feedback["sources"]["updated"])
        if records:
            assert fields == expected
        else:
            expected = fields
        records[arch] = dict(lifetime=digest(src), host=digest(h), feedback=digest(c))
        copy(src, kit / "evidence" / arch / "lifetime.json")
    return life, host, feedback["sources"], records


def backend(work, kit, doc, life, host):
    # Track just the fixed input files in an isolated temporary index. No commits.
    clean = work / "tilelang"
    original = doc["upstream"]["original"]
    for name, blob in previous.BLOBS.items():
        if name == "LICENSE":
            copy(kit / "LICENSE.tilelang", clean / name)
        else:
            fetch(base.REPO, base.REV, name, clean / name, original[name])
        assert base.blob((clean / name).read_bytes()) == blob
    built = work / "build"
    shutil.copytree(clean, built)
    subprocess.run(["git", "init", "-q"], cwd=built, check=True)
    subprocess.run(["git", "add", "."], cwd=built, check=True)
    base.apply(built, [base.SCRATCH / "common.patch", VECTOR.parent / "codegen.patch"])
    base.apply(built, [VECTOR / "vector.patch"], kernel=True)
    header = previous.units.install(built)
    assert {p: digest(built / p) for p in original} == doc["upstream"]["vector"]
    for delta, receipt in ((HOST / "host.patch", host), (LIFE / "lifetime.patch", life)):
        base.apply(built, [delta])
        assert digest(built / base.CODE) == receipt["units"]["codegen_ascend.cc"]
        assert previous.test_registration(built) == receipt["units"]["rt_mod_ascend.cc"]
    final = {p: digest(built / p) for p in original}
    assert final[previous.HEADER] == life["allowlist"] and final[previous.CODEGEN_H] == life["codegen_h"]
    assert final[base.HEADER] == life["original"]["template_sha256"]
    copy(header, kit / "generated/gdn_vector_units.h")
    copy(built / base.HEADER, kit / base.HEADER)
    # Header is a new untracked file. The installer adds its exact bytes with the diff.
    delta = subprocess.check_output(["git", "diff", "--no-ext-diff", "--no-color", "--", "src"], cwd=built)
    assert delta.count(b"diff --git ") == 4 and b"gdn_vector_units.h" in delta
    (kit / "patches").mkdir()
    (kit / "patches/tilelang.patch").write_bytes(delta)
    return clean, dict(original=original, vector=final)


def consumer(work, kit, life, src):
    repo = "vllm-project/vllm-ascend"
    assert src["plugin"] == PLUGIN and src["patch"] == digest(CONSUMER / "consumer.patch")
    assert src["binding"] == life["previous_binding"] == digest(CONSUMER / "binding.py")
    clean, built = work / "plugin", work / "updated"
    fetch(repo, PLUGIN, GDN, clean / GDN, src["gdn"])
    shutil.copytree(clean, built)
    copy(CONSUMER / "binding.py", built / BINDING)
    base.apply(built, [CONSUMER / "consumer.patch", GENERATED / "binding.patch"])
    assert digest(built / GDN) == src["updated"] and digest(built / BINDING) == life["binding"]
    copy(CONSUMER / "consumer.patch", kit / "consumer/consumer.patch")
    copy(built / BINDING, kit / "consumer/binding.py")
    for label, n in previous.LABELS:
        assert f'{n}: "{life["kernels"][label]["sha256"]}"' in (built / BINDING).read_text()
    return clean, dict(repo=repo, revision=PLUGIN, upstream=dict(
        original={GDN: src["gdn"], BINDING: None}, vector={GDN: src["updated"], BINDING: life["binding"]}))


def bundle(kit, out, manifest):
    files = {}
    for path in sorted(kit.rglob("*")):
        if not path.is_file():
            continue
        text = path.read_text()
        if path.suffix == ".py":
            ast.parse(text)
        assert not any(token in text for token in ("/Users/", "/home/runner/", "/private/var/", "/tmp/"))
        files[path.relative_to(kit).as_posix()] = digest(path)
    manifest["bundle"] = files
    (kit / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    target = out / ARCHIVE
    with zipfile.ZipFile(target, "w") as z:
        for name in sorted([*files, "manifest.json"]):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, (kit / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    return target


def main(work, out):
    kit = work / "kit"
    for name in ("README.md", "kit.py"):
        copy(HERE / name, kit / name)
    for name in ("LICENSE", "LICENSE-SCOPE.md", "ANTHROPIC-POLICY.md"):
        copy(base.GDN.parent / name, kit / name)
    for name in ("LICENSE.tilelang", "LICENSE.vllm"):
        copy(base.GDN / name, kit / name)
    doc = read(DELIVERY / "evidence/x86_64/delivery.json")["manifest"]
    assert doc["repo"] == base.REPO and doc["revision"] == base.REV
    life, host, src, records = compare_receipts(doc, kit)
    tl, upstream = backend(work, kit, doc, life, host)
    asc, plugin = consumer(work, kit, life, src)
    copy(base.TILE / "kernel.py", kit / base.TUNED)
    base.apply((kit / base.TUNED).parent, [base.SCRATCH / "kernel.patch"], kernel=True)
    assert digest(kit / base.TUNED) == life["original"]["patched_kernel_sha256"]
    copy(DELIVERY / "frontend.py", kit / "frontend.py")
    assert digest(kit / "frontend.py") == doc["bundle"]["frontend.py"]
    generated = {}
    for label, _ in previous.LABELS:
        k = life["kernels"][label]
        generated[label] = dict(mixed=doc["generated"][label]["mixed"],
                                vector=dict(sha256=k["sha256"], bytes=k["ub_bytes"], **k["vector"]))
        copy(GENERATED / f"{label}.cc", kit / f"generated/{label}.cc")
    manifest = dict(repo=base.REPO, revision=base.REV, upstream=upstream, consumer=plugin,
                    kernel=dict(tuned=base.TUNED, tuned_sha256=digest(kit / base.TUNED)),
                    frontend=doc["frontend"], generated=generated, evidence=records, pins=doc["pins"],
                    runs={p.name: read(p / "evidence/index.json")["run"] for p in (LIFE, HOST, CONSUMER)})
    target = bundle(kit, out, manifest)
    unpacked = work / "unpacked"
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None and sorted(z.namelist()) == sorted([*manifest["bundle"], "manifest.json"])
        z.extractall(unpacked)
    assert read(unpacked / "manifest.json") == manifest
    for root, flags in ((tl, []), (asc, ["--consumer"])):
        for action in ("original", "install", "vector", "rollback", "original"):
            subprocess.run([sys.executable, unpacked / "kit.py", root, action, *flags], check=True)
    subprocess.run([sys.executable, unpacked / "frontend.py", "--help"], check=True)
    report = dict(arch=platform.machine(), sha256=digest(target), manifest=manifest, apply_and_revert=True,
                  consumer_roundtrip=True, rebuilt_backend=False, replayed=False, device_compile=False)
    (out / "delivery.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / (ARCHIVE + ".sha256")).write_text(f"{digest(target)}  {ARCHIVE}\n")


if __name__ == "__main__":
    assert __debug__ and platform.machine() == "x86_64"
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[1]).resolve())
