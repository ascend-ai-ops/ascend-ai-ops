# SPDX-License-Identifier: Apache-2.0
"""Replay the exact plugin patch order, validate two archived handoffs and round-trip the kit."""
import ast
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import stage

ROW = HERE.parents[1] / "single/row"
BOUNDED = ROW / "join/capacity/bounded"
GRAPH = HERE.parent / "ring/abi/graph"
PADDING = GRAPH / "padded"
ALIGN = GRAPH / "aligned"
HYBRID = "vllm_ascend/worker/v2/model_states/mamba_hybrid.py"
ARCHES = ("aarch64", "x86_64")
ROW_PIN = "b90402ff28e6fa31686221ddda5d590ec29133d639973d6148a3424fc4e5f6b6"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return stage.sha(path.read_bytes())


def evidence(arch):
    facts, hashes = {}, {}
    for path, name in [(ROW, "request"), (BOUNDED, "bounded"), (GRAPH, "graph"),
                       (PADDING, "padding"), (ALIGN, "aligned")]:
        index = path / "evidence/index.json"
        file = path / "evidence" / arch / (name + ".json")
        info = read(file)
        assert info["arch"] == arch
        facts[name] = info
        hashes[name] = dict(run=read(index)["run"], index_sha256=digest(index), sha256=digest(file))
    row, tables, graph, padded, aligned = facts.values()
    assert row["ascend"] == stage.REV and padded["vllm"] == row["vllm"]
    assert digest(ROW / "row.patch") == ROW_PIN
    assert tables["patch_sha256"] == graph["table_patch"] == digest(BOUNDED / "join.patch")
    assert padded["builder_patch"] == graph["kernel_patch"] == digest(GRAPH / "builder.patch")
    assert graph["sources_graph"] == read(GRAPH / "pin.json")
    assert graph["stable_addresses"] and aligned["stable_addresses"] and aligned["all_steps_match"]
    assert aligned["prior"] == hashes["graph"]["sha256"] and aligned["patch"] == digest(ALIGN / "aligned.patch")
    assert aligned["pins"] == read(ALIGN / "pin.json") and aligned["submissions"]["candidate"] == [0, 0, 15]
    assert aligned["boundary"]["single_use"] and len(aligned["feedback"]) == 16
    assert len(padded["steps"]) == 2 and not any(s["candidate_writes"] for s in padded["steps"])
    assert [s["channel"] for s in graph["variants"]["candidate"]["request"]["steps"]] == aligned["feedback"]
    return facts, hashes


def sources(root, facts):
    # Reuse the checked extension pair and the original single-row producer.
    stage.stage(root, None, "single")
    original, candidate = root / "original", root / "candidate"
    manifest = read(root / "manifest.json")
    graph = facts["graph"]["sources_graph"]
    aligned = facts["aligned"]["pins"]
    extra = {name: sha for name, sha in facts["bounded"]["sources"].items()
             if name.startswith("vllm_ascend/") and name != stage.RUNNER}
    extra.update({name: graph["original"][name] for name in graph["modified"]})
    extra[HYBRID] = aligned["original"][HYBRID]
    assert len(extra) == 5
    for name, sha in extra.items():
        stage.ORIGINAL[name] = sha
        data = stage.upstream(name, None)
        for tree in original, candidate:
            target = tree / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    for path in [ROW / "row.patch", BOUNDED / "join.patch", GRAPH / "builder.patch", ALIGN / "aligned.patch"]:
        before = stage.snapshot(candidate)
        stage.apply(candidate, path.read_bytes())
        after = stage.snapshot(candidate)
        changed = sorted(k for k in after if before[k] != after[k])
        assert len(changed) == (3 if path.parent in (BOUNDED, ALIGN) else 2)
        manifest["patches"].append(dict(stage=path.parent.name, path=path.relative_to(stage.GDN.parent).as_posix(),
                                        sha256=digest(path), changed=changed))
        if path.parent in (GRAPH, ALIGN):
            expected = (graph if path.parent == GRAPH else aligned)["modified"]
            assert {k: stage.sha(after[k]) for k in changed} == expected
    before, after = stage.snapshot(original), stage.snapshot(candidate)
    assert set(after) == set(before) | {stage.SINGLE}
    for name, data in after.items():
        if name.endswith(".py"):
            ast.parse(data, name)
    patch = b"".join(stage.combined(before, after))
    assert patch.count(b"diff --git ") == 7
    pins = {k: dict(original=stage.sha(before[k]) if k in before else None, patched=stage.sha(v))
            for k, v in after.items() if k != "LICENSE"}
    return patch, pins, manifest["patches"]


def roundtrip(root, kit):
    target = root / "pristine"
    shutil.copytree(root / "plugin/original", target)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CEILING_DIRECTORIES"] = str(root)

    def verify(state):
        subprocess.run([sys.executable, kit / "verify.py", target, state], check=True)

    verify("original")
    for reverse in (False, True):
        cmd = ["git", "apply", "--whitespace=error"] + (["-R"] if reverse else [])
        for check in (["--check"], []):
            subprocess.run(cmd + check + [kit / "combined.patch"], check=True, cwd=target, env=env)
        verify("original" if reverse else "patched")
        expected = root / "plugin" / ("original" if reverse else "candidate")
        assert stage.snapshot(target) == stage.snapshot(expected)


def main(root, out):
    hashes = {}
    for arch in ARCHES:
        records, hashes[arch] = evidence(arch)
    patch, pins, deltas = sources(root / "plugin", records)
    assets = {"combined.patch": patch}
    for folder, names in [(root / "plugin", ("build_host.py", "native/lengths.cc", "native/graph.cc")),
                          (stage.GDN, ("LICENSE.vllm",)), (stage.GDN.parent, ("LICENSE", "LICENSE-SCOPE.md")),
                          (HERE, ("README.md", "verify.py"))]:
        for name in names:
            assets[name] = (folder / name).read_bytes()
    manifest = dict(plugin=stage.REPO, revision=stage.REV, vllm=records["request"]["vllm"], sources=pins,
                    patches=deltas, evidence=hashes, kit={name: stage.sha(data) for name, data in assets.items()})
    assets["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    path = out / "gdn-v2-inputs.zip"
    with ZipFile(path, "w") as archive:
        for name in sorted(assets):
            item = ZipInfo(name)
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item, assets[name])
    with ZipFile(path) as archive:
        archive.extractall(root / "kit")
    roundtrip(root, root / "kit")
    report = dict(arch=platform.machine(), sha256=digest(path), manifest=manifest, restored=True,
                  model_replay_reused=True, npu=False)
    (out / "inputs.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(path.name, report["sha256"])


if __name__ == "__main__":
    assert __debug__
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[1]).resolve())
