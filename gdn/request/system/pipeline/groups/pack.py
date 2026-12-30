# SPDX-License-Identifier: Apache-2.0
"""Add only the three-group delta to the verified V2 kit, then apply and reverse it."""
import ast
import json
from pathlib import Path
import platform
import shutil
import sys
import tempfile
from zipfile import ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from export import ALIGN, ARCHES, digest, evidence, read, roundtrip, sources, stage

BASE = HERE.parent / "evidence"
PIN = "7609858fe3abf13832bec24be1bb0b0cef35be536a2be58aad5a5f26f489c745"
GROUPS = ALIGN / "groups"
PATCH = GROUPS / "three.patch"
RECEIPTS = (
    (BASE, "inputs", "52670421652"),
    (GROUPS / "evidence", "groups", "52678188847"),
    (GROUPS / "host/evidence", "three", "52680049512"),
    (GROUPS / "consume/evidence", "consume", "52679429696"),
    (GROUPS / "consume/migrate/evidence", "migrate", "52680996506"),
)
PAGES = ([3, 5, 7], [11, 13, 17], [19, 23, 29])


def base_kit(root):
    # Only the JSON receipts are tracked. Rebuild the four stages in a
    # temporary tree and bind every reused byte to the previous manifest.
    manifest = read(BASE / ARCHES[0] / "inputs.json")["manifest"]
    assert manifest["plugin"] == stage.REPO and manifest["revision"] == stage.REV
    assert manifest["vllm"] == "82b186332050086d6d5abc711168eef352d83d9a"
    for arch in ARCHES:
        facts, hashes = evidence(arch)
        assert hashes == manifest["evidence"][arch]
    patch, pins, deltas = sources(root / "plugin", facts)
    assert pins == manifest["sources"] and deltas == manifest["patches"]
    assets = {"combined.patch": patch}
    for folder, names in [(root / "plugin", ("build_host.py", "native/lengths.cc", "native/graph.cc")),
                          (stage.GDN, ("LICENSE.vllm",)), (stage.GDN.parent, ("LICENSE", "LICENSE-SCOPE.md")),
                          (HERE.parent, ("verify.py",))]:
        for name in names:
            assets[name] = (folder / name).read_bytes()
    assert {k: stage.sha(v) for k, v in assets.items()} == {
        k: v for k, v in manifest["kit"].items() if k != "README.md"}
    return manifest, assets


def receipts(arch, base):
    records, hashes = {}, {}
    for folder, name, run in RECEIPTS:
        index = folder / "index.json"
        file = folder / arch / (name + ".json")
        record = records[name] = read(file)
        assert record["arch"] == arch
        url = read(index)["run"]
        assert url == "https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/" + run
        hashes[name] = dict(run=url, index_sha256=digest(index), sha256=digest(file))
    old, groups, host, consume, migrate = records.values()
    assert old["sha256"] == PIN and old["restored"] and old["manifest"] == base
    assert groups["prior"] == consume["prior"] == base["evidence"][arch]["graph"]["sha256"]
    assert host["source_sha256"] == hashes["groups"]["sha256"]
    assert migrate["prior"] == hashes["consume"]["sha256"]
    assert all(r["all_steps_match"] and not r["npu"] for r in (groups, consume, migrate))
    plan = groups["plan"]
    assert plan["vllm"] == base["vllm"] == consume["vllm"] == migrate["vllm"]
    assert consume["ascend"] == stage.REV and consume["model"] == plan["model_revision"]
    assert plan["gdn_ids"] == consume["gdn_ids"] == [0, 1, 2]
    assert plan["page_bytes"] == consume["page_bytes"] == 2146304
    assert plan["block_size"] == 128 and plan["state_slots"] == 1 and groups["stable_addresses"]
    baseline, candidate = (groups["variants"][v] for v in ("baseline", "candidate"))
    for pos, pages, a, b in zip((127, 128, 64), PAGES, baseline, candidate, strict=True):
        out = b["output"]
        assert out == a["output"] and out["position"] == pos
        assert out["query"] == out["lengths"] == [0, 1] and out["untouched_suffix"]
        assert out["distinct_states"] and out["leader_query_and_lengths_shared"]
        assert [g["state"] for g in out["groups"]] == pages
        assert all(g["layers"] == 8 and g["conv_and_recurrent_same_storage"] for g in out["groups"])
        assert b["jit"]["three"] == 1 and b["calls"]["updates"] == 2 and not b["nonempty_graph_writes"]

    assert host["host_supported"] and host["pointer_cache_reused"] and not host["device_execution"]
    assert host["timed_target"] == "empty" and host["paired"]["cpu_ns"]["wins"] >= 7
    assert min(host["order_savings_ns"]) > 0
    assert len(host["restored"]) == 2
    for name, sha in host["restored"].items():
        assert base["sources"][name]["original"] == sha
    for key, kernels in (("original", ["gather", "followers"]), ("joined", ["three"])):
        observed = host["checks"][key]
        assert observed["result"] == candidate[1]["output"]
        assert [j["name"] for j in observed["jit"]] == kernels

    # Compare each CPU to its own reference. Floating-point reductions can
    # differ across machines even when their page ownership is identical.
    assert consume["independent_groups"] and consume["migration"] == "fixture copy"
    checked = consume["variants"]["candidate"]
    assert checked == consume["variants"]["baseline"] and len(checked) == 2
    assert migrate["target"] == dict(name="vllm", revision=base["vllm"])
    fields = ("gid", "layer", "page", "before", "after", "conv", "readout", "history", "state")
    for i, (ref, step) in enumerate(zip(checked, migrate["steps"], strict=True)):
        assert ref["position"] == step["position"] == 127 + i
        assert step["batch_row"] == 0 and step["request_slot"] == 2
        assert step["src_pages"] == PAGES[0] and step["dst_pages"] == PAGES[i]
        assert step["other_pages_unchanged"] and step["changed_pages"] == 3 * i
        for j, (a, b, page) in enumerate(zip(ref["groups"], step["groups"], PAGES[i], strict=True)):
            assert b["gid"] == j and b["page"] == page and b["untouched_other_pages"]
            assert b["layer"] == plan["groups"][j]["layers"][0]
            assert all(a[k] == b[k] for k in fields)
            if i:
                assert b["before"] == checked[0]["groups"][j]["after"]
    return hashes, groups["staged_sha256"]


def combine(root, manifest, expected):
    original, candidate = root / "plugin/original", root / "plugin/candidate"
    pins = manifest["sources"]
    before = stage.snapshot(original)
    base = stage.snapshot(candidate)
    stage.apply(candidate, PATCH.read_bytes())
    after = stage.snapshot(candidate)
    assert after.keys() == base.keys() and set(after) == set(pins) | {"LICENSE"}
    changed = {k: stage.sha(v) for k, v in after.items() if v != base[k]}
    assert changed == expected and len(changed) == 3
    for name, sha in changed.items():
        ast.parse(after[name], name)
        pins[name]["patched"] = sha
    manifest["patches"].append(dict(stage="groups", path=PATCH.relative_to(stage.GDN.parent).as_posix(),
                                    sha256=digest(PATCH), changed=sorted(changed)))
    patch = b"".join(stage.combined(before, after))
    assert patch.count(b"diff --git ") == 7
    return patch


def pack(root, out):
    manifest, assets = base_kit(root)
    records, pins = {}, []
    for arch in ARCHES:
        records[arch], expected = receipts(arch, manifest)
        pins.append(expected)
    assert pins[0] == pins[1]
    assets["combined.patch"] = combine(root, manifest, pins[0])
    assets["README.md"] = (HERE / "README.md").read_bytes()
    manifest.update(base_zip_sha256=PIN, three_evidence=records,
                    kit={k: stage.sha(v) for k, v in assets.items()})
    assets["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    path = root / "gdn-v2-three.zip"
    with ZipFile(path, "w") as z:
        for name in sorted(assets):
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, assets[name])
    with ZipFile(path) as z:
        z.extractall(root / "kit")
    roundtrip(root, root / "kit")
    report = dict(arch=platform.machine(), sha256=digest(path), manifest=manifest, restored=True,
                  model_replay_reused=True, npu=False)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, out / path.name)
    (out / "three.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(path.name, report["sha256"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable source and evidence checks")
    with tempfile.TemporaryDirectory() as tmp:
        pack(Path(tmp), Path(sys.argv[1]).resolve())
