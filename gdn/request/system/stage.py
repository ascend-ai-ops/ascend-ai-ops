# SPDX-License-Identifier: Apache-2.0
"""Assemble one cumulative, checked vLLM-Ascend patch without modifying a checkout."""

import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.request


GDN = Path(__file__).resolve().parents[2]
REPO = "vllm-project/vllm-ascend"
REV = "5275f4bf77327d27259ec55a613039cce1b95772"
RUNNER = "vllm_ascend/worker/v2/model_runner.py"
SINGLE = "vllm_ascend/worker/v2/single_decode.py"
NORM = "vllm_ascend/ops/layernorm.py"
KERNEL = "vllm_ascend/ops/triton/layernorm_gated.py"
ATTENTION = "vllm_ascend/attention/gdn.py"
PREPARE = "vllm_ascend/ops/triton/fla/fused_gdn_prepare.py"
VIEW = "vllm_ascend/ops/triton/fla/gdn_prepare_view.py"
STAGES = {
    "host": ("lengths/lengths.patch", "lengths/graph/graph.patch"),
    "single": ("request/single/single.patch",),
    "norm": ("request/norm/triton.patch",),
    "view": ("request/packed/view.patch",),
}
ORIGINAL = {
    RUNNER: "0cf772339fc737b500f96d729281b43377960ace28d969b58c0d8e0d96856474",
    NORM: "ce2be4302c081a5cb67cd1f1fe7f126e2bec68a81ec97da5a40304a6b564f3fc",
    KERNEL: "2ca1f4a34ad78fc64a86adce08ab3c80b98ea40044ed719fee0b1791b416225b",
    ATTENTION: "1eb17a21e46ed74c1dbbd54f5444b3a25131d79deb204b6cb4693e8a680c5caf",
    PREPARE: "b136398c324fece94919d64873c4741cf1ab67714cbdbc375d91eef5e0b613f2",
    "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
}
CHECKED = {
    SINGLE: "3c0c6a06b0e16306e098af6f219fdbb3d7978624ada3eaf64ecf90cb4dfdae97",
    NORM: "c4b45ce60484ae1f0875dbad9ea0ec3f9cf7a718593cdba450821ddb480ed734",
    KERNEL: "680b212a22952f366a47192188fd022e9ed93bc9108434b89e7cb1ec366596ea",
    ATTENTION: "266858df2e8cbc0de724050ebb84aaae46b17357e43217f2e97791b979f84841",
    VIEW: "b065b3905ce77f467359dd5202ce5f6654941309b75e0e122c20fa92fb9a6dac",
}
# The runner is cumulative. Pin the three input deltas and both matching modules.
HOST_FILES = {
    "lengths/lengths.patch": "c909736e0f7acd620e48c8143eb4b74ae0852421e353bc5f99f73e30deb053c8",
    "lengths/graph/graph.patch": "ea74382966954a43c9d9fb4509d3a02552fea4da53a3b8cfbd827db06a87b73d",
    "request/single/single.patch": "240803f1304cdf22909d45b2771b84789dfead2c20e0220efda1164852938d03",
    "lengths/lengths.cc": "ca3183d039b83fda9d274e4fe52e4f63ac33cb521c4ca519f7bfcaf38f5dd688",
    "lengths/graph/graph.cc": "00e921f11e672134f9c5bfd62ad5c09abb99abdb5391dae7bc112587e04b3d1c",
}

BUILD = '''# SPDX-License-Identifier: Apache-2.0
"""Build both Linux CPython modules next to the staged sources."""
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sysconfig

import numpy

root = Path(__file__).resolve().parent
dest = root / "lib"
dest.mkdir()
cxx = shlex.split(os.environ.get("CXX", "g++"))
flags = ["-std=c++17", "-O3", "-shared", "-fPIC"]
if platform.machine() == "aarch64":
    flags += ["-march=armv8.2-a", "-mtune=tsv110"]
for include in (sysconfig.get_path("include"), sysconfig.get_path("platinclude"), numpy.get_include()):
    flags += ["-I", include]
for name in ("lengths", "graph"):
    target = dest / ("_gdn_" + name + sysconfig.get_config_var("EXT_SUFFIX"))
    subprocess.run([*cxx, *flags, root / "native" / (name + ".cc"), "-o", target], check=True)
    print(target)
'''


def sha(data):
    return hashlib.sha256(data).hexdigest()


def local(name):
    data = (GDN / name).read_bytes()
    if name in HOST_FILES and sha(data) != HOST_FILES[name]:
        raise ValueError(f"unexpected host input {name}")
    return data


def upstream(name, source):
    if name == "LICENSE":
        data = (GDN / "LICENSE.vllm").read_bytes()
    elif source is not None:
        data = (source / name).read_bytes()
    else:
        # Refuse redirects. Only request these exact immutable raw GitHub URLs.
        opener = urllib.request.build_opener(NoRedirect)
        for attempt in range(3):
            try:
                with opener.open(f"https://raw.githubusercontent.com/{REPO}/{REV}/{name}", timeout=45) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)
    if sha(data) != ORIGINAL[name]:
        raise ValueError(f"unexpected original {name}")
    return data


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def apply(folder, data):
    # A relative cwd inside a parent checkout can otherwise silently skip hunks.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CEILING_DIRECTORIES=str(folder.parent), GIT_CONFIG_GLOBAL=os.devnull,
               GIT_CONFIG_NOSYSTEM="1")
    subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=data, cwd=folder, env=env, check=True)


def snapshot(folder):
    return {f.relative_to(folder).as_posix(): f.read_bytes() for f in sorted(folder.rglob("*")) if f.is_file()}


def combined(before, after):
    # Stable path order, no timestamps, checkout paths, object IDs or host metadata.
    for name, data in after.items():
        if before.get(name) == data:
            continue
        yield f"diff --git a/{name} b/{name}\n".encode()
        if name not in before:
            yield b"new file mode 100644\n"
        left = f"a/{name}".encode() if name in before else b"/dev/null"
        yield from difflib.diff_bytes(difflib.unified_diff, before.get(name, b"").splitlines(True),
                                      data.splitlines(True), left, f"b/{name}".encode())


def stage(out, source, through):
    stages = list(STAGES)[:list(STAGES).index(through) + 1]
    inputs = [RUNNER, "LICENSE"]
    if "norm" in stages:
        inputs += [NORM, KERNEL]
    if "view" in stages:
        inputs += [ATTENTION, PREPARE]
    additions = {path for level, path in (("single", SINGLE), ("view", VIEW)) if level in stages}
    if source is not None:
        if out == source or source in out.parents:
            raise ValueError("choose a new output directory outside the input tree")
        if any((source / path).exists() for path in additions):
            raise ValueError("an added file already exists in the input tree")
    out.mkdir(parents=True)
    original, candidate = out / "original", out / "candidate"
    for name in inputs:
        path = original / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(upstream(name, source))
    shutil.copytree(original, candidate)
    patches = []
    for level in stages:
        for name in STAGES[level]:
            data = local(name)
            prior = sha((candidate / RUNNER).read_bytes())
            apply(candidate, data)
            if level in ("host", "single") and sha((candidate / RUNNER).read_bytes()) == prior:
                raise ValueError(f"runner patch skipped: {name}")
            patches.append(dict(stage=level, path="gdn/" + name, sha256=sha(data)))
        if level == "single":
            shutil.copyfile(GDN / "request/single/single_decode.py", candidate / SINGLE)

    before, after = snapshot(original), snapshot(candidate)
    if set(after) != set(inputs) | additions:
        raise ValueError("unexpected candidate file set")
    files = {}
    for name, data in after.items():
        files[name] = dict(before=ORIGINAL.get(name), after=sha(data))
        if name != RUNNER and sha(data) != CHECKED.get(name, ORIGINAL.get(name)):
            raise ValueError(f"unexpected candidate {name}")
    delta = b"".join(combined(before, after))
    with tempfile.TemporaryDirectory(dir=out) as work:
        replay = Path(work) / "replay"
        shutil.copytree(original, replay)
        apply(replay, delta)
        if snapshot(replay) != after:
            raise ValueError("combined patch did not reproduce the candidate")

    assets = {"native/lengths.cc": local("lengths/lengths.cc"),
              "native/graph.cc": local("lengths/graph/graph.cc"),
              "build_host.py": BUILD.encode(), "combined.patch": delta}
    (out / "native").mkdir()
    for name, data in assets.items():
        (out / name).write_bytes(data)
    manifest = dict(repo=REPO, rev=REV, through=through, stages=stages, patches=patches, files=files,
                    assets={name: sha(data) for name, data in assets.items()})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(through, "combined.patch", sha(delta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new package directory")
    parser.add_argument("--source", type=Path, help="offline read-only plugin root")
    parser.add_argument("--through", choices=STAGES, default="norm")
    args = parser.parse_args()
    stage(args.output.resolve(), args.source.resolve() if args.source else None, args.through)
