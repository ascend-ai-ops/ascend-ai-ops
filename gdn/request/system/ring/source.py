# SPDX-License-Identifier: Apache-2.0
"""Stage the pinned FLA UPDATE headers and their license texts for CPU replay."""

from functools import cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


REPO = "flashserve/flash-linear-attention-npu"
REV = "56d1c7cbdb2813baad733545493803deb24afeca"
KERNEL = "fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/"
HEADER = KERNEL + "causal_conv1d.h"
PIN = {
    "LICENSE": "5e408422d37691beb3cec0f22c3de6deeb42eba3a12ad64a42885a3b3fdbcb58",
    "NOTICE": "3723c0aef6eeced66291ca08db26a477495758d5e3a60878223177981f14b308",
    "LICENSES/BSD-3-Clause.txt": "ea2b074b854d3070ce71b68b489a9aeb87e6781f03555d9aef8d39635544e3f0",
    "LICENSES/CANN-Open-Software-License-Agreement-Version-2.0.txt": "89b1c114df62cfd183004f38d18d07f186436c3b37203dd69c3e84becf9d2282",
    HEADER: "e61c50ec4b7f7d9d6868ec7a2f302e1ce90d92ad748d89012e27251498e6abf2",
    KERNEL + "causal_conv1d_update.h": "acfcecace341fba9cc3de5e12cd2a346a5b984d51274bf55f3a7f6ff34be94d8",
    KERNEL + "causal_conv1d_common.h": "0d265affad1e06a0931d5af7883bf370007a7f0a2878232588c10bfbae7b8b08",
    KERNEL + "causal_conv1d_tiling_data.h": "7b0030165c20e00202771817dc2d01bcb52186de4645f08bdf72cb3218c43089",
    KERNEL + "causal_conv1d_tiling_key.h": "7b642527e0e7e0f4a99afa42d100d8a3477a6b8599bdc5f516151a789ac37816",
}
ORIGINAL = PIN[HEADER]
CANDIDATE = "9f2bc4aca560204d33c231ceb33d115d89b2a48e1433780b964af52e3e9897c9"


def _check(data, digest, name):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected FLA source or license at {name}")
    return data


@cache
def _read(name):
    url = f"https://raw.githubusercontent.com/{REPO}/{REV}/{name}"
    data = subprocess.check_output(["curl", "-fsS", "--max-time", "45", "--retry", "3", url])
    return _check(data, PIN[name], name)


def prepare(root: Path) -> tuple[Path, Path]:
    """Apply the opt-in patch in a fresh tree. The caller owns the lifetime of root."""
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="fla-update-", dir=root.resolve()))
    original, candidate = work / "original", work / "candidate"
    for name in PIN:
        data = _read(name)
        for folder in (original, candidate):
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CEILING_DIRECTORIES=str(work), GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    delta = Path(__file__).resolve().with_name("ring.patch")
    subprocess.run(["git", "apply", delta], cwd=candidate, env=env, check=True)
    for name, digest in PIN.items():
        expected = CANDIDATE if name == HEADER else digest
        _check((candidate / name).read_bytes(), expected, name)
    print(json.dumps(dict(repo=REPO, rev=REV, original=ORIGINAL, candidate=CANDIDATE,
                          patch=hashlib.sha256(delta.read_bytes()).hexdigest(), files=PIN),
                     sort_keys=True), flush=True)
    return original / HEADER, candidate / HEADER
