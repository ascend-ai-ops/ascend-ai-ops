"""Replay the original and compact UPDATE in separate temporary model trees."""
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
CANDIDATE = "00a3c4d1f08004484a333ee6d94ca89c28980f7dab3cf1ae24dcb19eebd1114d"
UPDATE = "cfba854a310f8bfd6f770b2e89bd16962783e48a532737c83b5457b601692013"


def build(header: Path, tmp: Path, candidate: bool):
    tmp.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="tile-model-", dir=tmp.resolve()))
    for name in ("ring.cc", "bridge.py", "source.py"):
        shutil.copyfile(HERE.parents[1] / name, work / name)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CEILING_DIRECTORIES=str(work.parent), GIT_CONFIG_GLOBAL=os.devnull,
               GIT_CONFIG_NOSYSTEM="1")
    for delta in (HERE.parent / "model.patch", HERE / "check.patch"):
        subprocess.run(["git", "apply", "--whitespace=error", delta],
                       cwd=work, env=env, check=True)
    spec = importlib.util.spec_from_file_location("fla_tile_model", work / "bridge.py")
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    # The parent bridge verifies the exact bytes it hands to the compiler.
    # Only the two modified headers get candidate digests in this private module.
    src = model.sources
    update = src.KERNEL + "causal_conv1d_update.h"
    if candidate:
        src.PIN[update] = UPDATE
        src.CANDIDATE = CANDIDATE
    else:
        src.CANDIDATE = src.ORIGINAL
    for path, digest in ((header, src.CANDIDATE), (header.with_name(Path(update).name), src.PIN[update])):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"unexpected FLA tile header {path.name}")
    return model.build(header, work, candidate)
