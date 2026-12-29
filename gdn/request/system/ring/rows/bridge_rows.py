"""Extend the checked UPDATE model in a private build directory for row DMA."""
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
CANDIDATE = "eee2021d0f6f5dc386d1e80412ec12f660e12a141ca7bd45f52103ecb4449536"


def build(header: Path, tmp: Path, candidate: bool):
    tmp.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="rows-model-", dir=tmp.resolve()))
    for name in ("ring.cc", "bridge.py", "source.py"):
        shutil.copyfile(HERE.parent / name, work / name)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CEILING_DIRECTORIES=str(work.parent), GIT_CONFIG_GLOBAL=os.devnull,
               GIT_CONFIG_NOSYSTEM="1")
    subprocess.run(["git", "apply", "--whitespace=error", HERE / "model.patch"],
                   cwd=work, env=env, check=True)
    spec = importlib.util.spec_from_file_location("fla_rows_model", work / "bridge.py")
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    # The stock bridge checks the other four FLA headers and preserves the
    # input/storage, four-page cache, output, event and logical traffic checks.
    expected = CANDIDATE if candidate else model.sources.ORIGINAL
    if hashlib.sha256(header.read_bytes()).hexdigest() != expected:
        raise ValueError("incorrect FLA header for this row DMA variant")
    model.sources.CANDIDATE = CANDIDATE
    return model.build(header, work, candidate)
