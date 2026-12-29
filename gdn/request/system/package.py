"""Produce small source-only handoffs from the tested sparse trees."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
STAGES = ("host", "single", "norm", "view")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(staging, output):
    assert __debug__
    full = staging / "view"
    subprocess.run([sys.executable, HERE / "stage.py", full, "--through", "view"], check=True)
    result = {}
    for name in STAGES:
        root = staging / name
        if name != "view":
            subprocess.run([sys.executable, HERE / "stage.py", root, "--through", name,
                            "--source", full / "original"], check=True)
        manifest = json.loads((root / "manifest.json").read_text())
        for file, pins in manifest["files"].items():
            assert sha(root / "candidate" / file) == pins["after"]
            if pins["before"] is not None:
                assert sha(root / "original" / file) == pins["before"]
        bundle = output / f"gdn-{name}.zip"
        sources = {n:root / n for n in ("combined.patch","manifest.json","build_host.py",
                                         "native/lengths.cc","native/graph.cc")}
        sources.update({"LICENSE":root/"candidate"/"LICENSE","README.md":HERE/"USAGE.md"})
        with zipfile.ZipFile(bundle, "w") as z:
            for dest, path in sorted(sources.items()):
                assert path.is_file() and not path.is_symlink()
                item = zipfile.ZipInfo(dest)
                item.external_attr = 0o100644 << 16
                item.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(item, path.read_bytes())
        result[name] = dict(sha256=sha(bundle), files={k: sha(p) for k,p in sources.items()})
    report = dict(arch=platform.machine(), stages=result)
    (output / "bundles.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
