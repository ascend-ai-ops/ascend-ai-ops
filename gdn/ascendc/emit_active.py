"""Generate one A2 candidate against the archived live-grid release."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from emit import HERE, KERNEL, PINNED, RELEASE, SHA, emit


def main(output, variant="active"):
    assert variant in ("active", "decode")
    arch = platform.machine()
    baseline = json.loads((HERE / "evidence" / arch / "ascendc.json").read_text())
    assert baseline["version"] == importlib.metadata.version("tilelang")
    assert baseline["release"] == RELEASE and baseline["kernel_sources"] == SHA
    assert baseline["platform"] == "A2" and not baseline["device_compile"]
    patches = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for path, digest in SHA.items():
            url = f"https://raw.githubusercontent.com/{PINNED['repo']}/{RELEASE}/{path}"
            data = subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3", url])
            assert hashlib.sha256(data).hexdigest() == digest
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_bytes(data)
        sys.path.insert(0, str((root / KERNEL).parent))
        for name, key in (("tilelang-tasks", "patch_sha256"), ("ascendc/tilelang-broadcast", "broadcast_patch_sha256"),
                          ("ascendc/tilelang-live-grid", "live_patch_sha256"), ("ascendc/tilelang-" + variant, None)):
            patch = HERE / (name + ".patch")
            patches[name] = hashlib.sha256(patch.read_bytes()).hexdigest()
            if key:
                assert patches[name] == baseline[key]
            subprocess.run(["git", "apply", patch], cwd=root, check=True)
        live = baseline["live"]
        item = emit(root / KERNEL, output, variant, live["capacity"])
        for key in ("launch", "ratio_1_2", "sub_block", "divides_block",
                    "broadcast_sites", "broadcast_tmp", "bf16_tiles"):
            assert item[key] == live[key], (key, item[key], live[key])
        assert item["row_copy_sites"] == (2 if variant == "decode" else 0)
        assert item["sha256"] != live["sha256"]
        item.update(release=RELEASE, patches=patches, version=baseline["version"],
                    kernel_sha256=hashlib.sha256((root / KERNEL).read_bytes()).hexdigest())
        (output / (variant + "-source.json")).write_text(json.dumps(item, indent=2) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    main(Path(sys.argv[1]).resolve(), *sys.argv[2:])
