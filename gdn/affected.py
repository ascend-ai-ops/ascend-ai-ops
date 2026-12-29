"""Select the affected CPU paths on push. Manual dispatch covers all paths."""
import os
import subprocess

paths = {
    "copy": {"copy.cpp", "replay_copy.py", "tilelang-copy.patch"},
    "tasks": {"tasks.py", "tilelang-tasks.patch"},
    "lower": {"lower.py", "ascend-wheel.txt", "inputs.py", "ascend-grid.patch"},
    "grid": {"ascend-grid.patch", "grid.py", "inputs.py"},
    "bridge": {"bridge/join.py", "bridge/timing.py", "bridge/packet.cc", "bridge/aarch64/live.cc", "bridge/x86_64/live.cc",
               "lower.py", "ascend-wheel.txt", "inputs.py", "launcher.cc", "triton-prefix.patch",
               "ascend-grid.patch", "ascendc/replay.h", "ascendc/replay.py"},
    "host": {"triton-prefix.patch", "host.py", "inputs.py", "ascend_host.py", "launcher.cc"},
    "vector": {"vector.py", "gate_math.cc", "host.py", "inputs.py", "ascend_host.py", "launcher.cc", "triton-prefix.patch"},
}
before = os.environ.get("PREVIOUS", "")
all_paths = not before or subprocess.run(["git", "cat-file", "-e", before + "^{commit}"],
                                         stderr=subprocess.DEVNULL).returncode != 0
if not all_paths:
    changed = set(subprocess.check_output(["git", "diff", "--name-only", before, "HEAD", "--", "gdn/"],
                                          text=True).splitlines())
    files = {p[4:] for p in changed}
    capability = {"bridge/capability.py", "bridge/triton-capability.patch"}
    if files & capability and files <= capability | {"affected.py", "README.md", "build.py"}:
        print("bridge=capability")
        raise SystemExit
    smallgrid = {"bridge/smallgrid.py", "bridge/triton-smallgrid.patch"}
    if files & smallgrid and files <= smallgrid | {"affected.py", "README.md"}:
        print("bridge=smallgrid")
        raise SystemExit
    if "bridge/jitpath.py" in files and files <= {
            "bridge/jitpath.py", "bridge/packet.cc", "affected.py", "README.md"}:
        print("bridge=jitpath")
        raise SystemExit
    dtype = {"bridge/dtype.py", "bridge/triton-dtype.patch"}
    if files & dtype and files <= dtype | {
            "affected.py", "README.md", "bridge/join.py", "bridge/hotquery.py", "build.py"}:
        print("bridge=dtype")
        raise SystemExit
    if "bridge/hotquery.py" in files and files <= {
            "bridge/hotquery.py", "bridge/packet.cc", "bridge/join.py", "affected.py", "README.md"}:
        print("bridge=hotquery")
        raise SystemExit
    dispatch = {"bridge/dispatch.py", "bridge/vllm-dispatch.patch"}
    if files & dispatch and files <= dispatch | {"affected.py", "README.md", "bridge/join.py"}:
        print("bridge=dispatch")
        raise SystemExit
    gridprep = {"bridge/gridprep.py", "bridge/vllm-gridprep.patch"}
    if files & gridprep and files <= gridprep | {"affected.py", "README.md"}:
        print("bridge=gridprep")
        raise SystemExit
    allocation = {"bridge/allocation.py", "bridge/vllm-new-empty.patch"}
    if files & allocation and files <= allocation | {
            "affected.py", "README.md", "bridge/lookup.py", "bridge/frontend.py"}:
        print("bridge=allocation")
        raise SystemExit
    if "bridge/frontend.py" in files and files <= {
            "bridge/frontend.py", "bridge/join.py", "bridge/timing.py", "bridge/packet.cc",
            "affected.py", "README.md"}:
        print("bridge=frontend")
        raise SystemExit
    # Only this opt-in experiment needs the extra specialization patch.
    # Keep the original dispatch and shared-source coverage for other edits.
    lookup = {"bridge/lookup.py", "bridge/triton-lookup.patch"}
    if files & lookup and files <= lookup | {"affected.py", "build.py", "bridge/join.py", "README.md"}:
        print("bridge=lookup")
        raise SystemExit
    all_paths = not files or bool(files - set.union(*paths.values()) - {"affected.py", "README.md"})
for name, sources in paths.items():
    if all_paths or sources & files:
        print(name + "=yes")
