"""Count empty and real workspace handles inside a single paired 16-step request."""
import ctypes as ct
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("stable_owner", HERE.parent / "verify.py")
owner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(owner)
replay, sha = owner.replay, owner.sha
EXEC = "7a962af708fe92bd9b36f1f65230e37eae49bfa05e844d4e325fbf4696f48758"
COMMON = "3e8044a9cd84172d732223fa50762125a45e98fcf25f75bab9b4801d7373de7c"
# The UPDATE tiler requests zero. Inject one nonzero ACL reply within the
# same sequence so the real allocation and a subsequent return to zero run.
SIZES = (0, 4096) + (0,) * 13
FIELDS = ("output_new", "output_delete", "empty_new", "empty_delete",
          "supplied_delete", "unexpected", "requested_bytes", "allocated",
          "data_ptr", "released_after_enqueue")


def build(root, candidate):
    src = root / replay.PREFIX
    common = src / "src/stable_causal_conv1d_common.cpp"
    for delta, expected in [(replay.HERE / "reuse.patch", replay.PIN["updated"]),
                            (owner.HERE / "owner.patch", owner.UPDATED),
                            (HERE / "workspace.patch", COMMON)]:
        subprocess.run(["git", "apply", "--whitespace=error", delta], cwd=root, check=True)
        assert sha(common) == expected
    assert sha(src / "include/stable/exec.h") == EXEC
    (root / "owner").mkdir()
    shutil.copyfile(replay.HERE / "capture.cc", root / "capture.cc")
    shutil.copyfile(owner.HERE / "probe.cc", root / "owner/probe.cc")
    subprocess.run(["git", "apply", "--whitespace=error", HERE / "observe.patch"], cwd=root, check=True)

    lib = Path(replay.torch.__file__).parent / "lib"
    target = root / "workspace.so"
    wraps = ("get_dim", "new_uninitialized_tensor", "delete_tensor_object", "empty_strided", "get_data_ptr")
    flag = ["-DFLA_STABLE_DEFER_UPDATE_WORKSPACE=1"] if candidate else []
    subprocess.run(["g++", "-std=c++17", "-O2", "-fPIC", "-shared", "-fvisibility=hidden",
                    "-fno-gnu-unique", "-DFLA_STABLE_NO_DEBUG_PROBE", *flag, "-I", src,
                    "-I", src / "include", "-I", src / "include/torch_stable_abi",
                    root / "owner/probe.cc", "-L", lib, "-Wl,--no-as-needed",
                    *["-Wl,--wrap=aoti_torch_" + name for name in wraps],
                    "-Wl,-z,defs", "-ltorch_cpu", "-lc10", "-ltorch", "-ldl", "-o", target],
                   check=True)
    fn = ct.CDLL(str(target)).owner_update
    fn.argtypes = [owner.HANDLES, owner.HANDLES, ct.c_void_p, owner.WORDS, owner.WORDS, owner.WORDS]
    fn.restype = ct.c_int
    return fn


def main(root, folder):
    bind_abi = replay.bind
    records = [[], []]

    def bind(probe, candidate, checks):
        calls = records[candidate]

        def observed(*args):
            events = (ct.c_uint64 * len(FIELDS))()
            size = events[6] = SIZES[len(calls)]
            rc = probe(*args, events)
            shell, real = int(not candidate), int(size != 0)
            expected = [0, 0, shell, shell, 6, 0, size, real, real, real]
            assert list(events) == expected, (list(events), expected)
            calls.append(dict(zip(FIELDS, events, strict=True)))
            return rc

        return bind_abi(observed, True, checks)

    with patch.object(replay, "compile_abi", build), patch.object(replay, "bind", bind):
        replay.main(root, folder)
    raw = folder / "abi.json"
    result = json.loads(raw.read_text())
    prior = owner.HERE / "evidence" / result["arch"] / "owner.json"
    previous = json.loads(prior.read_text())
    assert previous["stable"]["updated"] == owner.UPDATED
    for label, calls in zip(("original", "candidate"), records, strict=True):
        side, before = result["variants"][label], previous["variants"][label]
        assert len(calls) == len(SIZES) and len(side["request"]["steps"]) == 16
        assert side["per_decode"] == before["per_decode"]
        assert side["abi"]["per_decode"] == before["abi"]["per_decode"]
        totals = {key: sum(call[key] for call in calls) for key in FIELDS}
        side["workspace"] = dict(per_decode=calls, totals=totals)
        print(label, totals, flush=True)
    result["stable"].update(owner_patch=sha(owner.HERE / "owner.patch"), updated=COMMON,
                            reuse_sha256=replay.PIN["updated"], exec_sha256=EXEC,
                            workspace_patch=sha(HERE / "workspace.patch"), observer=sha(HERE / "observe.patch"),
                            prior_manifest=sha(prior), device_workspace_measured=False)
    (folder / "workspace.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    raw.unlink()


if __name__ == "__main__":
    assert __debug__
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[2]))
