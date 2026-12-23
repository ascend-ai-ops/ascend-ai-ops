"""Compare CPU attention paths on one host. No transferred weights and no production toggles."""
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

SOURCES = {"cpu_sequence":"d5d9c45029ced9c09085490987f017ad3db6b3e0e6fb8abf5104f9b9b95aa5f1",
           "cpu_harness":"33c6f1d368af010b18fb9cb0f2d2027abb59f7608e0d69122fedd40abd71eb2e"}
MODES = ("native","no_mkldnn","no_mha_fastpath","math_sdp","all_three")


def experiment(mode):
    import torch
    import cpu_sequence, cpu_harness
    from lease_worker import initial, train
    for module in (cpu_sequence,cpu_harness):
        if sha256(Path(module.__file__).read_bytes()).hexdigest()!=SOURCES[module.__name__]:
            raise ValueError("Ray experiment source differs")
    if mode not in MODES or os.getenv("OPS_REPLAY_PROFILE"):
        raise ValueError("use an unmodified base process")
    if mode in ("no_mkldnn","all_three"):
        torch.backends.mkldnn.enabled = False
    if mode in ("no_mha_fastpath","all_three"):
        torch.backends.mha.set_fastpath_enabled(False)
    if mode in ("math_sdp","all_three"):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    policy = initial()
    rows = []
    for _ in range(3):
        train(policy)
        state = policy.optimizer.state_dict()["state"]
        digest = sha256()
        for idx in sorted(state):
            for name in sorted(state[idx]):
                var = state[idx][name]
                digest.update(str((idx,name,str(var.dtype),list(var.shape))).encode())
                digest.update(var.contiguous().numpy().tobytes())
        rng = sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
        rows.append(dict(policy.evaluate(),adam=digest.hexdigest(),rng=rng))
    return dict(mode=mode,steps=rows,torch=torch.__version__,arch=platform.machine(),
                threads=torch.get_num_threads(),sources=SOURCES)


def compare(rows):
    if [r["mode"] for r in rows]!=list(MODES)+list(reversed(MODES)) or rows[:5]!=rows[5:][::-1]:
        raise ValueError("repeat disagrees")
    base = rows[0]
    result = {}
    for row in rows[:5]:
        if (row["threads"]!=1 or row["sources"]!=SOURCES or row["torch"]!=base["torch"]
                or row["arch"]!=base["arch"] or [x["version"] for x in row["steps"]]!=[2,3,4]):
            raise ValueError("unmatched run")
        pairs = list(zip(base["steps"],row["steps"]))
        result[row["mode"]] = {key:sum(a[key]!=b[key] for a,b in pairs)
                               for key in ("digest","adam","rng","exact_matches","expected_reward")}
        result[row["mode"]]["same_scores_different_state"] = sum(
            a["exact_matches"]==b["exact_matches"] and a["expected_reward"]==b["expected_reward"]
            and (a["digest"]!=b["digest"] or a["adam"]!=b["adam"]) for a,b in pairs)
    return result


if __name__=="__main__":
    if sys.argv[1:]:
        print(json.dumps(experiment(sys.argv[1])))
    else:
        rows = [json.loads(subprocess.check_output([sys.executable,"-B",__file__,m],timeout=90))
                for m in MODES+MODES[::-1]]
        print(json.dumps(dict(rows=rows,differences=compare(rows),release=False),sort_keys=True))
