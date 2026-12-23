"""Report repeatability separately from same-run checkpoint integrity."""
import json
import math
from pathlib import Path
import re
import sys


def review(data, shards, revision):
    if (data["commit"] != revision or shards["commit"] != revision or data["release"] is not False
            or not data["mkl"] or data["machine"] != "x86_64" or data["elements"] < 1):
        raise ValueError("wrong runtime")
    trials = data["trials"]
    aten = {"ATEN_CPU_CAPABILITY":"default"}
    mkl = {"MKL_CBWR":"COMPATIBLE"}
    settings = {"native":{}, "repeat":{}, "aten":aten, "mkl":mkl, "both":dict(aten,**mkl)}
    if set(trials) != set(settings):
        raise ValueError("incomplete comparisons")
    ref = trials["native"]
    if (ref["evaluation"] != shards["continuous"] or ref != trials["repeat"]
            or ref["generated"] != ref["stages"][0]):
        raise ValueError("same host repeat diverged")
    results = {}
    for name,t in trials.items():
        series = t["stages"]
        changed, absolute = t["changed"], t["max_abs"]
        if (not re.fullmatch("[a-f0-9]{64}",t["generated"]) or t["evaluation"]["version"]!=7
                or not 0<=t["evaluation"]["expected_reward"]<=1 or len(series)!=8 or any(not re.fullmatch("[a-f0-9]{64}",h) for h in series)
                or series[0]!=ref["stages"][0] or t["evaluation"]["digest"]!=series[-1]
                or t["threads"]!=1 or t["options"]!=settings[name]
                or not math.isfinite(absolute) or absolute<0 or not 0<=changed<=data["elements"]
                or (absolute==0)!=(changed==0) or (changed==0)!=(series[-1]==ref["stages"][-1])):
            raise ValueError("inconsistent stage comparison")
        first = next((i for i,(a,b) in enumerate(zip(series,ref["stages"])) if a!=b),None)
        results[name] = dict(same_initial_draw=t["generated"]==ref["generated"],
                             first_difference=first,changed=changed,max_abs=absolute,
                             digest=series[-1][:10],reward=t["evaluation"]["expected_reward"])
    return results


if __name__ == "__main__":
    print(review(json.loads(Path("repeat.json").read_bytes()),
                 json.loads(Path("shards.json").read_bytes()),sys.argv[1]))
