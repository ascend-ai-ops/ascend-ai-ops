"""Replay full orders and stress controls, keeping a prior slow counterexample visible."""
import json
from pathlib import Path

from alarm_review import require,same
from cut_review import fingerprint
from wait_control import audit
from wait_review import compare

ROOT = Path(__file__).with_name("examples")


def read(name,pin):
    data = json.loads((ROOT/name).read_bytes())
    require(fingerprint(data)==pin,"changed "+name)
    return data


def challenge(results):
    deltas = {}
    for group,pair in results.items():
        def costs(r):
            return dict(negative_lock=r["negative"]["lock_ns"],protected=r["alarm_ns"][1],
                        ordinary=r["ordinary"],billing=r["batch"]["total"])
        initial,candidate = [costs(pair[m]) for m in ("default","short")]
        deltas[group] = {name:candidate[name]-old for name,old in initial.items()}
    return dict(delta_ns=deltas,regressions=[[g,k] for g in sorted(deltas)
                for k,change in deltas[g].items() if change>0])


def replay():
    prior = read("wait-baseline-51441087395.json",
                 "ca5a8380f974b063bbf987267fa1b70b0bf8ccdf39706cea3c830dffa6912da8")
    data = read("waits-51441933009.json",
                "3ca9635a4e0a6942b5806713b6b30c16bc830e01cf5dd08bf7829c1d6d8625ba")
    results = compare(data["orders"],data["rev"],data["key"])
    groups = {g:audit(rows) for g,rows in data["controls"].items()}
    require(set(groups)==set(results["results"]) and
            same(dict(results,controls=groups),data["decision"]),"different decision")
    controls = {}
    for mode in ("alone","default","short"):
        rows = [row for group in groups.values() for row in group[mode]]
        controls[mode] = dict(count=len(rows),max_ns=max(row["total"] for row in rows),
                              expired=sum(row.get("outcome")=="expired" for row in rows),
                              missed=sum(not row.get("overlap",True) for row in rows))
    return dict(**challenge(results["results"]),paired_gate=results["paired_gate"],
                previous_misses=[row for row in prior["samples"] if row["batch_ns"]>500_000_000
                                 or row["outcome"]=="expired"],
                controls=controls,release=False)


if __name__=="__main__":
    print(json.dumps(replay(),sort_keys=True))
