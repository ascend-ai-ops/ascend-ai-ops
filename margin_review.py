"""Replay the frozen grid, site comparison and isolated rollback receipts."""
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
import sys

from burst_review import check_link
from confluence_review import require, trial


def verify(plan,commit,run):
    require(plan["commit"]==commit and plan["run"]==run and plan["schema"]=="margin-plan-v1"
            and plan["release"] is False and plan["extra_lane"] is False
            and plan["source"]=="ef55191568cafd124f607352848c214753de883b"
            and plan["base"]=="01ece97c30b1633700683d2591dba998c314ea2de62988619256a4f8a2244277"
            and (plan["site"],plan["limit_ms"],plan["study_ms"],plan["hard_ms"])==("metro",340,200,250),
            "unapproved target or source")
    # Independently archived development maxima. A change of data requires a
    # new protocol version, not a re-fit against this run.
    rule = plan["rule"]
    require((rule["residual_ns"],rule["jitter_ns"])==(24997879,566219)
            and rule["grid_ms"]==list(range(5,51,5)),"bad development calibration")
    ms = ((rule["residual_ns"]+rule["jitter_ns"]+4_999_999)//5_000_000)*5
    require(ms==rule["margin_ms"] and plan["original"]=="small" and plan["candidate"]=="capped"
            and 170+ms<=200<170+50,"method choice changed")


def evaluate(row,proof,plan,name,role,rate,schedules,completed):
    require(row["arm"]==name and row["mode"]==plan[role] and row["alarm_service_ns"]==rate,
            "incorrect method or stress")
    checker = partial(check_link,limit=340,alarm_ns=rate)
    result = trial(row,proof["commit"],proof["control"],paired=True,burst=checker)
    require(result["alarm_total"]==62,"missing alarm")
    misses = 0
    for i,e in enumerate(row["events"]):
        require(e["scenario"]==schedules[i] and
                e["link"]["bytes"]==proof["trials"][0]["events"][i]["link"]["bytes"],"unequal inputs")
        for due,_,_,reply in e["link"]["alarms"]:
            require(reply[3]==completed+sum(x[5]<reply[2] for x in row["api"]),"stale counter")
            misses += 2*int(reply[-1]-due>200_000_000)
    result.update(study_misses=misses,method=role,alarm_service_ms=rate//1_000_000)
    return result


def audit(raw,proofs,commit,run):
    plan=json.loads(raw)
    verify(plan,commit,run)
    require(set(proofs)=={"a","b"} and proofs["a"]["seed"]!=proofs["b"]["seed"],"independent runs")
    results={}
    for tag,proof in proofs.items():
        ref=proof["control"]
        require(proof["commit"]==commit and proof["run"]==run and proof["release"] is False
                and proof["design"]=="margin-held-v1" and proof["sample"]==tag
                and proof["proposal"]==sha256(raw).hexdigest()
                and re.fullmatch("[0-9a-f]{32}",proof["seed"]) and ref["version"]==3
                and ref["exact_matches"]==32 and 0<=ref["expected_reward"]<=1
                and re.fullmatch("[a-f0-9]{64}",ref["digest"]),"provenance")
        rng=Random(proof["seed"])
        schedules=[[rng.choice((32768,65536)),rng.randint(24,48)*1_000_000,
                    rng.randint(320,340)*1_000_000] for _ in range(11)]
        rates={"normal":2_000_000,"stress":rng.randint(43,48)*1_000_000}
        orders={"a":["original","candidate"],"b":["candidate","original"]}
        schedule=[(period+"-"+role,role,rate) for period,rate in rates.items()
                  for role in (orders[tag] if period=="normal" else orders[tag][::-1])]
        rows=proof["trials"]
        completed=last=0
        rejected=[]
        results[tag]={}
        for index,row in enumerate(rows):
            require(index<len(schedule),"unearned extra trial")
            name,role,rate=schedule[index]
            require(last<row["window"][0] and rows[0]["worker"]==row["worker"]
                    and rows[0]["service"]==row["service"],"worker continuity")
            result=evaluate(row,proof,plan,name,role,rate,schedules,completed)
            results[tag][name]=result
            completed+=len(row["api"])
            last=row["window"][1]
            if role=="candidate" and result["study_misses"]:
                phase=name.split("-")[0]
                rejected.append(phase)
                schedule.append(("rollback-"+phase,"original",rate))
        require(len(rows)==len(schedule) and proof["rejected"]==rejected,"missing rollback")
    denied=any(p["stress-candidate"]["study_misses"] or p["normal-candidate"]["study_misses"]
               for p in results.values())
    replay=[stats for sample in results.values() for name,stats in sample.items() if name.startswith("rollback-")]
    return dict(results=results,method_veto=denied,rollback_runs=len(replay),
                rollback_met=bool(replay) and all(not s["study_misses"] for s in replay),release=False)


if __name__=="__main__":
    raw=Path("link-seal.json").read_bytes()
    proofs={tag:json.loads(Path(f"held-link-{tag}.json").read_bytes()) for tag in "ab"}
    print(json.dumps(audit(raw,proofs,sys.argv[1],sys.argv[2]),indent=2))
