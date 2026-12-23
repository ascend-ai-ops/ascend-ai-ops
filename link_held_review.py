"""Standard-library replay of the sealed methods on two new runner profiles."""
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
import sys

from burst_review import audit as development, check_link
from confluence_review import require, trial

SOURCE = "e05541789097c1c2182ec284ec8473aacb1721ac"
LIMITS = {"edge":140,"metro":340,"congested":560}


def verify_seal(plan,commit,run):
    source = Path(__file__).with_name("examples").joinpath("burst-51283840305.json").read_bytes()
    require(plan["commit"]==commit and plan["run"]==run and plan["release"] is False
            and plan["extra_lane"] is False and plan["schema"]=="link-seal-v1"
            and plan["source"]==SOURCE and plan["digest"]==sha256(source).hexdigest()
            and (plan["alarm_limit_ms"],plan["study_target_ms"],plan["guard_ms"])==(250,200,50)
            and set(plan["sites"])==set(LIMITS),"proposal scope")
    results = development(json.loads(source),SOURCE)["results"]
    for site,limit in LIMITS.items():
        spec = plan["sites"][site]
        candidates = spec["development"]
        require([x["policy"] for x in candidates]==["small","feedback","capped"]
                and spec["limit_ms"]==limit,"candidate set")
        for c,divisor in zip(candidates,[4,1,2]):
            group = [results[f'{i}-{c["policy"]}'] for i in (0,1)]
            require(c["bound_us"]==50_000+limit*1000//divisor
                    and c["packets"]==sum(v["data_packets"] for v in group)
                    and c["late"]==sum(v["alarm_late"] for v in group),"proposal evidence")
        ranking = sorted(candidates,key=lambda r:(r["packets"],r["policy"]))
        require(spec["historical"]==next(r["policy"] for r in ranking if not r["late"])
                and spec["envelope"]==next(r["policy"] for r in ranking if r["bound_us"]<=200000),
                "swapped proposal")


def review_sample(proof,plan,tag,seal_hash):
    require(proof["sample"]==tag and proof["release"] is False and proof["commit"]==plan["commit"]
            and proof["proposal"]==seal_hash and proof["run"]==plan["run"]
            and proof["design"]=="link-holdout-v1" and re.fullmatch("[a-f0-9]{32}",proof["seed"]),
            "held provenance")
    rows = proof["trials"]
    control = proof["control"]
    require(len(rows)==6 and control["version"]==3 and control["exact_matches"]==32
            and 0<=control["expected_reward"]<=1 and re.fullmatch("[a-f0-9]{64}",control["digest"]),
            "continuous reference")
    random = Random(proof["seed"])
    sites = list(LIMITS)
    if tag=="b":
        sites.reverse()
    last = 0
    completed = 0
    stats = {}
    for idx,site in enumerate(sites):
        limit = LIMITS[site]
        rates = [[random.choice([32768,65536]),1_000_000*random.randint(24,48),
                  1_000_000*random.randint(limit-20,limit)] for _ in range(11)]
        methods = ["historical","envelope"]
        if (tag=="a") == bool(idx%2):
            methods.reverse()
        for j,method in enumerate(methods):
            row = rows[idx*2+j]
            mode = plan["sites"][site][method]
            require(row["arm"]==site+"-"+method and row["mode"]==mode
                    and row["window"][0]>last and row["service"]==rows[0]["service"]
                    and row["worker"]==rows[0]["worker"],"trial binding")
            last = row["window"][1]
            require([event["scenario"] for event in row["events"]]==rates,"seed or profile mismatch")
            result = trial(row,proof["commit"],control,paired=True,burst=partial(check_link,limit=limit))
            require(result["alarm_total"]==62,"alarm coverage")
            late = 0
            for frame,base in zip(row["events"],rows[idx*2]["events"]):
                require(frame["link"]["bytes"]==base["link"]["bytes"],"different bytes")
                for due,_,_,reply in frame["link"]["alarms"]:
                    require(reply[3]==completed+sum(r[5]<reply[2] for r in row["api"]),
                            "actor count disagrees with API trace")
                    late += 2*int(reply[-1]-due>200_000_000)
            completed += len(row["api"])
            result.update(policy=mode,study_misses=late)
            stats[row["arm"]] = result
    return stats


def audit(raw,proofs,commit,run):
    plan = json.loads(raw)
    verify_seal(plan,commit,run)
    require(set(proofs)=={"a","b"} and proofs["a"]["seed"]!=proofs["b"]["seed"],"independent draws")
    readings = {tag:review_sample(proofs[tag],plan,tag,sha256(raw).hexdigest()) for tag in proofs}
    # Independent vetoes: a deadline loss cannot be offset by a packet saving.
    verdicts = {}
    for site in LIMITS:
        pairs = [(rows[site+"-historical"],rows[site+"-envelope"]) for rows in readings.values()]
        if any(new["alarm_late"] or new["study_misses"] for _,new in pairs):
            status = "veto"
        elif any(old["alarm_late"] or old["study_misses"] for old,_ in pairs):
            status = "protection_only"
        elif all(new["data_packets"]<old["data_packets"] for old,new in pairs):
            status = "fewer_packets"
        else:
            status = "no_packet_gain"
        verdicts[site]=status
    return dict(results=readings,verdicts=verdicts,release=False)


if __name__=="__main__":
    raw = Path("link-seal.json").read_bytes()
    data = {tag:json.loads(Path("held-link-"+tag+".json").read_bytes()) for tag in "ab"}
    print(json.dumps(audit(raw,data,sys.argv[1],sys.argv[2]),indent=2))
