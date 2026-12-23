"""Recompute exact client agreement and opportunity costs from both reversed builds."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from restart_review import require, same
from screening_review import validate


def audit(reports,commit,run,recipe=None):
    expected_recipe = recipe or sha256(Path(__file__).with_name("files.Dockerfile").read_bytes()+
                              Path(__file__).with_name("recovery_cpu.Dockerfile").read_bytes()).hexdigest()
    require(len(reports)==2,"paired builds")
    results = []
    for name,other,report in zip(("trainer","reader"),("reader","trainer"),reports):
        require(report["run"]==run and report["commit"]==commit and report["order"]==name and
                re.fullmatch("sha256:[a-f0-9]{64}",report["base"]) and report["release"] is False,
                "source")
        builds = report["builds"]
        require([i["role"] for i in builds]==[name,other] and builds[0]["identity"]!=builds[1]["identity"],
                "no reversal")
        by = {b["role"]:b for b in builds}
        full,small = by["trainer"],by["reader"]
        records = [b["checks"] for b in builds]
        for key in ("identity","rows","result"):
            require(same(records[0][key],records[1][key]),"execution mismatch")
        require(full["checks"]["ray"]=="2.56.0" and small["checks"]["ray"] is None and
                0<small["checks"]["packages"]<full["checks"]["packages"],"package inventory")
        previous = 0
        for b in builds:
            require(0<b["size"] and re.fullmatch("sha256:[a-f0-9]{64}",b["identity"]) and
                    b["tag"]=="probe-"+b["role"] and b["recipe"]==expected_recipe,"image")
            require(type(b["begin"])==type(b["end"])==int and previous<b["begin"]<b["end"],"build clock")
            previous = b["end"]
        for b in builds:
            c = b["checks"]
            require(type(b["started"])==type(b["ended"])==int and previous<b["started"]<b["ended"]
                    and len(c["measure"])==2 and all(type(t)==int and t>0 for t in c["measure"])
                    and sum(c["measure"])<=b["ended"]-b["started"],"container timing")
            previous = b["ended"]
            require(c["numpy"]=="2.2.6" and c["identity"]["torch"]=="2.7.1+cpu" and
                    c["identity"]["threads"]==1 and c["identity"]["math"] is True,"engine versions")
        rows = records[0]["rows"]
        answer = records[0]["result"]
        validate(rows)
        require(answer["anchor"]==commit and answer["challenge"]==run+"-"+name and
                len(rows)==4 and len(answer["proofs"])==len(report["files"])==3,"checkpoint set")
        checks = {k:True for k in ("model","version","adam","rng")}
        for i,(proof,(size,digest)) in enumerate(zip(answer["proofs"],report["files"]),1):
            ref = rows[i-1]["reference"]
            require(type(size)==int and 0<size<=8*1024*1024 and re.fullmatch("[0-9a-f]{64}",digest)
                    and ref["exact_matches"]==32 and same(proof,dict(step=i,file=digest,size=size,
                    fields=checks,next_state=checks,reference=ref,restored=ref)),"training state")
        results.append(dict(first=name,bytes_saved=full["size"]-small["size"],
                    removed_packages=full["checks"]["packages"]-small["checks"]["packages"],
                    build_ns={k:b["end"]-b["begin"] for k,b in by.items()},
                    check_ns={k:b["ended"]-b["started"] for k,b in by.items()}))
    require(reports[0]["base"]==reports[1]["base"],"base image changed")
    def total(row,role):
        return row["build_ns"][role]+row["check_ns"][role]
    return dict(pairs=results,checkpoints=6,eligible_for_trial=all(
        r["bytes_saved"]>0 and total(r,"reader")<total(r,"trainer") for r in results),release=False)


if __name__=="__main__":
    evidence = [json.loads(Path("image-"+n+".json").read_bytes()) for n in ("trainer","reader")]
    print(json.dumps(audit(evidence,*sys.argv[1:])))
