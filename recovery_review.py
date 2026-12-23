"""Verify the replacement site's negative controls without importing its grant or execution code."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from journey_review import audit as order_audit
from restart_review import require, same


def selection(source,report,candidates,*,exhausted=False):
    if exhausted:
        require(len(candidates)==3,"incomplete rejection set")
    require(1<=len(candidates)<=3,"site count")
    reference = source["replay_cpu"]
    rows = reference["calibration"]
    require(len(rows)==4 and same([r["reference"] for r in rows[:3]],
            [p["reference"] for p in source["proofs"]]),"source steps")
    from screening_review import candidate_check, validate
    validate(rows)
    seen = {report["origin"]}
    for i,candidate in enumerate(candidates,1):
        cpu = candidate["cpu"]
        node = candidate["site"]
        require(node not in seen and re.fullmatch("[0-9a-f]{64}",node) and
                candidate["anchor"]==report["anchor"] and type(candidate["slot"])==int and
                candidate["slot"]==i,"invalid selection path")
        seen.add(node)
        require(cpu["cpu"] and set(cpu)==set(reference),"missing measurements")
        if source["run"]=="51321754395":
            require(len(cpu["calibration"])==4,"incomplete original probe")
            validate(cpu["calibration"])
        else:
            candidate_check(rows,candidate)
            if source["run"]!="51324507301":
                runtime = candidate["runtime"]
                require(re.fullmatch("sha256:[0-9a-f]{64}",runtime["image"]) and
                        type(runtime["size"])==int and runtime["size"]>0 and
                        same(runtime["packages"],dict(ray=None,numpy="2.2.6",torch="2.7.1+cpu")),
                        "reader runtime")
        if "placement_mode" in source:
            require(source["placement_mode"] in ("ordinary","rng-drill"),"selection mode")
            shift = (1,2,4)[i-1] if source["placement_mode"]=="rng-drill" else None
            require(same(candidate["requested_shift"],shift),"intervention identity")
            if shift:
                count = len(cpu["calibration"])
                require(exhausted and count<=shift,"unexpected drill pass")
                if count==shift:
                    require(cpu["calibration"][-1]["rng"]!=rows[count-1]["rng"],"missing intervention")
        match = same(dict(cpu,cpu=""),dict(reference,cpu=""))
        require(candidate["eligible"] is match and match==(not exhausted and i==len(candidates)),"wrong allocation")
    if exhausted:
        return
    if source["run"] not in ("51321754395","51324507301"):
        require(same(report["runtime"],candidates[-1]["runtime"]),"changed reader")
    require(same(report["replay_cpu"],candidates[-1]["cpu"]) and
            report["site"]==candidates[-1]["site"],"different executor")


def audit(raw,report,commit,run,anchor,origin,candidates):
    source = json.loads(raw)
    order_audit(source,commit,run)
    selection(source,report,candidates)
    require(sha256(raw).hexdigest()==anchor==report["anchor"] and report["run"]==run
            and report["release"] is False,"batch anchor")
    site = report["site"]
    require(report["origin"]==origin and site!=origin and
            all(re.fullmatch("[0-9a-f]{64}",s) for s in (site,origin)),"boot boundary")
    a,b,c = report["workers"]
    require(len({a,b,c})==3 and all(re.fullmatch("[0-9a-f]{64}",s) for s in (a,b,c)),"workers")
    ops = report["trail"]
    require(len(ops)==16,"transition count")
    t1,t3,t5 = [ops[i]["ticket"] for i in (0,3,9)]
    old,new = t1["volume"],t3["volume"]
    files = [r["file"] for r in source["proofs"]]
    require(old!=new and all(re.fullmatch("recovery-[0-9a-f]{32}",s) for s in (old,new))
            and same(report["replicas"],{old:files,new:files}),"replica set")
    challenges = set(source["journey"]["challenges"])
    prev = 0
    for e in ops:
        require(type(e["at"])==int and e["at"]>prev,"event order")
        prev = e["at"]
    for i,version,vol in ((0,1,old),(3,3,new),(9,5,new)):
        e = ops[i]
        ch = e["ticket"]["challenge"]
        require(re.fullmatch("[0-9a-f]{32}",ch) and ch not in challenges,"challenge reuse")
        challenges.add(ch)
        require(same(e,dict(at=e["at"],version=version,op="grant",ticket=dict(anchor=anchor,
                volume=vol,challenge=ch,version=version,expires=e["at"]+120_000_000_000))),"grant")
    for i,version in ((1,2),(7,4)):
        require(same(ops[i],dict(at=ops[i]["at"],version=version,op="revoke",ticket=None)),"revocation")
    p = report["preview"]
    require(ops[0]["at"]<p["at"]<ops[1]["at"] and same(p,dict(instance=a,at=p["at"],volume=old)),
            "preflight")
    winner,loser = ops[11]["instance"],ops[12]["instance"]
    require({winner,loser}=={b,c},"exclusive claim")
    expected = [{k:v for k,v in row.items() if k!="binding"} for row in source["proofs"]]
    digests = []
    require(len(report["outputs"])==2,"unexpected compute")
    for output,ticket,worker,lo,hi in zip(report["outputs"],(t3,t5),(b,winner),(6,13),(7,14)):
        require(output["instance"]==worker and type(output["start"])==type(output["end"])==int and
                ops[lo]["at"]<output["start"]<output["end"]<ops[hi]["at"]<ticket["expires"],
                "consumer timing")
        result = dict(anchor=anchor,challenge=ticket["challenge"],proofs=expected)
        require(same(output["answer"],result),"checkpoint or next state")
        digests.append(sha256(json.dumps(result,sort_keys=True,separators=(",",":")).encode()).hexdigest())
    late,clean = digests

    def action(i,revision,worker,ticket,status,result=None):
        entry = ops[i]
        require(same(entry,dict(op="submit" if result else "claim",at=entry["at"],version=revision,
                instance=worker,mounted=old if worker==a else new,ticket=ticket,status=status,
                result=result)),"unexpected decision "+str(i))

    action(2,2,a,t1,"revoked")
    action(4,3,a,t1,"obsolete")
    action(5,3,a,t3,"wrong-volume")
    action(6,3,b,t3,"claimed")
    action(8,4,b,t3,"revoked",late)
    action(10,5,b,t3,"obsolete",late)
    action(11,5,winner,t5,"claimed")
    action(12,5,loser,t5,"occupied")
    action(13,5,winner,t5,"wrong-result",late)
    action(14,5,winner,t5,"verified",clean)
    action(15,5,winner,t5,"closed",clean)
    for cpu in (source["replay_cpu"],report["replay_cpu"]):
        require(cpu["cpu"] and cpu["dispatch"] and cpu["torch"]=="2.7.1+cpu" and
                cpu["mkl"]=="COMPATIBLE" and cpu["threads"]==1 and cpu["mkldnn"] is False
                and cpu["fastpath"] is False and cpu["flash"] is False and cpu["math"] is True,"CPU profile")
    require(source["replay_cpu"]["dispatch"]==report["replay_cpu"]["dispatch"],"dispatch mismatch")
    rollback = report["rollback"]
    def digest(value):
        return sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    require(ops[-1]["at"]<rollback["at"]<t5["expires"] and same(rollback,dict(
            at=rollback["at"],rejected="stale authority snapshot",instance=winner,
            result=clean,snapshot=digest(ops[:14]),confirmed=digest(ops))),"snapshot replay")
    extra = {}
    if (commit,run)!=("02e4ac1c08007b6be5d1ef0bb2caf48713c09b22","51321754395"):
        from screening_review import study,candidate_check
        rows = source["replay_cpu"]["calibration"]
        extra = dict(study=study(rows,source["screening"]),
                     probes=[candidate_check(rows,c) for c in candidates])
    return dict(**extra,sites_screened=len(candidates),blocked_rollback=1,replicas=2,revocations=2,computed_batches=2,rejected=8,accepted_batches=1,
                checkpoints=len(files),release=False)


if __name__=="__main__":
    print(json.dumps(audit(Path("journey.json").read_bytes(),json.loads(Path("replacement.json").read_bytes()),
                           *sys.argv[1:],candidates=[json.loads(p.read_bytes()) for p in
                           sorted(Path("candidates").glob("candidate-*.json"))])))
