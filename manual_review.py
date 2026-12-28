"""Independently reconstruct both operator proposals, one-shot ownership and the reported CPU check."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from manual_archive import evidence
from restart_review import require, same
from screening_review import candidate_check


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def audit(report,commit,run):
    return audit_rehearsal(report,commit,run,*evidence())


def audit_rehearsal(report,commit,run,case,source):
    """Check the isolated branch against the same verified snapshot as its parent case."""
    site,trial = report["site"],report["trial"]
    require(report["commit"]==commit and report["run"]==run and run!=case["run"] and
            report["simulation"] is True and report["release"] is False,"trial identity")
    excluded = [case["origin"]]+[r["site"] for r in case["reasons"]]
    require(re.fullmatch("[0-9a-f]{32}",trial) and re.fullmatch("[0-9a-f]{64}",site)
            and site not in excluded,"not a new site")
    scope = digest(dict(case=case["case_id"],sandbox=trial,subject="calibration-only"))
    require(report["case_id"]==case["case_id"] and report["scope"]==scope,"case identity")
    runtime = report["runtime"]
    require(re.fullmatch("sha256:[0-9a-f]{64}",runtime["image"]) and type(runtime["size"])==int
            and runtime["size"]>0 and same(runtime["packages"],dict(ray=None,numpy="2.2.6",
                                                                    torch="2.7.1+cpu")),"reader")
    events = report["events"]
    require(len(events)==12,"event count")
    previous = 0
    for e in events:
        require(type(e["at"])==int and e["at"]>previous,"decision clock")
        previous = e["at"]
    def plan(i,rev):
        return digest(dict(scope=scope,revision=rev,site=site,updates=4,download=False,
                           bill=False,restore=False,expires=events[i]["at"]+120_000_000_000))
    old,new = plan(0,0),plan(3,2)
    winner,other = events[6]["actor"],events[7]["actor"]
    require({winner,other}=={"worker-a","worker-b"},"race")
    start,end = report["begin"],report["end"]
    require(type(start)==type(end)==int and events[8]["at"]<start<end<events[9]["at"]
            <events[3]["at"]+120_000_000_000,"probe outside grant")
    probe = report["probe"]
    measured = candidate_check(source["calibration"],probe)
    cpu = probe["cpu"]
    require(probe["container_ns"]==end-start and cpu["cpu"] and set(cpu)==set(source) and
            probe["eligible"] is same(dict(cpu,cpu=""),dict(source,cpu="")),"wrong calibration")
    receipt = dict(permit=new,scope=scope,site=site,worker=winner,updates=measured["updates"],result=digest(probe))
    require(same(receipt,report["receipt"]),"result binding")
    def check(i,rev,actor,action,subject,outcome,phase,current):
        expected = dict(at=events[i]["at"],actor=actor,action=action,scope=scope,subject=subject,
                        revision=rev,phase=phase,outcome=outcome,current=current,
                        remaining=int(i<6),receipt=digest(receipt) if i==9 else None)
        require(same(events[i],expected),"transition "+str(i))
    check(0,0,"operator","request_one_probe",site,"proposed","pending",1)
    check(1,1,"operator","approve",old,"forbidden","pending",1)
    check(2,1,"reviewer","keep_hold","","held","hold",2)
    check(3,2,"operator","request_one_probe",site,"proposed","pending",3)
    check(4,3,"reviewer","approve",old,"unbound","pending",3)
    check(5,3,"reviewer","approve",new,"approved","ready",4)
    check(6,4,winner,"claim",new,"claimed","running",5)
    check(7,4,other,"claim",new,"stale","running",5)
    check(8,5,winner,"download",new,"forbidden","running",5)
    check(9,5,winner,"finish",new,"reported","review_after_probe",6)
    check(10,6,winner,"restore",new,"unbound","review_after_probe",6)
    check(11,6,"operator","request_one_probe",site,"unbound","review_after_probe",6)
    require(same(report["state"],dict(scope=scope,phase="review_after_probe",revision=6,permit=None,
             owner=None,remaining=0,excluded=excluded,receipt=digest(receipt))),"open rights")
    return dict(simulation=True,operator_review_required=True,probes=1,updates=measured["updates"],
                compatible=probe["eligible"],release=False)


if __name__=="__main__":
    print(json.dumps(audit(json.loads(Path("manual-rehearsal.json").read_bytes()),*sys.argv[1:])))
