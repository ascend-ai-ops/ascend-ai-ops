"""Verify the single durable decision and measure online impact of controller loss."""
from pathlib import Path
import json
import sys

from engine_path import BUDGET_MS
from engine_restart import TREATMENTS,scope,restart_seal
from engine_review import audit
from slot_protocol import MS,SLO,sha
from slot_review import need,integer


def check_journal(row,fixed,sample,seed,generation):
    label = row["treatment"]
    path,fault = label.split("@")[:2]
    data = row["journal"]
    need(label in fixed.get("treatments",TREATMENTS) and row["path"]==path,"wrong treatment")
    if fault=="direct":
        need(data is None,"direct path")
        return
    bound = scope(fixed,sample,seed,generation,label)
    need(data["scope"]==bound and data["epoch"]==2 and len(data["events"])==len(data["receipts"])==2,
         "wrong scope or transition count")
    primary,standby = data["pids"]
    start,ready = data["setup"]
    integer(primary,standby,start,ready)
    need(primary!=standby and start<ready<min(row["ready"]),"standby readiness")
    for phase,probe in enumerate(row["changes"]):
        record = data["events"][phase]
        receipt = data["receipts"][phase]
        expected = sha([bound,phase,probe[5]])
        interrupted = phase==1 and fault!="none"
        readback = interrupted and fault=="after"
        need(receipt==record["receipt"] and receipt["event"]==expected and receipt["phase"]==phase
             and receipt["next"]==phase+1,"journal event")
        need(record["pid"]==(standby if interrupted else primary)
             and receipt["writer"]==(standby if interrupted and not readback else primary)
             and record["action"]==("read" if readback else "write"),"unexpected writer or duplicate")
        begin,end,written = record["begin"],record["end"],receipt["written"]
        integer(begin,end,written)
        need(probe[3]<=begin<=written<end<=probe[4],"commit clock")
        if interrupted:
            need(record["exit"]==(72 if readback else 71) and begin<record["failed"]<end
                 and (written<record["failed"] if readback else written>record["failed"]),
                 "failure side of commit")
        else:
            need("exit" not in record and "failed" not in record,"unplanned exit")


def summarize(rows):
    out = {}
    for label in TREATMENTS:
        group = [x for x in rows if x["treatment"]==label]
        need(len(group)==8,"missing treatment")
        result = out[label] = {}
        for shape in ("paced","burst"):
            subset = [x for x in group if x["shape"]==shape]
            data = {k:sum(x[k] for x in subset) for k in
                    ("offered","miss","ordinary","priority","candidate","overlap","updates","replica")}
            data.update(max_wait=max(x["wait"] for x in subset),
                        max_switch=max(x["first_ns"][0] for x in subset),
                        max_restore=max(x["first_ns"][1] for x in subset),
                        max_probe=max(x["probe_ns"][1] for x in subset))
            result[shape] = data
    return out


def compare(a,b,fixed,commit,run):
    need(sha(fixed)==sha(restart_seal(commit,run)) and a["seed"]!=b["seed"],"trial identity")
    sites,decisions = {},{}
    for raw,sample in ((a,"a"),(b,"b")):
        _,rows = audit(raw,fixed,sample,recovery=True)
        sites[sample] = summarize(rows)
    for label in TREATMENTS:
        path,fault = label.split("@")
        if fault=="direct":
            continue
        reasons = []
        for site,table in sites.items():
            for shape,metrics in table[label].items():
                key = site+"/"+shape+"/"
                if metrics["priority"] or max(metrics["max_switch"],metrics["max_restore"])>BUDGET_MS*MS:
                    reasons.append(key+"deadline")
                if metrics["max_wait"]>SLO["train_wait_ms"]*MS or metrics["updates"]!=4*SLO["updates"]:
                    reasons.append(key+"training")
                if not metrics["overlap"] or not metrics["replica"]:
                    reasons.append(key+"missing exposure")
                for base in (["direct"] if fault=="none" else ["direct","none"]):
                    other = table[path+"@"+base][shape]
                    if any(metrics[k]>other[k] for k in ("ordinary","miss")):
                        reasons.append(key+"service vs "+base)
        decisions[label] = dict(status="reject" if reasons else "review",reasons=reasons)
    return dict(sites=sites,decisions=decisions,windows=128,release=False)


if __name__=="__main__":
    def read(name):
        return json.loads(Path("slot-"+name+".json").read_bytes())
    print(json.dumps(compare(read("a"),read("b"),read("seal"),*sys.argv[1:]),indent=2))
