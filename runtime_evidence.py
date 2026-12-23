"""Replay same-host driver and worker intervals and a separate two-container Ray trace."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from irregular import ARMS,MS,RAY,schedule
from pressure_archive import capture
from slot_review import need

RUN = ("51393521296","ca7fd27eae5a3ebdcd393b78bc6a95b192ca61ab","c777a198a98776ebf02dc5773ad3afa964bbdb52d09b89322dbf518f492c417d")
CLUSTER = "51392255920"
CLUSTER_SHA = "232579569e8129c3f33cf24df690fb7aff4086e572527deacec6b08b21494788"


def distribution(values):
    ordered = sorted(values)
    return dict(n=len(ordered),p50=ordered[(len(ordered)-1)//2],
                p95=ordered[(len(ordered)*95-1)//100],maximum=ordered[-1])


def cluster(raw):
    need(sha256(raw).hexdigest()==CLUSTER_SHA,"changed Ray artifact")
    report = json.loads(raw)
    driver,actor = report["workers"]
    series = report["sequence"]["runtime"]
    samples = series["trace"]["samples"]
    identity = report["sequence"]["portfolio"]["manifest"]
    need(report["commit"]==RAY and driver["node"]==series["trace"]["driver"]!=actor["node"]
         and driver["container"]!=actor["container"] and series["release"] is False
         and series["trace"]["quota"]=="100000 100000" and series["widths"]==[1,4,8,8,4,1]
         and series["requests"]==len(samples)*32==832,"cluster mismatch")
    groups = {}
    offset = done = returned = 0
    for width in series["widths"]:
        group = groups.setdefault(width,dict(submit=[],caller=[],model=[]))
        sent = returned
        for i in range(offset,offset+width):
            a = samples[i]
            b = a["response"]
            need(actor["actor"]==b["actor"]==identity["producer"] and b["workload"]==identity["workload"]
                 and actor["node"]==b["node"] and b["serial"]==i and b["quota"]=="100000 100000",
                 "unmatched model")
            # The driver and actor clocks have no common origin in the contract.
            need(sent<a["before"][-1]<=a["start"]<a["sent"]<=samples[offset+width-1]["sent"]
                 <=a["received"]<=a["after"][0] and returned<=a["received"],"caller timeline")
            need(done<b["before"][-1]<=b["begin"]<b["end"]<=b["after"][0],"actor timeline")
            sent,returned,done = a["sent"],a["received"],b["end"]
            group["submit"].append(sent-a["start"])
            group["caller"].append(returned-a["start"])
            group["model"].append(done-b["begin"])
        offset += width
    return {str(k):{name:distribution(v) for name,v in g.items()} for k,g in groups.items()}


def runtime(source,report):
    durations = {key:[] for key in ("submit","after_idle","collect","compute","file_sync","sample_gap","close_gap",
                                    "writer_queue","ledger","confirmation")}
    seen = Counter()
    peak = {}
    profiles = {}
    work = list(schedule(source["seed"]))
    need(len(work)==len(source["records"]),"incomplete runtime sample")
    peaks = {}
    for gen,(c,r) in enumerate(zip(work,source["records"]),1):
        tr = r["training"]
        samples = r["samples"]
        events = r["events"]
        t = r["begin"]
        a,b,delay,sync,*_ = events[15]["flush"]
        durations["file_sync"].append(sync-delay)
        durations["sample_gap"].extend(y[0]-x[0] for x,y in zip(samples[:-2],samples[1:-1]))
        durations["close_gap"].append(samples[-1][0]-samples[-2][0])
        old = t
        key = c["stratum"]
        stats = profiles.setdefault(key,{}).setdefault(c["mode"],Counter())
        stats["neighbor_ns"] += events[15]["finished"]-t-c["arrivals"][15]
        for i,e in enumerate(events):
            priority = i in c["priority"]
            deadline = t+c["arrivals"][i]+(100 if priority else 25)*MS
            missed = e["state"]!="accept" or e["finished"]>deadline
            stats["priority_missed" if priority else "ordinary_missed"] += int(missed)
            if e["epoch"] is None:
                continue
            edge = max(old,e["submitted"])
            end = e["checked"]
            gap = max(0,end-edge)
            old = e["returned"]
            durations["submit"].append(e["submitted"]-e["rpc"])
            durations["after_idle"].append(gap)
            durations["collect"].append(e["collected"]-old)
            if e["answer"]:
                durations["compute"].append(e["answer"][2]-e["answer"][1])
                for label,first,last in (("writer_queue","enqueued","started"),("ledger","writing","finished"),
                                         ("confirmation","finished","accounted"),("collect","returned","collected")):
                    length = e[last]-e[first]
                    if label!="collect":
                        durations[label].append(length)
                    if length>peaks.get(label,{}).get("ns",-1):
                        peaks[label] = dict(generation=gen,index=i,ns=length,mode=c["mode"],stratum=key)
            if gap>=10*MS or gap>peak.get("ns",-1):
                hit = any(x[0]<end and y[-1]>edge and y[3]>x[3] for x,y in zip(samples,samples[1:]))
                training = edge<tr["end"] and end>tr["start"]
                flush = edge<sync and end>a
                if gap>=10*MS:
                    seen.update(long_idle=1,with_throttle=int(hit),training=int(training),
                                file=int(flush),missed=int(missed))
                if gap>peak.get("ns",-1):
                    peak = dict(generation=gen,index=i,mode=c["mode"],stratum=key,ns=gap,
                                submit_ns=e["submitted"]-e["rpc"],throttle=hit,training=training,
                                file=flush,state=e["state"],missed=missed)
    totals = report["totals"]
    for metric in ("long_idle","with_throttle"):
        need(seen[metric]==totals.get(metric,0),"interval mismatch")
    for mode in ARMS:
        for metric in ("priority_missed","ordinary_missed"):
            need(sum(g[mode][metric] for g in profiles.values())==report["modes"][mode][metric],
                 "service class mismatch")
    return dict(durations_ns={k:distribution(v) for k,v in durations.items()},long_gaps=seen,
                longest=peak,peaks=peaks,profiles=profiles)


def study():
    raw = Path(__file__).with_name("examples").joinpath("cpu-report-"+CLUSTER+".json").read_bytes()
    _,source,_,_,report = capture(RUN,"irregular")
    return dict(cluster_ns=cluster(raw),single=runtime(source,report),
                outcome={k:v for k,v in report.items() if k!="groups"},release=False)


if __name__=="__main__":
    print(json.dumps(study(),indent=2,sort_keys=True))
