"""Audit on-volume writer generations, the interrupted prefix, and the final remount."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from alarm_review import require,same
from meter_review import inspect_order,ordered,positive

SEQUENCES = {"A":("cold","warm"),"B":("warm","cold")}
ORDINARY_LIMIT_NS = 250_000_000


def containers(data,isolated):
    rows = data["containers"]
    require(len(rows)==(2 if isolated else 1),"wrong container count")
    ids = set()
    for i,(uid,cpu,ram,swap,network,oom,code,state) in enumerate(rows):
        require(re.fullmatch("[0-9a-f]{64}",uid) and uid not in ids and network=="none" and
                oom=="false","unexpected container")
        ids.add(uid)
        if i==0:
            require((int(cpu),int(ram),code,state)==
                    (1750000000 if isolated else 2000000000,(6112 if isolated else 6144)*2**20,
                     "0","running"),"wrong primary limit")
        else:
            require((int(cpu),int(ram),int(swap),code,state)==
                    (250000000,32*2**20,32*2**20,"42","exited"),"wrong spare limit or exit")


def inspect(data,rev,key,mode,*,bounded=False):
    isolated = bounded and mode=="warm"
    require(("containers" in data)==bounded,"missing or unexpected host proof")
    if bounded:
        containers(data,isolated)
    require(mode in ("cold","warm") and key.endswith("-"+mode+"-sliced"),"wrong launch policy")
    r = inspect_order(data,rev,key,"sliced")
    interruption = data["interruption"]
    require(interruption["restart"]["start"]-interruption["fault"]["end"]>=3_250_000_000,
            "short outage")
    meter = data["meter_overlap"]
    writer = meter["writer"]
    chunks = writer["chunks"]
    h = writer["handoff"]
    first,second = h["first"],h["second"]
    anchor = h["anchor"]
    require(h["mode"]==mode and re.fullmatch("[0-9a-f]{32}",h["volume"]) and
            same(h["authority"],[[1,h["volume"],2]]),"unexpected generation")
    ids = [first["pid"],second["pid"]]
    used = set(map(int,data["owners"])) | {pid for pid,_ in data["dispatch"]["exits"]}
    require(positive(*ids) and len(set(ids))==2 and not used.intersection(ids)
            and first["exit"]==41 and ("exit" not in second if isolated else second["exit"]==42),"unexpected writer lifecycle")
    require(ordered(first["started"],first["ready"],data["window"][0],chunks[0]["start"],
                    chunks[3]["committed"],first["in_transaction"],first["observed"],
                    anchor["at"],h["rejected"],chunks[4]["start"],chunks[7]["ending"],
                    second["observed"],h["confirmed"],data["stop_ns"]) and
            writer["committed"]==h["confirmed"],"lost acknowledgement ordering")
    require(positive(second["cpu"],second["peak_kib"]) and
            ordered(second["started"],second["ready"],anchor["at"]),"standby resources")
    if isolated:
        sample = chunks[6]["usage_sample"]
        require(second["run"]==key and second["cap"]==32*2**20 and
                ordered(second["ready"],first["started"],first["ready"],second["connected"],data["window"][0])
                and ordered(chunks[6]["committed"],sample["at"],chunks[7]["start"])
                and positive(sample["current"],sample["cpu"],sample["peak_kib"])
                and sample["cpu"]>=second["cpu"],"unverified standby")
    elif mode=="cold":
        require(first["observed"]<second["started"],"not on demand")
    else:
        require(first["ready"]<second["started"]<second["ready"]<data["window"][0],"not prestarted")
    history = [[i,1+i//4,ids[i//4],c["start"],c["ending"]] for i,c in enumerate(chunks)]
    require(same(h["history"],history) and same(anchor,dict(rows=16,billed=0,history=history[:4],
            at=anchor["at"])),"unexpected recovery prefix")
    io = h["io"]
    volume = data["volume_check"]
    load_file = io["file"]
    alarm_file = meter["files"][0]
    require(len(load_file)==2 and positive(*load_file) and load_file[0]==alarm_file[0]
            and load_file!=alarm_file and io["size"]==64*262144,"unrelated volume")
    digest = sha256()
    marks = io["marks"]
    require(len(marks)==64 and ordered(data["alarms"][1][4],io["start"],io["end"],data["stop_ns"]),
            "missing background load")
    last = io["start"]
    for n,(start,end) in enumerate(marks):
        require(ordered(last,start,end,io["end"]),"overlapping or missing sync")
        last = end
        digest.update(bytes([n])*262144)
    during = [a for a,b in marks if writer["start"]<a<b<h["confirmed"]]
    require(during and min(during)<first["observed"]<max(during) and
            any(a>chunks[4]["start"] for a in during),"load missed takeover")
    require(ordered(data["stop_ns"],volume["at"]) and digest.hexdigest()==io["digest"] and
            same(volume,dict(file=alarm_file,authority=h["authority"],rows=meter["rows"],
                             history=history,scope=meter["scope"],entries=data["dispatch"]["entries"],
                             load_digest=io["digest"],read_only=True,at=volume["at"])),
            "mount or receipt readback mismatch")
    extra = dict(active_peak_kib=sample["peak_kib"],active_cgroup_bytes=sample["current"]) if isolated else {}
    return dict(**extra,mode=mode,alarm_ns=r["alarm_ns"],late=r["late"],meter_ns=r["meter_ns"],
                ordinary_max_ns=max(r["ordinary_ns"]),priority_timeout=r["priority_timeout"],
                takeover_ns=anchor["at"]-first["observed"],confirmed_ns=h["confirmed"]-chunks[-1]["ending"],
                prestart_ns=max(0,first["observed"]-second["ready"]),syncs=len(during),
                launch_cpu_ns=second["cpu"],startup_peak_kib=second["peak_kib"],
                billed=r["usage"],training=r["units"],release=False)


def compare(orders,rev,key,*,bounded=False):
    require(set(orders)==set(SEQUENCES),"incomplete experiment")
    hosts,volumes = set(),set()
    results = {}
    for group,sequence in SEQUENCES.items():
        rows = orders[group]
        require(set(rows)==set(sequence),"missing launch comparison")
        a,b = (rows[m] for m in sequence)
        host = a["state_audit"]["machine"]
        require(host["boot"] not in hosts and same(host,b["state_audit"]["machine"]) and
                a["volume_check"]["at"]<b["window"][0],"unpaired orders")
        hosts.add(host["boot"])
        results[group] = {}
        for mode in sequence:
            order = rows[mode]
            trial = key+"-"+group+("-bounded" if bounded else "")+"-"+mode+"-sliced"
            results[group][mode] = inspect(order,rev,trial,mode,bounded=bounded)
            volumes.add(order["volume_check"]["authority"][0][1])
    require(len(volumes)==4,"reused order volume")
    # Synthetic acceptance limits for the experiment. No automatic deployment.
    veto = []
    for host,pair in results.items():
        warm,cold = pair["warm"],pair["cold"]
        for check,ok in (
                ("protected",warm["late"]==0 and not warm["priority_timeout"]),
                ("ordinary",warm["ordinary_max_ns"]<=ORDINARY_LIMIT_NS),
                ("billing",warm["meter_ns"]<=500_000_000 and warm["meter_ns"]<cold["meter_ns"]),
                ("recovery",warm["takeover_ns"]<cold["takeover_ns"]),
                ("memory",warm["startup_peak_kib"]<=32768 and (not bounded or
                 (warm["active_peak_kib"]<=32768 and warm["active_cgroup_bytes"]<=32*2**20)))):
            if not ok:
                veto.append([host,check])
    return dict(results=results,veto=veto,paired_gate=not veto,release=False)


if __name__=="__main__":
    path,rev,key,mode = sys.argv[1:5]
    root = Path(path)
    if mode in ("compare","bounded"):
        orders = {g:{m:json.loads((root/("recovery-"+g)/(m+".json")).read_bytes()) for m in seq}
                  for g,seq in SEQUENCES.items()}
        result = compare(orders,rev,key,bounded=mode=="bounded")
    else:
        data = json.loads(root.read_bytes())
        data["volume_check"] = json.loads(Path(sys.argv[5]).read_bytes())
        if len(sys.argv)==7:
            data["containers"] = [line.split() for line in Path(sys.argv[6]).read_text().splitlines()]
        root.write_text(json.dumps(data,sort_keys=True))
        result = inspect(data,rev,key,mode,bounded=len(sys.argv)==7)
    print(json.dumps(result,sort_keys=True))
