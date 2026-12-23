"""Rebuild the two host timelines, first durable update and net billed steps."""
import json
import os
from pathlib import Path
import sys
from alarm_review import require,same
from lease_bill import match_epochs
from lease_ledger import SCOPE
from relay_contract import claim,stamp,seal,fresh,UNVERSIONED

ORDER = ("target_start","download_start","downloaded","build_start","built","screen_start","screened",
         "transfer_start","transferred","start_actor")


def valid_clock(series):
    for row in series:
        require(len(row)==2 and all(type(t) is int and t>0 for t in row),"clock format")
    for x,y in zip(series,series[1:]):
        require(0<x[0]<y[0] and 0<x[1]<y[1] and abs((y[1]-x[1])-(y[0]-x[0]))<100_000_000,
                "local clock discontinuity")


def audit(data,sha,run,*,warm=False,standby=False):
    old,new,check,permit,host = (data[k] for k in ("source","target","screen","grant","host"))
    seal(old,sha,run)
    if (sha,run) not in UNVERSIONED:
        require(same(new["policies"],[["v1",1,"awaiting_transfer",2,0],["v1",1,"auto",3,0]]),
                "unexpected policy or manual control")
    machine = check["machine"]
    require(same(claim(old,machine,sha,run),permit) and same(old["contract"],new["contract"]),
            "grant binding")
    require(old["receipts"]==["committed"]*2 and old["blocked"]=="denied","source continuation")
    owner = new["owner"]
    require(owner.startswith(machine["boot"]+"/") and owner.split("/")[-1].isdigit() and
            new["closed"]==old["closed"]+[[owner,3,"released"]] and new["slot"]==[1,0,1],
            "wrong slot")
    steps = new["steps"]
    require(steps[:2]==old["steps"] and [r[:3] for r in steps[2:]]==[[3,owner,3],[4,owner,3]]
            and len({r[3] for r in steps})==4 and all(len(r[3])==64 for r in steps),"wrong progress")
    require(new["receipts"]==["committed","duplicate"]*2 and new["denied"]==["denied"]*3 and
            same(new["states"],old["machine"]["baseline"][1:]),"incorrect recovery")
    meter = new["meter"]
    require(len(meter)==7 and same(meter[-1],meter[-2]),"meter redelivery")
    for event,(name,n,units,reverse,epoch) in zip(meter,
        [("step-1",1,1,"",1),("step-2",2,1,"",1),("dropped",3,1,"",1),
         ("step-3",3,1,"",3),("step-4",4,1,"",3),("reverse",3,-1,"dropped",1)]):
        key = old["owner"] if epoch==1 else owner
        require(same(event,dict(epoch=epoch,line=dict(event=name,tenant=SCOPE[0],order=SCOPE[1],
                run=run,step=n,owner=key,units=units,reverses=reverse))),"wrong charge")
    balance = [match_epochs(steps,new["closed"],run,meter[:n]) for n in (5,6,7)]
    require(balance==new["balance"]==["pending","matched","matched"],"wrong balance")
    a,b = old["clocks"],new["clocks"]
    valid_clock([a[k] for k in ("boot","ray","actor","cut","free","sealed")])
    extra = {}
    if warm:
        waiting = data["wait"]
        require(type(waiting["polls"]) is int and waiting["polls"]>0,"no availability check")
        local = ([host[k] for k in ("target_start","build_start","built","screen_start")]
                 +[check["begin"],check["end"],host["screened"],waiting["started"],waiting["seen"]]
                 +[host[k] for k in ("download_start","downloaded","verified","transfer_start",
                                     "transferred","start_actor")])
        require(a["sealed"][1]<waiting["seen"][1],"observed seal before closure")
        fresh(check,host["verified"][0],sha,run)
        extra = dict(preparation_ns=host["screened"][0]-host["target_start"][0],
                     wait_ns=waiting["seen"][0]-waiting["started"][0],
                     finished_before_cut=host["screened"][1]<a["cut"][1])
        parts = dict(release=a["sealed"][0]-a["cut"][0],
                     between_hosts=waiting["seen"][1]-a["sealed"][1],
                     metadata=host["transfer_start"][0]-waiting["seen"][0])
    else:
        local = [host[k] for k in ORDER[:6]]+[check["begin"],check["end"]]+[host[k] for k in ORDER[6:]]
        require(a["sealed"][1]<host["target_start"][1],"host clock order")
        parts = dict(release=a["sealed"][0]-a["cut"][0],between_hosts=host["target_start"][1]-a["sealed"][1],
                     metadata=host["build_start"][0]-host["target_start"][0],
                     build=host["built"][0]-host["build_start"][0],
                     calibration=host["transfer_start"][0]-host["built"][0])
    if standby:
        require(warm and check["owner"]==owner and type(check["child"]) is int and
                check["child"]==new["child"]>0 and check["active_leases"]==0,"unbound standby")
        local[4:4] = [b[k] for k in ("boot","ray","actor")]
        local.append(b["pickup"])
        extra["reserved_ns"] = b["lease"][0]-b["actor"][0]
    else:
        local.extend(b[k] for k in ("boot","ray","actor"))
    local.extend(b[k] for k in ("lease","loaded","step3"))
    early = {("e59657cc2c7fce7ef5449ca625a02c70581c455e","51415660789-1"),
             ("355c3cc1c8f488d26b2fcfa1e1aebf0267371460","51416484726-1")}
    if standby or (sha,run) not in early or "readback" in new:
        stored = new["readback"]
        require(len(stored)==2,"missing committed payload")
        for step,record in enumerate(stored,3):
            require(record["step"]==step and record["digest"]==steps[step-1][3] and
                    same(record["state"],new["states"][step-2]),"readback differs")
        local.extend([stored[0]["at"],b["step4"],stored[1]["at"]])
        extra["first_readback_ns"] = stored[0]["at"][0]-b["step3"][0]
    else:
        local.append(b["step4"])
    valid_clock(local+[b["settled"]])
    if warm or "contract" in check:
        fresh(check,b["lease"][0],sha,run)
    parts.update(transfer=host["transferred"][0]-host["transfer_start"][0],
                 launch=b["lease"][0]-host["transferred"][0],
                 restore=b["loaded"][0]-b["lease"][0],update=b["step3"][0]-b["loaded"][0])
    require(abs(sum(parts.values())-(b["step3"][1]-a["cut"][1]))<150_000_000,"inconsistent clocks")
    return dict(source=old["machine"]["cpu"],target=machine["cpu"],bytes=sum(old["sizes"]),
                parts_ns=parts,estimated_ns=sum(parts.values()),units=4,net_old=2,net_new=2,
                lost_updates=1,duplicate_units=0,release=False,**extra)


if __name__=="__main__":
    if len(sys.argv)>1:
        p = Path("out/host.json")
        points = json.loads(p.read_bytes()) if p.exists() else {}
        if sys.argv[1]=="verified":
            src = json.loads(Path("out/source.json").read_bytes())
            check = json.loads(Path("out/screen.json").read_bytes())
            sha,run = os.environ["GITHUB_SHA"],os.environ["TRIAL"]
            fresh(check,stamp()[0],sha,run)
            Path("out/grant.json").write_text(json.dumps(claim(src,check["machine"],sha,run)))
        points[sys.argv[1]] = stamp()
        p.write_text(json.dumps(points))
    else:
        rows = {n:json.loads(Path("out",n+".json").read_bytes()) for n in ("source","target","screen","grant","host")}
        warm = os.environ.get("EARLY_SCREEN")=="1"
        if warm:
            rows["wait"] = json.loads(Path("out/wait.json").read_bytes())
        print(json.dumps(audit(rows,os.environ["GITHUB_SHA"],os.environ["TRIAL"],warm=warm,standby=os.getenv("STANDBY")=="1"),sort_keys=True))
        Path("relay.json").write_text(json.dumps(rows,indent=1,sort_keys=True)+"\n")
