"""Offline reconstruction, including negative admissions and exact continuation."""
import json
import os
from pathlib import Path
import sys

from alarm_review import require,same
from order_compat import validate,valid

MODES = ("native","portable","fixed")
SITES = ("source","b","c")


def inspect(site,report,sha,run):
    require(report["emulator"].startswith("qemu-x86_64 version") and set(report["trials"])==set(MODES),
            "missing runtime")
    boots,cpus = set(),set()
    for mode in MODES:
        trials = report["trials"][mode]
        require(len(trials)==2,"missing repeat")
        for trial in trials:
            require([trial[f] for f in ("site","mode","commit","run")]==[site,mode,sha,run],
                    "different job")
            env = trial["identity"]
            boots.add(env["boot"])
            cpus.add(env["cpu"])
            validate(dict(env,baseline=trial["rows"]))
            require(valid(trial["digest"]) and 10000<trial["bytes"]<1000000,"checkpoint format")
            if mode!="native":
                require(env["math"] is True and env["mkl"]=="COMPATIBLE" and
                        all(env[field] is False for field in ("mkldnn","fastpath","flash")),
                        "wrong compatibility settings")
            else:
                require(env["mkl"] is None and env["fastpath"] is True and env["mkldnn"] is True,
                        "native control altered")
            times = trial["elapsed"]
            require(len(times)==5 and all(len(r)==2 and all(type(t) is int and t>0 for t in r) for r in times)
                    and all(a[0]<b[0] and a[1]<b[1] for a,b in zip(times,times[1:]))
                    and times[-1][0]<trial["container_ns"],"bad timing")
        require(same(trials[0]["identity"],trials[1]["identity"]) and
                same(trials[0]["rows"],trials[1]["rows"]),"local replay failed")
    require(len(boots)==len(cpus)==1,"host switched")
    return boots.pop(),cpus.pop()


def gate(source,target,site,sha,run):
    a,_ = inspect("source",source,sha,run)
    b,_ = inspect(site,target,sha,run)
    require(a!=b and site in SITES[1:],"host reuse")
    entries = {}
    for mode in MODES:
        orig = source["trials"][mode][0]
        trial = target["trials"][mode][0]
        differences = {key:[n for n,(l,r) in enumerate(zip(orig["rows"],trial["rows"]),1)
                            if not same(l[key],r[key])] for key in ("reference","adam","rng")}
        allow = not any(differences.values()) and (mode!="fixed" or source["emulator"]==target["emulator"])
        entries[mode] = dict(allowed=allow,differences=differences,digest=orig["digest"],bytes=orig["bytes"])
    return dict(site=site,run=run,commit=sha,inputs=entries)


def review(reports,sha,run):
    require(set(reports)==set(SITES),"missing site")
    machines = {s:inspect(s,r,sha,run) for s,r in reports.items()}
    require(len(set(x[0] for x in machines.values()))==len(SITES),"same boot")
    source = reports["source"]
    summary = {}
    speed = {}
    previous = (sha,run)==("d033a09d957b7393a91b039a4cf77abdcf59046d","51411099266-1")
    for site in SITES[1:]:
        target = reports[site]
        expected = gate(source,target,site,sha,run)
        require(same(target["gate"],expected),"admission changed")
        admitted = [m for m,row in expected["inputs"].items() if row["allowed"]]
        require(set(target["resumed"])==set(admitted),"unapproved transfer or missing continuation")
        for m in admitted:
            receipt = target["resumed"][m]
            orig = source["trials"][m][0]
            require(all(same(receipt[k],orig[k]) for k in ("commit","run","digest","bytes","mode"))
                    and receipt["site"]==site and same(receipt["identity"],target["trials"][m][0]["identity"])
                    and same(receipt["rows"],orig["rows"][1:]),"checkpoint or continuation mismatch")
            elapsed = receipt["elapsed"]
            require(len(elapsed)==2 and all(type(t) is int and t>0 for t in elapsed)
                    and elapsed[0]<receipt["container_ns"],"resume clock")
            if not previous:
                from migration_pair import score
                speed[site+"/"+m] = score(receipt)
        summary[site] = admitted
    costs = {s:{m:[round(t["elapsed"][-1][1]/1e6,3) for t in r["trials"][m]] for m in MODES}
             for s,r in reports.items()}
    return dict(cpus={s:row[1] for s,row in machines.items()},resumed=summary,
                cpu_ms=costs,speed=speed,release=False)


def load(path):
    return json.loads(Path(path).read_bytes())


def read(mode,stage):
    name = "results/"+mode+"-"+stage
    return dict(load(name+".json"),container_ns=int(Path(name+".ns").read_text()))


def main(action):
    sha = os.environ["GITHUB_SHA"]
    run = os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"]
    if action=="review":
        reports = {s:load("inputs/"+s+"/"+s+".json") for s in SITES}
        print(json.dumps(review(reports,sha,run),sort_keys=True))
        Path("migration.json").write_text(json.dumps(reports,sort_keys=True,indent=1)+"\n")
        return
    site = os.environ["SITE"]
    path = Path(site+".json")
    if action=="collect":
        report = dict(trials={m:[read(m,stage) for stage in ("first","second")] for m in MODES},
                      emulator=Path("results/emulator.txt").read_text().splitlines()[0])
        print(inspect(site,report,sha,run))
        if site!="source":
            report["gate"] = decision = gate(load("source.json"),report,site,sha,run)
            Path("results/gate.json").write_text(json.dumps(decision))
            with open(os.environ["GITHUB_OUTPUT"],"a") as output:
                for name,item in decision["inputs"].items():
                    print(name+"="+str(item["allowed"]).lower(),file=output)
            print(decision)
    elif action=="finish":
        report = load(path)
        report["resumed"] = {m:read(m,"resume") for m in MODES if Path("results/"+m+"-resume.json").exists()}
    else:
        raise ValueError(action)
    path.write_text(json.dumps(report,sort_keys=True))


if __name__=="__main__":
    main(sys.argv[1])
