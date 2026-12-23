"""GitHub runner supervisor. Only the meter containers mount the named volume."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from time import monotonic,sleep
from uuid import uuid4

from meter_outbox import settlement


def docker(*args,stdin=None,timeout=60):
    job = subprocess.run(["docker",*args],input=stdin,capture_output=True,text=True,timeout=timeout)
    if job.returncode:
        raise RuntimeError((args[:3],job.stdout[-500:],job.stderr[-1500:]))
    return job.stdout.strip()


def check(ok,reason):
    if not ok:
        raise RuntimeError(reason)


def wait_for(name,point,timeout=100):
    end = monotonic()+timeout
    while monotonic()<end:
        for line in docker("logs",name).splitlines():
            if line.startswith("{"):
                obj = json.loads(line)
                if obj.get("point")==point:
                    return obj
        sleep(.12)
    raise TimeoutError((name,point))


def http(*calls):
    raw = docker("exec","-i","reader","python","-B","meter_node.py","client",stdin=json.dumps(calls))
    return [json.loads(line) for line in raw.splitlines()]


def experiment(run):
    volume = uuid4().hex
    nodes,exits = [],[]
    shared = ("--network","usage-net")
    def start(n,mode,anchor):
        name = "bill"+str(n)
        config = dict(volume=volume,previous=n-1,anchor=anchor,mode=mode,run=run,
                      path="/store/usage.db",host="0.0.0.0",port=8127)
        alias = ("--network-alias","meter") if n<=2 else ()
        ident = docker("run","-d","--name",name,*shared,*alias,"--cpus","0.5","--memory","256m",
                       "-v","usage-book:/store","-e","NODE="+json.dumps(config),
                       "usage-lab","python","-B","-c",
                       "import os,json;from meter_node import serve;serve(**json.loads(os.environ['NODE']))")
        ready = wait_for(name,"started",10)
        mounts = json.loads(docker("inspect","-f","{{json .Mounts}}",name))
        mount, = [m for m in mounts if m["Destination"]=="/store"]
        nodes.append(dict(container=ident,mount=[mount["Type"],mount["Name"],mount["RW"]],
                          anchor=anchor,**ready))
        return name+":8127"

    def stop(n,point):
        name = "bill"+str(n)
        mark = wait_for(name,point)
        docker("kill","--signal","KILL",name)
        state = json.loads(docker("inspect","-f","{{json .State}}",name))
        check(state["ExitCode"]==137 and not state["OOMKilled"],"wrong exit")
        exits.append(dict(**mark,code=state["ExitCode"],oom=state["OOMKilled"]))
        docker("rm",name)

    docker("run","-d","--name","reader",*shared,"--cpus","0.5","--memory","256m",
           "usage-lab","sleep","600")
    start(1,"live",None)
    docker("run","-d","--name","trainers",*shared,"--cpus","2","--memory","5g","--shm-size","512m",
           "-e","GITHUB_SHA","-e","GITHUB_RUN_ID","usage-lab","python","-u","-c",
           'from functools import partial; from restart_trial import exercise; from file_live import run; '
           'run(partial(exercise,address="meter:8127"))')
    first_anchor = wait_for("bill1","anchor")["head"]
    stop(1,"credit-committed")
    second = start(2,"before",first_anchor)
    check(docker("wait","trainers",timeout=120)=="0","trainer failed")
    docker("cp","trainers:/lab/export","export")
    trace = json.loads(Path("export/trace.json").read_bytes())
    receiver = json.loads(docker("exec","bill2","python","-c",
        'from meter_volume import Binding;from meter_service import snapshot;import json,sys;'
        'print(json.dumps(snapshot(Binding("/store/usage.db",sys.argv[1],2),sys.argv[2])))',
        volume,run))
    check(receiver==trace["inbox"],"meter and controller differ")
    probe = run+"-probe"
    events = [dict(e,run=probe) for e in receiver["events"]]
    created = http(*[[second,"/receive",e] for e in events])
    check(all(code==200 and row["result"]=="inserted" for code,row in created),"probe setup")
    anchor = http([second,"/ready"])[0][1]["head"]
    changed = dict(events[0],compute=events[0]["compute"]+1)
    def disconnect(address,n,phase):
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(http,[address,"/receive",changed])
            stop(n,phase)
            return pending.result()[0]
    before = disconnect(second,2,"conflict-in-tx")
    third = start(3,"normal",anchor)
    boundary = http([third,"/ready"])[0][1]["head"]
    fourth = start(4,"after",boundary)
    stale = http([third,"/ready"],[third,"/snapshot/"+probe],[third,"/receive",changed])
    after = disconnect(fourth,4,"conflict-committed")
    fifth = start(5,"normal",boundary)
    original,dispute = http([fifth,"/snapshot/"+run],[fifth,"/snapshot/"+probe])
    check(original[0]==dispute[0]==200,"unreadable restored book")
    statuses = [settlement(probe,trace["records"],item["probe"]) for item in nodes[2:]]
    result = dict(volume=volume,nodes=nodes,exits=exits,stale=stale,disconnects=[before,after],
                  statuses=statuses,final=original[1],dispute=dispute[1],receiver=receiver)
    Path("volumes.json").write_text(json.dumps(result))
    print("handover",statuses,"container exits",len(exits))


if __name__=="__main__":
    experiment(os.environ["GITHUB_RUN_ID"])
