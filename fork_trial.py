"""Two restored meter instances on different volumes, plus an independent commit point."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from uuid import uuid4

from fork_journal import head, snapshot
from volume_trial import docker, check, wait_for, http


def experiment(run):
    book,a,b = [uuid4().hex for _ in range(3)]
    info = dict(book=book,writers=[a,b],nodes={})
    store = "/store/data.db"

    def start(name,*args):
        ident = docker("run","-d","--name",name,"--network","journal-net","--cpus","0.5",
                       "--memory","256m","-v",name+"-data:/store","usage-lab","python","-u",
                       "fork_node.py","serve",book,*args)
        if args:
            docker("network","connect","usage-net",name)
        mount, = json.loads(docker("inspect","-f","{{json .Mounts}}",name))
        info["nodes"][name] = dict(id=ident,volume=mount["Name"],
            start=wait_for(name,"started",10)["head"])

    def dump(name):
        return json.loads(docker("exec",name,"python","fork_node.py","dump",book))

    def promote(writer,previous,anchor,candidate):
        return int(docker("exec","-i","journal","python","-c",
               'import json,sys;from fork_journal import promote;print(promote(*json.load(sys.stdin)))',
               stdin=json.dumps([store,book,writer,previous,anchor,candidate])))

    for name,cmd in [("journal","init"),("meter","empty")]:
        docker("run","--rm","--network","none","-v",name+"-data:/store","usage-lab",
               "python","fork_node.py",cmd,book)
    start("journal")
    address = docker("inspect","-f",'{{(index .NetworkSettings.Networks "journal-net").IPAddress}}',
                     "journal")+":8128"
    first = promote(a,0,head([]),head([]))
    start("meter",address,a,str(first))
    docker("run","-d","--name","reader","--network","usage-net","--memory","256m",
           "usage-lab","sleep","600")
    docker("run","-d","--name","trainers","--network","usage-net","--cpus","2",
           "--memory","5g","--shm-size","512m","-e","GITHUB_SHA","-e","GITHUB_RUN_ID",
           "usage-lab","python","-u","-c",
           'from functools import partial; from restart_trial import exercise; from file_live import run; '
           'run(partial(exercise,address="meter:8127"))')
    check(docker("wait","trainers",timeout=150)=="0","training failed")
    docker("cp","trainers:/lab/export","export")
    info["seed"] = wait_for("meter","seed",3)["head"]
    info["lost"] = wait_for("meter","lost",3)["head"]
    original = dump("journal")
    check(dump("meter")==original,"old projection")
    receiver = snapshot(original,run)
    check(receiver==json.loads(Path("export/trace.json").read_bytes())["inbox"],"sender mismatch")
    docker("cp","meter:/store/seed.db","seed.db")
    docker("run","--rm","--network","none","-v","spare-data:/store",
           "-v",str(Path("seed.db").resolve())+":/seed:ro","usage-lab","cp","/seed",store)
    start("spare",address,b,"2")
    old,new = "meter:8127","spare:8127"
    base = dict(receiver["events"][0],run=run+"-probe")
    late = dict(base,compute=base["compute"]+87)
    read = "/snapshot/"+run
    info["early"] = http([new,read],[new,"/receive",base])
    with ThreadPoolExecutor(1) as pool:
        held = pool.submit(http,[old,"/receive",late])
        info["inflight"] = wait_for("meter","preflight",8)
        second = promote(b,first,head(original),head(dump("spare")))
        info["epochs"] = [first,second]
        docker("exec","meter","touch","/tmp/resume")
        info["late"] = held.result()
        info["resume"] = wait_for("meter","resumed",3)
    info["stale"] = http([old,read],[old,"/receive",late])
    info["caught"] = http([new,read],[new,"/ready"])
    docker("network","disconnect","journal-net","spare")
    info["offline"] = http([new,read],[new,"/receive",late])
    info["held"] = [head(dump(n)) for n in ("meter","spare","journal")]
    docker("network","connect","journal-net","spare")
    info["online"] = http(
        [new,"/receive",base],[new,"/receive",base],[new,"/receive",late],
        [new,read+"-probe"],[new,read])
    info["records"] = dump("journal")
    info["final"] = [head(dump(n)) for n in ("meter","spare","journal")]
    return dict(receiver=receiver,fork=info)


if __name__=="__main__":
    Path("fork-trace.json").write_text(json.dumps(experiment(os.environ["GITHUB_RUN_ID"])))
