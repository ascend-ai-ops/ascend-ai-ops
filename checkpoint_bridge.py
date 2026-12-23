"""Run after the fork drill. Do not mount a source directory in the receiver."""
import json
from pathlib import Path
from time import monotonic_ns, sleep
from uuid import uuid4

from site_trial import LOCK
from volume_trial import docker, check


def start(name,command,extra=()):
    ident = docker("run","-d","--network","read-net","--name",name,*LOCK,
                   "--tmpfs","/tmp:rw,noexec,nosuid,size=32m,mode=1777",*extra,"usage-lab",*command)
    mounts = json.loads(docker("inspect","-f","{{json .Mounts}}",name))
    return dict(container=ident,binds=[[m["Destination"],m["RW"]] for m in mounts
                                        if m["Type"] in ("bind","volume")])


def handoff():
    root = Path("export").resolve()
    report = json.loads((root/"trace.json").read_bytes())
    client = start("collector",("sleep","360"))
    check(client["binds"]==[],"receiver has access to host files")
    servers = []
    for seq,_,_,obj in report["steps"]:
        name = "vault"+str(seq)
        src = root/f"{seq}.pt"
        node = start(name,("python","-B","site_guard.py","serve"),
                     ("-v",str(src)+":/copy/receipt:ro"))
        # Check only readiness. Never retry a grant or a data transfer.
        for _ in range(50):
            if docker("exec",name,"python","-B","-c",
                      'from pathlib import Path; print(Path("/tmp/reads.db").exists())')=="True":
                break
            sleep(.1)
        else:
            raise TimeoutError("endpoint")
        key,tracking = uuid4().hex,uuid4().hex
        expires = monotonic_ns()+30_000_000_000
        for action in ("reserve","arm"):
            cfg = dict(seq=seq,key=key,action=action,expected=obj,expires=expires)
            code = docker("exec","-i",name,"python","-B","site_guard.py","control",
                          stdin=json.dumps(cfg))
            check(int(code)==(201 if action=="reserve" else 200),"permission")
        cfg = dict(seq=seq,key=key,tracking=tracking,expected=obj,size=src.stat().st_size)
        receipt = json.loads(docker("exec","-i","collector","python","-B","checkpoint_client.py",
                                  "read",stdin=json.dumps(cfg)))
        ledger = json.loads(docker("exec",name,"python","-B","site_guard.py","audit"))
        servers.append(dict(**node,seq=seq,tracking=tracking,receipt=receipt,ledger=ledger))
        docker("rm","-f",name)
    orders = json.loads(docker("exec","collector","python","-B","checkpoint_client.py","export"))
    docker("cp","collector:/tmp/received","received")
    return dict(client=client,servers=servers,orders=orders)


if __name__=="__main__":
    Path("transfer.json").write_text(json.dumps(handoff()))
