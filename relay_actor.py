"""Run one side of a fenced, sequential Ray lease transfer in a networkless container."""
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import ray
from alarm_review import require
from assistant_drill import Desk
from lease_ledger import Ledger,SCOPE
from lease_bill import Line,match_epochs
from relay_contract import accept,claim,contract,stamp,fresh,stage

WORK = Path("/work")
OUT = Path("/out")
SHA = os.environ["GITHUB_SHA"]
RUN = os.environ["TRIAL"]


def load(name):
    return json.loads((OUT/(name+".json")).read_bytes())


def write(name,data):
    (OUT/(name+".json")).write_text(json.dumps(data,sort_keys=True))


def compute(action,context):
    env = dict(os.environ)
    env["EMULATOR"] = subprocess.check_output(["qemu-x86_64","--version"],text=True).splitlines()[0]
    result = subprocess.run(["qemu-x86_64","-cpu","Nehalem",sys.executable,"relay_compute.py",action],
                            env=env,input=json.dumps(context),check=True,timeout=170,
                            stdout=subprocess.PIPE,text=True)
    return json.loads(result.stdout)


@ray.remote(num_cpus=1,resources={"training":1},max_restarts=0,max_task_retries=0)
class Slot:
    def identity(self):
        boot = sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest()
        return boot+"/"+str(os.getpid())

    def standby(self):
        env = dict(os.environ)
        env["EMULATOR"] = subprocess.check_output(["qemu-x86_64","--version"],text=True).splitlines()[0]
        self.child = subprocess.Popen(["qemu-x86_64","-cpu","Nehalem",sys.executable,
                                      "relay_compute.py","standby"],stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE,env=env,text=True)
        return json.loads(self.child.stdout.readline())

    def execute(self,action,token,machine):
        if hasattr(self,"child"):
            message = json.dumps(dict(owner=self.identity(),token=token,machine=machine))
            stdout,_ = self.child.communicate(message+"\n",timeout=120)
            require(self.child.returncode==0,"standby child failed")
            return json.loads(stdout)
        return compute(action,dict(owner=self.identity(),token=token,machine=machine))


def available(expected,dead=None):
    until = time.monotonic()+30
    while time.monotonic()<until:
        capacity = ray.available_resources().get("training",0)
        if capacity==expected and (not dead or not Path("/proc",dead.split("/")[-1]).exists()):
            return capacity
        time.sleep(.05)
    raise TimeoutError("training slot not ready")


def refused(action):
    try:
        action()
    except PermissionError:
        return "denied"
    raise RuntimeError("unexpected write access")


def start(clocks):
    slots = [available(1)]
    job = Slot.remote()
    owner = ray.get(job.identity.remote(),timeout=30)
    slots.append(available(0))
    clocks["actor"] = stamp()
    return job,owner,slots


def source(desk,ledger,clocks):
    job,owner,slots = start(clocks)
    token = ledger.issue(owner,240_000_000_000)
    result = ray.get(job.execute.remote("source",token,None),timeout=180)
    require(result["receipts"]==["committed"]*2 and (WORK/"uncommitted").is_file(),"no pending step")
    clocks["cut"] = stamp()
    ray.kill(job,no_restart=True)
    stage(desk,"retired")
    slots.append(available(1,owner))
    clocks["free"] = stamp()
    ledger.close(token,owner)
    payload = (WORK/"uncommitted").read_bytes()
    stale = refused(lambda:ledger.commit(token,owner,3,payload))
    blocked = refused(lambda:ledger.issue("local-retry",1_000_000))
    blobs = ledger.db.execute("SELECT payload FROM progress ORDER BY step").fetchall()
    for i,(blob,) in enumerate(blobs,1):
        (OUT/f"step-{i}.pt").write_bytes(blob)
    clocks["sealed"] = stamp()
    return dict(result,contract=contract(SHA,RUN),owner=owner,slot=slots,dead=True,policy=desk.snapshot(SCOPE),
                stale=stale,blocked=blocked,lost=3,steps=ledger.receipts(),
                sizes=[len(b[0]) for b in blobs],clocks=clocks,
                closed=ledger.db.execute("SELECT owner,epoch,closed FROM leases").fetchall())


def bill(rows,leases):
    meter = []
    def add(key,step,owner,epoch,cancel=""):
        meter.append(dict(line=asdict(Line(key,*SCOPE,RUN,step,owner,-1 if cancel else 1,cancel)),epoch=epoch))
    for step,owner,epoch,_ in rows:
        add("step-"+str(step),step,owner,epoch)
        if step==2:
            add("dropped",3,owner,epoch)
    add("reverse",3,rows[0][1],1,"dropped")
    meter.append(meter[-1])
    return meter,[match_epochs(rows,leases,RUN,meter[:n]) for n in (5,6,7)]


def receive(desk,ledger,clocks,standby=False):
    stage(desk,"awaiting_transfer")
    job,owner,slots = start(clocks)
    if standby:
        begin = stamp()
        screen = ray.get(job.standby.remote(),timeout=180)
        if ledger.receipts() or ledger.db.execute("SELECT 1 FROM leases").fetchone():
            raise RuntimeError("standby has prior authority")
        write("screen",dict(screen,begin=begin,end=stamp(),contract=contract(SHA,RUN),
                            owner=owner,active_leases=0))
        (OUT/"ready").touch()
        until = time.monotonic()+240
        while not (OUT/"transferred").is_file():
            if time.monotonic()>until:
                raise TimeoutError("no handoff")
            time.sleep(.025)
        clocks["pickup"] = stamp()
    source = load("source")
    machine = load("screen")["machine"]
    grant = load("grant")
    blobs = [Path("/transfer",f"step-{n}.pt").read_bytes() for n in (1,2)]
    def issue():
        return accept(ledger,source,machine,grant,blobs,SHA,RUN,owner)
    fresh(load("screen"),time.monotonic_ns(),SHA,RUN)
    before = desk.snapshot(SCOPE)
    token = issue()
    after = desk.snapshot(SCOPE)
    clocks["lease"] = stamp()
    denied = [refused(issue),refused(lambda:ledger.read(grant["source"],source["owner"]))]
    result = ray.get(job.execute.remote("target",token,machine),timeout=180)
    clocks.update(result.pop("clocks"))
    ray.kill(job,no_restart=True)
    slots.append(available(1,owner))
    ledger.close(token,owner)
    denied.append(refused(issue))
    rows = ledger.receipts()
    leases = ledger.db.execute("SELECT owner,epoch,closed FROM leases ORDER BY rowid").fetchall()
    meter,balance = bill(rows,leases)
    clocks["settled"] = stamp()
    return dict(result,contract=contract(SHA,RUN),owner=owner,slot=slots,closed=leases,steps=rows,
                policies=[before,after],denied=denied,meter=meter,balance=balance,clocks=clocks)


def main(action):
    clocks = dict(boot=stamp())
    if action in ("screen","preflight"):
        machine = compute("screen",{})
        write("screen",dict(machine=machine,begin=clocks["boot"],end=stamp(),contract=contract(SHA,RUN)))
        if action=="screen":
            write("grant",claim(load("source"),machine,SHA,RUN))
        return
    WORK.mkdir()
    ray.init(num_cpus=2,resources={"training":1},include_dashboard=False,object_store_memory=128*1024**2)
    try:
        clocks["ray"] = stamp()
        with closing(Desk(WORK)) as desk:
            desk.configure(SCOPE,"v1")
            ledger = Ledger(desk)
            if action=="source":
                result = source(desk,ledger,clocks)
            else:
                result = receive(desk,ledger,clocks,action=="standby")
                action = "target"
            write(action,result)
            print(action,result["owner"],result["slot"],result["receipts"])
    finally:
        ray.shutdown()


if __name__=="__main__":
    main(sys.argv[1])
