"""Queue a customer verification during a single interruptible lab slice."""
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns as clock,sleep
from uuid import uuid4

import ray
from alarm_review import require
from lease_ledger import Ledger,SCOPE
from lease_worker import initial,train
from order_planning import stable
from returned_slot_live import observed
from slot_gate import Gate,POLICY,SLICE,qualified


@ray.remote(num_cpus=1,resources={"training":1},max_restarts=0,max_task_retries=0)
class Lab:
    def __init__(self,scope):
        self.model = initial()
        self.gate = Gate(scope)

    def ready(self):
        return dict(pid=str(os.getpid()),expires=self.gate.until,start=clock(),initial=self.model.evaluate())

    def run(self,scope,folder,method):
        require(self.gate.claim(scope,0)=="claimed","unavailable trial")
        folder = Path(folder)
        steps = []
        for i in range(SLICE):
            if method=="update" and (folder/"stop").exists():
                break
            a = clock()
            train(self.model)
            steps.append([a,clock()])
            if i==3:
                (folder/"arrival").touch(exist_ok=False)
        while not (folder/"stop").exists():
            require(clock()<self.gate.until,"missing stop")
            sleep(.001)
        seen = clock()
        require(json.loads((folder/"stop").read_bytes())==scope,"wrong withdrawal")
        self.gate.cancel(scope)
        return dict(steps=steps,seen=seen,denial=self.gate.claim(scope,1),model=self.model.evaluate(),end=clock())


@ray.remote(num_cpus=1,resources={"training":1},max_retries=0,max_calls=1)
def verify(scope):
    # Independent reproduction of the customer reference, with no access to the order ledger.
    start = clock()
    work = initial()
    warm = clock()
    for _ in range(4):
        train(work)
    state = work.evaluate()
    return dict(scope=scope,pid=str(os.getpid()),start=start,warm=warm,model=state,end=clock())


def cycle(order,desk,monitor,method,index,frames):
    require(stable(frames,clock(),start_epoch=5+4*index) and desk.snapshot(SCOPE)==POLICY and order.free()==[2,1,0]
            and desk.control.execute("SELECT count(*) FROM leases WHERE closed IS NULL").fetchone()==(0,),
            "unavailable before trial")
    scope = [*SCOPE,order.run,5,method,uuid4().hex]
    d = dict(scope=scope,method=method,start=clock(),before=Ledger(desk).receipts())
    worker = Lab.remote(scope)
    try:
        d["worker"] = ray.get(worker.ready.remote(),timeout=25)
        d["held"] = observed(monitor,7+4*index,order,training=0)
        require(desk.snapshot(SCOPE)==POLICY and order.free()==[1,0,0],"scope changed")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = worker.run.remote(scope,tmp,method)
            while not (root/"arrival").exists():
                require(clock()<d["worker"]["expires"],"no arrival")
                sleep(.0005)
            d["arrival"] = clock()
            check = verify.remote(scope)
            d["submitted"] = clock()
            d["free"] = order.free()
            require(d["free"]==[1,0,0] and not ray.wait([check],timeout=0)[0],"trial lost its slot")
            (root/"next").write_text(json.dumps(scope))
            d["stop"] = clock()
            (root/"next").replace(root/"stop")
            d["slice"] = ray.get(result,timeout=20)
    finally:
        d["kill"] = clock()
        ray.kill(worker,no_restart=True)
    d["customer"] = ray.get(check,timeout=40)
    d["receipt"] = clock()
    until = clock()+10_000_000_000
    while Path("/proc",d["worker"]["pid"]).exists() or order.free()!=[2,1,0]:
        require(clock()<until,"unreturned slot")
        sleep(.05)
    d["returned"] = observed(monitor,8+4*index,order,training=1)
    d["after"] = Ledger(desk).receipts()
    d["policy"] = desk.snapshot(SCOPE)
    return d


def exercise(order,desk,monitor):
    require(qualified(order,desk,clock()),"unconfirmed slot")
    site = os.environ["SLOT_SITE"]
    modes = ("slice","update") if site=="A" else ("update","slice")
    first = cycle(order,desk,monitor,modes[0],0,order.readings)
    fresh = []
    for e in (9,10):
        monitor.observe(dict(readings=fresh),e)
        fresh[-1]["free"] = order.free()
    second = cycle(order,desk,monitor,modes[1],1,fresh)
    return dict(site=site,host=sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest(),
                rounds=[first,second],fresh=fresh,release=False)
