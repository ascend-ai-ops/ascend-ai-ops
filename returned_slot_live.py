"""Run disposable RL updates while the original Ray service continues accepting calls."""
from hashlib import sha256
import os
from pathlib import Path
from time import monotonic_ns as clock,sleep,process_time_ns
from uuid import uuid4

import ray
from alarm_review import require
from lease_ledger import SCOPE,Ledger
from lease_worker import initial,train
from observability.live import query
from slot_gate import Gate,SLICE,qualified,POLICY


@ray.remote(num_cpus=1,resources={"training":1},max_restarts=0,max_task_retries=0)
class Trial:
    def __init__(self,scope):
        self.scope = scope
        self.model = initial()
        self.gate = Gate(scope)

    def hello(self):
        return dict(pid=str(os.getpid()),at=clock(),initial=self.model.evaluate(),expires=self.gate.until)

    def execute(self,scope,i):
        start = clock()
        state = self.gate.claim(scope,i)
        before = self.model.version
        steps = []
        cpu = process_time_ns()
        if state=="claimed":
            for _ in range(SLICE):
                a = clock()
                train(self.model)
                steps.append([a,clock()])
        consumed = process_time_ns()-cpu
        return dict(start=start,index=i,state=state,version=before,steps=steps,cpu_ns=consumed,
                    evaluation=self.model.evaluate(),end=clock())

    def revoke(self,scope):
        self.gate.cancel(scope)
        return clock()


def observed(monitor,epoch,order,*,training=None):
    server = monitor.server
    server.epoch = epoch
    start = clock()
    wanted = int(epoch==8) if training is None else training
    while clock()-start<8_000_000_000:
        point = dict(epoch=query("pool_epoch"),up=query('up{job="evening"}'),
                     online=query("pool_online"),training=query("pool_training"),free=order.free())
        if (point["epoch"]==[epoch] and point["up"]==[1] and point["online"]==[0]
                and point["training"]==[wanted] and point["free"]==[1+wanted,wanted,0]):
            return dict(point,start=start,end=clock())
        sleep(.05)
    raise TimeoutError(point)


def exercise(order,desk,monitor):
    if not qualified(order,desk,clock()):
        raise PermissionError("unconfirmed slot")
    key = [*SCOPE,order.run,POLICY[3],uuid4().hex]
    data = dict(scope=key,start=clock(),before=Ledger(desk).receipts(),slices=[],release=False,
                site=os.environ["SLOT_SITE"],host=sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest())
    worker = Trial.remote(key)
    def call(method,*args):
        return ray.get(method.remote(*args),timeout=25)
    try:
        hello = data["worker"] = call(worker.hello)
        data["held"] = observed(monitor,7,order)
        data["idle_start"] = clock()
        sleep(1.0)
        for i in range(5):
            require(desk.snapshot(SCOPE)==POLICY and order.free()==[1,0,0],"slot changed")
            data["slices"].append(call(worker.execute,key,i))
            if i==0:
                data["duplicate"] = call(worker.execute,key,i)
        data["withdraw"] = call(worker.revoke,key)
        data["late"] = call(worker.execute,key,5)
        data["idle_end"] = clock()
        sleep(1.0)
        data["stop"] = clock()
    finally:
        ray.kill(worker,no_restart=True)
    until = clock()+15_000_000_000
    while Path("/proc",hello["pid"]).exists() or order.free()!=[2,1,0]:
        if clock()>until:
            raise TimeoutError("slot was not returned")
        sleep(.05)
    data["returned"] = observed(monitor,8,order)
    data["after"] = Ledger(desk).receipts()
    data["policy"] = desk.snapshot(SCOPE)
    return data
