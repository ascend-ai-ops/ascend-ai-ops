"""Time online requests during a controlled handoff on a shared two-CPU Ray node."""
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from time import monotonic_ns as now, sleep, process_time_ns

import ray
import torch
from alarm_review import require,same
from assistant_drill import Desk
from capacity_plan import design,resolve,boundary,acquire,SPAN,MS,sha
from checkpoint_start import empty_policy
from cpu_sequence import prompts,score
from lease_bill import Line,match_epochs
from lease_ledger import SCOPE,Ledger
from lease_worker import initial,train,restore,validate_loaded
from migration_lab import identity,snapshot
from recovery_profile import calibrate,observation
from relay_contract import stage
from slot_queue import Queue


@ray.remote(num_cpus=1,max_restarts=0,max_task_retries=0)
class Service:
    def __init__(self):
        self.actor = str(os.getpid())
        self.serving = initial()
        self.rows = prompts(True).repeat(2,1)
        self.prepared = None
        self.cached = None
        self.calibration = None
        for i in range(8):
            self.infer(i)

    def info(self):
        return [self.actor,self.serving.evaluate()]

    def infer(self,i):
        start = now()
        values = self.rows.roll(i%32,0)
        correct = int(score(values,self.serving.model.generate(values,greedy=True)).sum())
        return [self.actor,start,now(),correct]

    def screen(self,mode,expected):
        begin,cpu = now(),process_time_ns()
        require(self.prepared is None and self.cached is None,"previous reservation")
        actual = calibrate()
        require(same(actual,expected),"calibration mismatch")
        self.cached = sha(actual)
        if mode=="reserve":
            self.prepared = empty_policy()
        return [begin,now(),process_time_ns()-cpu,self.cached]

    def transfer(self,folder,expected,mode):
        log = dict(begin=now())
        with closing(Desk(folder)) as desk:
            ledger = Ledger(desk)
            if mode=="demand" and desk.current(SCOPE)[1]=="awaiting_transfer":
                log["late"] = self.screen(mode,expected)
            if mode=="cached":
                from capacity_cache import binding,valid_entry
                if desk.snapshot(SCOPE)==("v1",1,"awaiting_transfer",2,0):
                    key = binding(dict(identity(),baseline=expected),self.actor,os.environ["GITHUB_SHA"],
                                  os.environ["TRIAL"],Path("/sys/fs/cgroup/cpu.max").read_text().strip())
                    at = now()
                    hit = valid_entry(self.calibration,key,at)
                    log["cache"] = [at,key,hit]
                    if hit:
                        self.cached = sha(expected)
                    else:
                        log["late"] = self.screen(mode,expected)
                        self.calibration = [key,log["late"][1]]
                else:
                    self.calibration = None
            log["before"] = desk.snapshot(SCOPE)
            try:
                token = acquire(ledger,self.actor)
            except PermissionError:
                if mode=="cached":
                    self.calibration = None
                log["denied"] = now()
            else:
                log["grant"] = now()
                require(self.cached==sha(expected),"no matching screen")
                model = self.prepared if self.prepared is not None else empty_policy()
                log["rows"] = []
                log["commits"] = []
                for step in (2,3,4):
                    current,payload = ledger.read(token,self.actor)
                    require(current==step,"readback boundary")
                    data = torch.load(BytesIO(payload),map_location="cpu",weights_only=True)
                    restore(model,data,step)
                    validate_loaded(model,data)
                    state = observation(model)
                    require(same(state,expected[step-1]),"restored state changed")
                    log["rows"].append([step,now(),sha256(payload).hexdigest(),sha(state)])
                    if step<4:
                        train(model)
                        blob = snapshot(model)
                        status = ledger.commit(token,self.actor,step+1,blob)
                        at = now()
                        again = ledger.commit(token,self.actor,step+1,blob)
                        log["commits"].append([step+1,at,status,again])
                ledger.close(token,self.actor)
            log["after"] = desk.snapshot(SCOPE)
        self.prepared = self.cached = None
        log["end"] = now()
        return log


def get(ref):
    return ray.get(ref,timeout=40)


def ready(ref):
    return bool(ray.wait([ref],timeout=0)[0])


def window(case,arm,rules,key,main,extra,reference,blobs,root,desk):
    ledger = Ledger(desk)
    desk.configure(SCOPE,"v1")
    token = ledger.issue("previous",30_000*MS)
    for step,blob in enumerate(blobs,1):
        require(ledger.commit(token,"previous",step,blob)=="committed","missing prior step")
    writer = pending = None
    if "delay" in case:
        from control_wait import Writer
        writer = Writer(root,token,case["delay"])
    arrivals = case["due"]
    queue = Queue(len(arrivals),True,now,ready,main.infer.remote,extra.infer.remote)
    start = now()+10*MS
    marks = {}
    mode = pre = handoff = None
    shared = []
    available = True

    def submit(result):
        nonlocal handoff,available
        marks["released"],marks["interval"] = result
        available = False
        marks["drain"] = now()
        handoff = extra.transfer.remote(root,reference,mode)

    def pump():
        nonlocal available
        if pending is not None and handoff is None and pending.done():
            submit(pending.result())
        queue.pump()
        if handoff is not None and "returned" not in marks and ready(handoff):
            marks["returned"] = now()
            available = True
        if pre is not None and "screened" not in marks and ready(pre):
            marks["screened"] = now()
            if handoff is None and mode=="screen":
                available = True

    def wait_until(t):
        while True:
            pump()
            left = start+t-now()
            if left<=0:
                return
            sleep(min(left,350000)/1e9)

    # Release timers have their own events even in gaps without inference traffic.
    events = sorted([(offset,i) for i,offset in enumerate(arrivals)]+[(boundary("demand" if writer else arm,rules),-2),(case["cut"],-1)])
    for offset,i in events:
        wait_until(offset)
        if i==-2:
            mode = "demand" if writer else resolve(arm,rules,arrivals[:len(queue.admissions)])
            marks["decide"] = now()
            if mode not in ("demand","cached"):
                available = False
                pre = extra.screen.remote(mode,reference)
        elif i==-1:
            available = False
            marks["cut"] = now()
            if writer:
                if arm=="inline":
                    submit(writer.commit())
                else:
                    available = arm=="serve"
                    pending = writer.pool.submit(writer.commit)
                continue
            if case["manual"]:
                desk.change(SCOPE,"v2",mode="manual")
            else:
                stage(desk,"awaiting_transfer")
            ledger.close(token,"previous")
            marks["released"] = now()
            handoff = extra.transfer.remote(root,reference,mode)
        else:
            if available and i%2:
                while shared and ready(shared[0]):
                    shared.pop(0)
            route = bool(available and i%2 and len(shared)<3)
            queue.admit(i,route)
            if route:
                shared.append(queue.work[i][1])
    wait_until(SPAN)
    while queue.waiting():
        pump()
        sleep(.0003)
    if writer:
        if handoff is None:
            submit(pending.result(timeout=10))
        writer.close()
    result = get(handoff)
    screen = get(pre) if pre is not None else None
    pump()
    calls = [[sent]+row for (sent,_),row in zip(queue.work,get([x[1] for x in queue.work]))]
    done = now()
    steps = ledger.receipts()
    leases = ledger.db.execute("SELECT owner,epoch,closed FROM leases ORDER BY rowid").fetchall()
    meter = [dict(epoch=e,line=asdict(Line("step-"+str(i),*SCOPE,key,i,who,1))) for i,who,e,_ in steps]
    meter.append(meter[-1])
    balance = [match_epochs(steps,leases,key,meter[:k]) for k in (len(steps)-1,len(steps),len(meter))]
    return dict(arm=arm,key=key,mode=mode,start=start,done=done,marks=marks,screen=screen,
                service=result,steps=steps,leases=leases,meter=meter,balance=balance,calls=calls,admissions=queue.admissions)


def run(site,commit,trial):
    rotate = os.environ.get("REUSE")=="rotate"
    stall = os.environ.get("CONTROL_WAIT")=="1"
    if stall:
        from control_wait import schedules,WAYS,DELAYS
        arms,rules = WAYS,{}
        seal = dict(arms=WAYS,delays=DELAYS)
    elif os.environ.get("REUSE")=="1" or rotate:
        from capacity_cache import CACHE_ARMS,TTL
        arms,rules = CACHE_ARMS,{}
        seal = dict(arms=arms,ttl=TTL)
        if rotate:
            seal["rotation"] = 6
    elif site=="return":
        from capacity_revert import decisions,activate
        seal = decisions()
        arms,rules = ["demand"],{}
    else:
        seal = json.loads(Path("capacity-seal.json").read_bytes())
        arms,rules = seal["arms"],seal["rules"]
    seed = secrets.randbits(48)
    model = initial()
    baseline,blobs = [],[]
    for step in range(1,5):
        train(model)
        baseline.append(observation(model))
        if step<=2:
            blobs.append(snapshot(model))
    main,extra = Service.remote(),Service.remote()
    workers = get([main.info.remote(),extra.info.remote()])
    report = dict(proposals=sha(seal),commit=commit,trial=trial,seed=seed,site=site,workers=workers,
                  prior=[sha256(b).hexdigest() for b in blobs],
                  host=dict(identity(),baseline=baseline),runtime=ray.__version__,
                  free=ray.available_resources().get("CPU",0),cpu=Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
                  cases=[],release=False)
    if site=="return":
        report["withdrawals"] = []
    plan = schedules(seed,site) if stall else design(seed,site,arms,rotate)
    for j,case in enumerate(plan):
        series = []
        for arm in case["order"]:
            key = f"{trial}/{site}/{j}/{arm}"
            with TemporaryDirectory() as folder,closing(Desk(folder)) as desk:
                selected = arm
                if site=="return":
                    selected,receipt = activate(folder,key,j,seal)
                    report["withdrawals"].append(receipt)
                series.append(window(case,selected,rules,key,main,extra,baseline,blobs,folder,desk))
            print(key,case["load"],len(series[-1]["calls"]),series[-1]["balance"],flush=True)
        report["cases"].append(dict(input=sha(case),series=series))
    return report


if __name__=="__main__":
    ray.init(num_cpus=2,include_dashboard=False,object_store_memory=128*1024**2)
    try:
        report = run(os.environ["SITE"],os.environ["GITHUB_SHA"],os.environ["TRIAL"])
        Path("/tmp/result.json").write_text(json.dumps(report,separators=(",",":")))
    finally:
        ray.shutdown()
