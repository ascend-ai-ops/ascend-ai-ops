"""Ray workers keep both CPU backends warm. Only checked paths see service work."""
from hashlib import sha256
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import secrets

import numpy as np
import onnxruntime as ort
import ray
import torch

from cpu_sequence import fingerprint
from engine_path import AT,MODELS,after_probe,expected,schedule,versions
from matrix_trial import Greedy,Joint
from slot_live import WorkerCore,clock,get,window
from slot_protocol import sha


def digest(values):
    if values.shape!=(64,2) or values.dtype!=np.int64 or np.any((values<0)|(values>3)):
        raise ValueError("invalid command")
    return sha256(values.astype(np.uint8).tobytes()).hexdigest()


def compile_ort(model,rows):
    buf = io.BytesIO()
    torch.onnx.export(model,rows,buf,input_names=["requests"],opset_version=17,dynamo=False)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(buf.getvalue(),opts,providers=["CPUExecutionProvider"])
    if session.get_providers()!=["CPUExecutionProvider"]:
        raise ValueError("unexpected provider")
    return session,sha256(buf.getvalue()).hexdigest()


class ServiceCore(WorkerCore):
    def __init__(self,role):
        super().__init__(role)
        torch.backends.mha.set_fastpath_enabled(False)
        self.models = {}
        self.sessions = {}
        self.manifest = {}
        begin = clock()
        for name,ctor in zip(MODELS,(Greedy,Joint)):
            model = ctor().eval()
            self.models[name] = model
            info = self.manifest[name] = dict(weights=fingerprint(model),graphs={})
            for width in (64,128):
                sample = self.rows.repeat(width//64,1)
                runtime,key = compile_ort(model,sample)
                self.sessions[name,width] = runtime
                info["graphs"][str(width)] = key
                for engine in ("torch","ort"):
                    values = self.predict(name+"-"+engine,sample)
                    for chunk in np.split(values,width//64):
                        if digest(chunk)!=expected(0):
                            raise ValueError("preflight")
        self.setup = clock()-begin
        self.model = True if role=="online" else None
        self.generation = 0

    def catalog(self):
        return dict(pid=os.getpid(),versions=self.manifest,setup_ns=self.setup,
                    ort=ort.__version__,width=list(self.rows.shape))

    @torch.no_grad()
    def predict(self,key,rows):
        model,engine = key.split("-")
        if engine=="torch":
            return self.models[model](rows).numpy()
        if engine!="ort":
            raise ValueError("unsupported runtime")
        return self.sessions[model,len(rows)].run(None,{"requests":rows.numpy()})[0]

    def begin_window(self,generation,path):
        if generation!=self.generation+1 or (self.role=="shared" and self.model is not None):
            raise ValueError("unclosed path")
        self.generation = generation
        self.epochs = versions(path)
        self.last_epoch = -1
        return clock()

    def open(self,serial):
        begin = clock()
        if self.role!="shared" or self.model is not None:
            raise ValueError("already leased")
        self.model,self.serial = True,serial
        return [serial,begin,clock(),sha(self.manifest)]

    def probe(self,generation,phase):
        if generation!=self.generation or self.role!="online":
            raise ValueError("probe generation")
        start = clock()
        values = self.predict(self.epochs[1],self.rows).copy()
        if phase==1:
            values[0,0] = (values[0,0]+1)%4
        checksum = digest(values)
        return [start,clock(),checksum]

    def serve(self,generation,epoch,ids):
        start = clock()
        if generation!=self.generation or epoch<self.last_epoch or self.model is None:
            raise ValueError("revoked path or capacity")
        self.last_epoch = epoch
        key = self.epochs[epoch]
        parts = [self.rows.roll(i%32,0) for i in ids]
        rows = parts[0] if len(parts)==1 else torch.cat(parts)
        result = self.predict(key,rows)
        answers = []
        for j,x in enumerate(np.split(result,len(parts))):
            want = parts[j][:,:2].numpy()-np.array([0,4])
            correct = int(np.all(x==want,axis=1).sum())
            answers.append([correct,ids[j],generation,epoch,key,digest(x)])
        end = clock()
        return [[self.serial,start,end]+v for v in answers]

    def infer(self,generation,epoch,i):
        return self.serve(generation,epoch,(i,))[0]

    @ray.method(num_returns=2)
    def merge(self,generation,epoch,i,j):
        return self.serve(generation,epoch,(i,j))


Service = ray.remote(num_cpus=1,max_restarts=0,max_task_retries=0)(ServiceCore)


class Router:
    def __init__(self,online,shared,generation,path,authority=None,timer=False,pool=None):
        self.pool,self.pending = pool,None
        self.timer = timer
        self.authority = authority
        self.online,self.shared = online,shared
        self.generation = generation
        self.epoch = 0
        self.changes = []
        self.thresholds = AT if len(versions(path))==3 else ()
        self.ready = get([worker.begin_window.remote(generation,path) for worker in (online,shared)])

    def tick(self,i,offset):
        if self.pending is not None:
            future,prefix,checksum = self.pending
            if not future.done():
                return
            self.epoch = future.result()
            self.changes.append([*prefix,clock(),checksum])
            self.pending = None
        phase = self.epoch
        if phase>=len(self.thresholds) or offset<self.thresholds[phase]:
            return
        sent = clock()
        start,done,result = get(self.online.probe.remote(self.generation,phase))
        if self.pool is not None and phase==0:
            task = self.pool.submit(self.authority.decide,phase,result)
            self.pending = (task,[i,sent,start,done],result)
            return
        self.epoch = (self.authority.decide(phase,result) if self.authority else after_probe(phase,result))
        if self.epoch==phase:
            self.thresholds = ()
        self.changes.append([i,sent,start,done,clock(),result])

    def single(self,i):
        return self.online.infer.remote(self.generation,self.epoch,i)

    def replica(self,i):
        return self.shared.infer.remote(self.generation,self.epoch,i)

    def pair(self,i,j):
        return self.online.merge.remote(self.generation,self.epoch,i,j)


def experiment(fixed,sample):
    seed = secrets.randbits(48)
    online,shared = Service.remote("online"),Service.remote("shared")
    workers = get([a.identity.remote() for a in (online,shared)])
    catalogs = get([a.catalog.remote() for a in (online,shared)])
    remaining = ray.available_resources().get("CPU",0)
    generation = 0
    rows = []
    recovery = "authority" in fixed
    scenarios = schedule
    if recovery:
        from engine_authority import Authority
        from engine_restart import restart_schedule,scope
        scenarios = restart_schedule
        if "quiet_ns" in fixed:
            from engine_idle import idle_schedule
            scenarios = idle_schedule
    for case in scenarios(seed,sample):
        trials = []
        for label in case["order"]:
            generation += 1
            path,_,suffix = label.partition("@")
            fault,_,trigger = suffix.partition("@")
            context = nullcontext()
            if recovery and fault!="direct":
                context = Authority(scope(fixed,sample,seed,generation,label),fault,fixed.get("approval_ms",0))
            pool_context = ThreadPoolExecutor(max_workers=1) if trigger.startswith("serve@") else nullcontext()
            with context as authority,pool_context as pool:
                router = Router(online,shared,generation,path,authority,trigger.endswith("timer"),pool)
                row = window(case,"reserve",online,shared,True,case["shape"]=="burst",True,router)
                if recovery:
                    row.update(treatment=label,journal=authority.snapshot() if authority else None)
            row.update(path=path,ready=router.ready,changes=router.changes,prioritize=case["shape"]=="burst")
            trials.append(row)
        rows.append(dict(input=sha(case),trials=trials))
    return dict(seal=sha(fixed),sample=sample,seed=seed,workers=workers,catalogs=catalogs,rows=rows,
                release=False,remaining=remaining,quota=Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
                runtime=[torch.__version__,ray.__version__])


if __name__=="__main__":
    ray.init(num_cpus=3,include_dashboard=False,object_store_memory=128*1024**2)
    try:
        result = experiment(json.loads(Path("/seal.json").read_bytes()),os.environ["SAMPLE"])
        Path("/tmp/result.json").write_text(json.dumps(result,separators=(",",":")))
    finally:
        ray.shutdown()
