"""Four-cell CPU matrix with a simultaneous on-policy learner."""
import gc
import io
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from clock_trial import trainer,until
from cpu_sequence import SequencePolicy,prompts,target,fingerprint
from matrix_review import ORDER,admission,arrivals
from matrix_guard import inspect

clock=time.monotonic_ns


class Greedy(nn.Module):
    def __init__(self):
        super().__init__()
        policy=SequencePolicy()
        policy.supervised()
        self.decoder=policy.model

    def forward(self,x):
        a=self.decoder(x)[:,-1].argmax(-1,keepdim=True)
        b=self.decoder(torch.cat((x,a),1))[:,-1].argmax(-1,keepdim=True)
        return torch.cat((a,b),1)


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(1729)
        self.embed=nn.Embedding(17,16)
        self.net=nn.Sequential(nn.Flatten(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,8))
        opt=torch.optim.Adam(self.parameters(),lr=.01)
        rows=prompts(False)
        for _ in range(80):
            loss=nn.functional.cross_entropy(self.logits(rows).reshape(-1,4),target(rows).flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()

    def logits(self,x):
        return self.net(self.embed(x)).reshape(-1,2,4)

    def forward(self,x):
        return self.logits(x).argmax(-1)


def build(model,rows,receipt=None):
    start=clock()
    model.eval()
    buf=io.BytesIO()
    torch.onnx.export(model,rows,buf,input_names=["requests"],opset_version=17,dynamo=False)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    session=ort.InferenceSession(buf.getvalue(),opts,providers=["CPUExecutionProvider"])
    if receipt is not None:
        receipt.update(export_ns=clock()-start,graph_bytes=len(buf.getvalue()),
                       graph=sha256(buf.getvalue()).hexdigest())
    return {"torch":lambda x:model(torch.from_numpy(x)).numpy(),
            "ort":lambda x:session.run(None,{"requests":x})[0]}


def run(order=ORDER,items=None,adapter=None,dispatcher=None,thread_clock=False,decoder_pair=False,meter=None,
        training_probe=None,decoder_variant=None,barrier=None):
    if dispatcher is not None and (adapter is not None or items is None):
        raise ValueError("dispatch experiment requires direct, identified predictions")
    gate=admission()
    if gate["stable"]["mode"]!="experiment" or gate["changing"]["mode"]!="schedule":
        raise ValueError("pool admission")
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    models={"decoder":Greedy()}
    compile_info={}
    if decoder_pair:
        from cpu_last_query import LastQuery
        name=decoder_variant or "last"
        choices={"last":LastQuery}
        if name=="table":
            from cpu_attention_table import AttentionTable
            choices["table"]=AttentionTable
        base=models["decoder"].decoder.eval()
        start=clock()
        models[name]=choices[name](base).eval()
        if decoder_variant:
            elapsed=clock()-start
            source=fingerprint(base)
            if getattr(models[name],"source",source)!=source:
                raise ValueError("different model snapshot")
            compile_info.update(variant=name,prepare_ns=elapsed,source=source,
                                buffers=sum(b.numel()*b.element_size() for b in models[name].buffers()))
    else:
        models["joint"]=Joint()
    rows=prompts(True)
    batches=[x.numpy() for x in rows.split(16)]
    engines={k:build(m,rows[:16],compile_info if k==decoder_variant else None) for k,m in models.items()}
    if decoder_pair:
        commands={}
        with torch.no_grad():
            for model,variants in engines.items():
                for runtime,fn in variants.items():
                    examples=torch.cat([prompts(False),rows])
                    commands[model+"/"+runtime]=[pair for x in examples.split(16) for pair in fn(x.numpy()).tolist()]
    ctx=mp.get_context("spawn")
    pipe,child=ctx.Pipe()
    proc=ctx.Process(target=trainer,args=(child,None,["mixed"]*len(order),training_probe))
    proc.start()
    child.close()
    runs=[]
    events=[]
    def watch(phase,info):
        events.append([clock(),phase,info["generation"]])
    gc.callbacks.append(watch)
    defer=os.environ["GC_MODE"]=="defer"
    compact=os.environ["GC_MODE"]=="buffer"
    timeline=arrivals() if items is None else [x[0] for x in items]
    if compact:
        samples=np.empty((len(order),len(timeline),16,2),dtype=np.int64)
        times=np.empty((len(order),len(timeline),3),dtype=np.int64)
    try:
        with torch.no_grad():
            for window,(name,engine) in enumerate(order):
                fn=engines[name][engine]
                for i in range(20):
                    fn(batches[i%2])
                if not pipe.poll(60):
                    raise TimeoutError("training setup")
                initial=pipe.recv()
                if training_probe is not None:
                    meter.worker_pid=proc.pid
                if defer:
                    gc.disable()
                start=clock()+100_000_000 if barrier is None else barrier(window)
                pipe.send((start,0))
                if adapter is not None:
                    fn=adapter(fn,items,start)
                records=[]
                work=[]
                ready = dispatcher(items) if dispatcher else None
                for i,due in enumerate(timeline):
                    index=i
                    if ready is not None:
                        until(start+ready.next_due())
                        index=ready.choose(clock()-start)
                        due=timeline[index]
                    else:
                        until(start+due)
                    if meter is not None:
                        meter.before(window,index,start)
                    begin=clock()
                    if thread_clock:
                        cpu=time.thread_time_ns()
                    out=fn(batches[i%2 if items is None else items[index][2]])
                    if thread_clock:
                        work.append(time.thread_time_ns()-cpu)
                    finish=clock()
                    if meter is not None:
                        meter.after(window,index,start)
                    if compact:
                        times[window,i]=(due,begin-start,finish-start)
                        samples[window,i]=out
                    else:
                        records.append([due,begin-start,finish-start,out.tolist()])
                if not pipe.poll(30):
                    raise TimeoutError("training")
                training=pipe.recv()
                if defer:
                    gc.enable()
                    gc.collect()
                pipe.send(True)
                runs.append(dict(model=name,engine=engine,initial=initial,training=training,
                                 start=start,checkpoint=fingerprint(models[name]),records=records))
                if ready is not None:
                    runs[-1]["dispatch"]=ready.trace
                if thread_clock:
                    runs[-1]["work_ns"]=work
        proc.join(15)
        if proc.exitcode!=0:
            raise RuntimeError("trainer failed")
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join()
    gc.callbacks.remove(watch)
    if compact:
        for n,r in enumerate(runs):
            r["records"]=[[*t,out] for t,out in zip(times[n].tolist(),samples[n].tolist())]
    return dict(**({"compile":compile_info} if compile_info else {}),**({"commands":commands} if decoder_pair else {}),gc_mode=os.environ["GC_MODE"],gc_events=events,commit=os.environ["GITHUB_SHA"],auto_promote=False,admission=gate,
                torch=torch.__version__,ort=ort.__version__,rows=rows.tolist(),
                quota=Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
                cpus=sorted(os.sched_getaffinity(0)),runs=runs)


if __name__=="__main__":
    data=run()
    Path("matrix.json").write_text(json.dumps(data))
    print("MATRIX",json.dumps(inspect(data,os.environ["GITHUB_SHA"])))
