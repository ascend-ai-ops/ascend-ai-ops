"""Two Ray trainers, a separate publishing process, then a clean CPU verifier."""
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import torch

from file_trial import Catalog, exercise
from lease_worker import initial, train, restore, validate_loaded, loaded_fields


def load(data):
    return torch.load(BytesIO(data),map_location="cpu",weights_only=True)


def capture(policy):
    return dict(version=policy.version,model=policy.model.state_dict(),
                adam=policy.optimizer.state_dict(),rng=torch.get_rng_state())


class Trainer:
    def __init__(self,root):
        self.root = root

    def dispatch(self,grant,lookup):
        from restart_trial import LastUpdate
        if grant.owner != str(os.getpid()):
            raise PermissionError("wrong trainer")
        with closing(Catalog(self.root)) as c, c.pool.transaction():
            c.check(grant)
        if not hasattr(self,"updates"):
            self.updates = LastUpdate()
        return self.updates.handle(grant,lookup,self.produce)

    def warm(self):
        train(initial())
        return str(os.getpid())

    def produce(self,grant):
        if str(os.getpid())!=grant.owner:
            raise PermissionError("wrong trainer")
        with closing(Catalog(self.root)) as catalog:
            step,data = catalog.read(grant)
        policy = initial()
        if step:
            restore(policy,load(data),step)
            validate_loaded(policy,load(data))
        train(policy)
        buf = BytesIO()
        torch.save(capture(policy),buf)
        return step+1,buf.getvalue(),sha256(data).hexdigest() if data else None


def export(root,out,report):
    out.mkdir()
    with closing(Catalog(root)) as catalog:
        for step,name in catalog.db.execute("SELECT step,name FROM attempts WHERE status='live'"):
            shutil.copyfile(catalog.files/name,out/f"{step}.pt")
    (out/"trace.json").write_text(json.dumps(report))


def verify(out):
    """Use only the exported files and a fresh uninterrupted CPU reference."""
    report = json.loads((out/"trace.json").read_bytes())
    if set(p.name for p in out.iterdir()) != {"trace.json","1.pt","2.pt","3.pt"}:
        raise ValueError("unexpected export")
    proofs = []
    for step in range(1,4):
        data = (out/f"{step}.pt").read_bytes()
        if sha256(data).hexdigest()!=report["steps"][step-1][3]:
            raise ValueError("wrong export")
        baseline = initial()
        for _ in range(step):
            train(baseline)
        checkpoint = load(data)
        validate_loaded(baseline,checkpoint)
        reference = baseline.evaluate()
        train(baseline)
        expected = capture(baseline)
        resumed = initial()
        restore(resumed,checkpoint,step)
        fields = loaded_fields(resumed,load(data))
        restored = resumed.evaluate()
        train(resumed)
        future = loaded_fields(resumed,expected)
        if not all(fields.values()) or not all(future.values()) or reference!=restored:
            raise ValueError("non-reproducible state")
        proofs.append(dict(step=step,file=sha256(data).hexdigest(),size=len(data),fields=fields,
                           next_state=future,restored=restored,reference=reference))
    report["proofs"]=proofs
    return report


def run(experiment=exercise):
    import ray
    ray.init(num_cpus=2,include_dashboard=False,object_store_memory=128*1024**2)
    try:
        actor = ray.remote(num_cpus=1,max_restarts=0,max_task_retries=0)(Trainer)
        with TemporaryDirectory() as directory:
            workers = [actor.remote(directory) for _ in range(2)]
            owners = ray.get([worker.warm.remote() for worker in workers],timeout=90)
            def produce(index,grant,lookup=None):
                if lookup is not None:
                    return ray.get(workers[index].dispatch.remote(grant,lookup),timeout=30)
                return ray.get(workers[index].produce.remote(grant),timeout=30)
            report = experiment(directory,os.environ["GITHUB_RUN_ID"],os.environ["GITHUB_SHA"],
                              owners,produce)
            export(directory,Path("export"),report)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    if sys.argv[1:]==["verify"]:
        print(json.dumps(verify(Path("/export"))))
    elif sys.argv[1:]==["run"]:
        run()
    else:
        raise SystemExit("use run or verify")
