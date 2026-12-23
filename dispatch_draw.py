"""Fresh paired load after selection. Each run has one fresh container and a fixed timeout."""
import json
import os
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
import time

from alarm_review import require
from command_job import docker
from cut_review import boot,fingerprint
from holdout import design


def execute(group,seed,policy):
    name = "dispatch-"+group["case"]
    with TemporaryDirectory() as tmp:
        try:
            begin = time.monotonic_ns()
            docker("run","--name",name,"--network","none","--memory=4g","--memory-swap=4g",
                   "--cpu-period=10000","--cpu-quota="+str(group["quota"]),
                   "-e","GITHUB_SHA","-e","GC_MODE=buffer","-e","SEED="+str(seed),
                   "-e","POLICY="+policy,"-e","CASE="+group["case"],
                   "-e","CELLS="+json.dumps(group["cells"]),"dispatch","python","-B","dispatch_runner.py")
            for filename in ("dispatch.json","peak.txt"):
                dest = Path(tmp)/filename
                docker("cp",name+":/lab/"+filename,str(dest))
                with dest.open("rb") as f:
                    os.fsync(f.fileno())
            stop = time.monotonic_ns()
            return dict(begin=begin,stop=stop,peak=int((Path(tmp)/"peak.txt").read_text()),
                        receipt=json.loads((Path(tmp)/"dispatch.json").read_bytes()))
        finally:
            docker("rm","-f",name)


if __name__=="__main__":
    seal = json.loads(Path("selection.json").read_bytes())
    rev,key = os.environ["GITHUB_SHA"],os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"]
    require(seal["rev"]==rev and seal["run"]==key and fingerprint(seal)==os.environ["PIN"],
            "unsealed choice")
    seed = secrets.randbits(52)
    label = os.environ["DRAW"]
    data = dict(draw=label,rev=rev,key=key,boot=boot(),seed=seed,selection=fingerprint(seal),trials=[])
    for group in design(seed):
        for arm in group["order"]:
            policy = "fifo" if arm=="S0" else seal["proposals"][arm]["selection"]
            trial = execute(group,seed,policy)
            data["trials"].append(dict(arm=arm,**trial))
            Path("draw-"+label+".json").write_text(json.dumps(data,separators=(",",":")))
            print(group["case"],arm,policy,(trial["stop"]-trial["begin"])/1e9,flush=True)
