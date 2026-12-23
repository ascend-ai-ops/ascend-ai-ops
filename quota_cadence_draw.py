"""Fresh containers at constant quota, same hardware assignment, interleaved trials."""
import json
import os
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
import time

from command_job import docker
from cut_review import boot
from quota_cadence import PERIODS


def execute(trial,period,seed,runner="quota_cadence.py",extra=()):
    name = f"period-{trial}"
    with TemporaryDirectory() as tmp:
        try:
            begin = time.monotonic_ns()
            docker("run","--name",name,"--network","none","--memory=4g","--memory-swap=4g",
                   "--cpu-period="+str(period),"--cpu-quota="+str(period),"-e","GITHUB_SHA",
                   *extra,"-e","GC_MODE=buffer","-e","TRIAL="+str(trial),"-e","SEED="+str(seed),
                   "-e","ROLLBACK="+Path("rollback.json").read_text(),"query","python","-B",runner)
            for f in ("trial.json","peak.txt"):
                docker("cp",name+":/lab/"+f,str(Path(tmp)/f))
            return dict(receipt=json.loads((Path(tmp)/"trial.json").read_bytes()),
                        peak=int((Path(tmp)/"peak.txt").read_text()),start=begin,stop=time.monotonic_ns())
        finally:
            docker("rm","-f",name)


if __name__=="__main__":
    label,seed = os.environ["DRAW"],secrets.randbits(52)
    record = dict(host=boot(),label=label,seed=seed,key=os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"],
                  rev=os.environ["GITHUB_SHA"],ray=os.environ["RAY_REV"],trials=[])
    for i,p in enumerate(PERIODS[label]):
        record["trials"].append(execute(i,p,seed))
        Path("cadence-"+label+".json").write_text(json.dumps(record,separators=(",",":")))
        print(label,i,p,flush=True)
