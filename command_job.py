"""Draw arrivals after checkout. Each arm gets the same held stream and a new container."""
import json
import os
from pathlib import Path
import secrets
import subprocess
from tempfile import TemporaryDirectory
import time

from command_review import CONTROL,ROTATION
from cut_review import boot


def docker(*args,timeout=90):
    subprocess.run(["docker",*args],check=True,timeout=timeout)


def run():
    group = os.environ["GROUP"]
    seed = 2*secrets.randbits(51)+int(group=="A")
    trials = []
    sequence = CONTROL if os.environ.get("CONTROL_PAIR")=="1" else ROTATION
    for mode in sequence[group]:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            name = "trial-"+group.lower()+"-"+mode
            try:
                begin = time.monotonic_ns()
                docker("run","--name",name,"--network","none","--memory=4g","--memory-swap=4g",
                       "--cpu-period=10000","--cpu-quota=10000","-e","GITHUB_SHA","-e","GC_MODE=buffer",
                       "-e","CONTROL_PAIR","-e","RETRY_MODE="+mode,"-e","SEED="+str(seed),"commands","python","-B","command_runner.py")
                for path in ("results.json","peak.txt"):
                    docker("cp",name+":/lab/"+path,str(root/path))
                    with (root/path).open("rb") as stream:
                        os.fsync(stream.fileno())
                stop = time.monotonic_ns()
                data = json.loads((root/"results.json").read_bytes())
                trials.append(dict(begin=begin,stop=stop,receipt=data,peak=int((root/"peak.txt").read_text())))
            finally:
                docker("rm","-f",name)
    key = os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"]
    Path("commands-"+group+".json").write_text(json.dumps(dict(group=group,rev=os.environ["GITHUB_SHA"],
        boot=boot(),key=key,seed=seed,trials=trials),separators=(",",":")))


if __name__=="__main__":
    run()
