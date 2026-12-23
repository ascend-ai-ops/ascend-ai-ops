"""Same-host mirrored capacity calibration with a fixed CPU and memory limit."""
import json
import os
from pathlib import Path
import secrets

from cut_review import boot
from quota_cadence_draw import execute

LABELS = "ABCD"


def layout(label):
    if label not in tuple(LABELS):
        raise ValueError("assignment")
    first = ["training-only","free"]
    if label in ("B","D"):
        first.reverse()
    return first+first[::-1]


if __name__=="__main__":
    label = os.environ["DRAW"]
    seed = secrets.randbits(52)
    data = dict(host=boot(),label=label,seed=seed,key=os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"],
                rev=os.environ["GITHUB_SHA"],ray=os.environ["RAY_REV"],trials=[])
    for i,mode in enumerate(layout(label)):
        trial = execute(i,10000,seed,"learning_trial.py",("-e","MODE="+mode))
        data["trials"].append(trial)
        Path("learning-"+label+".json").write_text(json.dumps(data,separators=(",",":")))
        print(label,i,mode,flush=True)
