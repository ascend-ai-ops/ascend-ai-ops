"""Run each placement twice and reverse the ordering for the second pass."""
import json
import os
from pathlib import Path
import secrets

from cpu_sharing import design
from cut_review import boot
from quota_cadence_draw import execute


if __name__=="__main__":
    label,seed = os.environ["DRAW"],secrets.randbits(52)
    record = dict(host=boot(),label=label,seed=seed,key=os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"],
                  rev=os.environ["GITHUB_SHA"],ray=os.environ["RAY_REV"],trials=[])
    for i,mode in enumerate(design(label)):
        record["trials"].append(execute(i,10000,seed,"cpu_sharing.py",("-e","DRAW")))
        Path("sharing-"+label+".json").write_text(json.dumps(record,separators=(",",":")))
        print(label,i,mode,flush=True)
