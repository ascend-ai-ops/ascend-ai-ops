"""Latin rotation across jobs, mirrored order within a single hardware assignment."""
import json
import os
from pathlib import Path
import secrets

from alarm_review import require
from cut_review import boot,fingerprint
from quota_cadence_draw import execute
from sharing_proposal import prior,verify

LABELS = "ABC"


def design(label,plan):
    first = ["free",*(plan["methods"][m]["selection"] for m in ("P0","P1"))]
    offset = LABELS.index(label)
    first = first[offset:]+first[:offset]
    return first+first[::-1]


if __name__=="__main__":
    label = os.environ["DRAW"]
    proposal = json.loads(Path("proposal.json").read_bytes())
    rev,key = os.environ["GITHUB_SHA"],os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"]
    require(fingerprint(proposal)==os.environ["PIN"],"changed precommit")
    verify(proposal,rev,key,prior())
    seed = secrets.randbits(52)
    record = dict(host=boot(),label=label,seed=seed,key=key,rev=rev,proposal=fingerprint(proposal),
                  ray=os.environ["RAY_REV"],trials=[])
    for i,mode in enumerate(design(label,proposal)):
        trial = execute(i,10000,seed,"sharing_trial.py",("-e","MODE="+mode))
        record["trials"].append(trial)
        Path("held-"+label+".json").write_text(json.dumps(record,separators=(",",":")))
        print(label,i,mode,flush=True)
