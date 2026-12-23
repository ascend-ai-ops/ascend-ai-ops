"""Freeze the choices in CI before fresh runners draw their independent seeds."""
import json
from pathlib import Path
import sys

from factor_archive import development, ORIGIN
from factor_methods import propose,review
from factor_protocol import seal
from factor_review import compare as audit
from slot_protocol import sha
from slot_review import need


def freeze(trial):
    _,a,b,report = development()
    source = dict(run=ORIGIN[0],revision=ORIGIN[1],digest=ORIGIN[2],seeds=[a["seed"],b["seed"]])
    return propose(report,source,trial)


def compare(a,b,envelope,commit,run):
    trial = seal(commit,run)
    plan = freeze(trial)
    need(sha(plan)==sha(envelope["plan"]),"proposal drift")
    need(len(set(plan["source"]["seeds"]+[a["seed"],b["seed"]]))==4,"reused draw")
    report = audit(a,b,envelope,commit,run,plan=plan)
    report["independent"] = review(report,plan)
    return report


if __name__=="__main__":
    def read(name):
        return json.loads(Path("slot-"+name+".json").read_bytes())
    fixed = read("seal")
    if len(sys.argv)==1:
        fixed["plan"] = freeze(fixed)
        Path("slot-seal.json").write_text(json.dumps(fixed,sort_keys=True)+"\n")
        print(json.dumps(fixed["plan"],indent=2))
    else:
        print(json.dumps(compare(read("a"),read("b"),fixed,*sys.argv[1:]),indent=2))
