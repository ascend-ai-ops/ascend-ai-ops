"""Transfer a timing heuristic to a second domain, with an explicit endpoint veto."""
from hashlib import sha256
import json
from pathlib import Path

from checkpoint_lab import accepts, evaluate, investigate
from fork_questions import study
from window_review import audit, ARCHIVE

ROOT = Path(__file__).with_name("examples")
FIELDS = ("permission","route_bound","capacity")
EARLY = ("reservation",)+FIELDS
LATE = ("reservation",)+tuple("late_"+k for k in FIELDS)


def freeze():
    raw = (ROOT/"fork-51300143809.json").read_bytes()
    if sha256(raw).hexdigest()!=ARCHIVE:
        raise ValueError("changed training record")
    fit = study(json.loads(raw)["receiver"]["events"][0])
    # The manually supplied analogy transfers timing only, not the meaning of a lease.
    initial = fit["baseline"]
    if fit["candidate"]!=[initial[0]]+["late_"+x for x in initial[1:]]:
        raise ValueError("no uniform late-observation heuristic")
    return EARLY,LATE


def classify(point,side,prefix):
    ports = point["inventory"]["client"]["ports"]
    values = [point["allowed"],side in ports,point["decision"]["streams"]>0]
    return {prefix+k:v for k,v in zip(FIELDS,values)}


def compare(report,early,late):
    served = {seq for srv in report["servers"].values() for seq,mark,_ in srv["trace"]
              if mark=="served"}
    rows = []
    for frame in report["frames"]:
        first,last = frame["first"],frame["last"]
        side = first["decision"]["route"]
        obs = dict(reservation=bool(side),**classify(first,side,""),**classify(last,side,"late_"))
        rows.append(dict(observations=obs,resumed=first["seq"] in served,expected=True))
    result = investigate(rows,late,early+late[1:])
    def wrong(fields):
        return [frame["case"] for frame,row in zip(report["frames"],rows)
                if accepts(row,fields)!=row["resumed"]]
    return dict(first=evaluate(rows,early),refreshed=evaluate(rows,late),first_cases=wrong(early),
                refreshed_cases=wrong(late),ambiguous=result["ambiguous_pairs"],
                unresolved=result["candidate"] is None,release=False)


def run():
    early,late = freeze()
    raw = (ROOT/"window-51307206293.json").read_bytes()
    if sha256(raw).hexdigest()!="cd484334c0bbf85ce6b4fc12e97ad9972754f64ba5c54b13f138bfa14848a259":
        raise ValueError("changed test record")
    report = json.loads(raw)
    audit(report,"60b0f15fe103bdefc52007a6dddf08696be2c099","51307206293")
    return compare(report,early,late)


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
