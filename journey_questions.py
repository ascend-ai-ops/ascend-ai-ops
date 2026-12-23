"""Retrospective timing search. Neither probe labels nor the search can authorize settlement."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from checkpoint_lab import evaluate, investigate
from fork_review import audit as training
from journey_review import audit

ROOT = Path(__file__).with_name("examples")
BASE = ("score","next_model","next_version","next_adam","next_rng")
INPUTS = ("model","version","adam","rng")


def examples(report):
    results = []
    for record in report["journey"]["first_restore"]:
        control,client = record["random_probe"]
        features = {"score":record["reference"]==record["restored"]}
        features.update({"next_"+key:record["next_state"][key] for key in INPUTS})
        features.update({"load_"+key:record["fields"][key] for key in INPUTS})
        results.append(dict(observations=features,expected=True,resumed=control==client))
    return results


def search(rows):
    # Keep the output comparison and exactly one measurement per state component.
    for count in range(len(INPUTS)+1):
        for move in combinations(INPUTS,count):
            proposal = ["score"]+[("load_" if field in move else "next_")+field for field in INPUTS]
            if not any(evaluate(rows,proposal).values()):
                return tuple(proposal)
    return None


def study():
    raw = (ROOT/"journey-51312011017.json").read_bytes()
    if sha256(raw).hexdigest()!="ae4c22bddbe510b17d5c4eaa92867e1fd6bf3306d7e71be896a3037804b5d893":
        raise ValueError("calibration trace changed")
    first = json.loads(raw)
    # This original trace predates review IDs. Pin its bytes and use only as development data.
    training(first,"c4720c9d485e806dea456eda1aa58ef01f363821","51312011017")
    train = examples(first)
    gap = investigate(train,BASE,BASE)
    candidate = search(train)
    if gap["candidate"] is not None or candidate is None:
        raise ValueError("expected ambiguity")
    data = independent()
    held = examples(data)
    return dict(calibration_pairs=gap["ambiguous_pairs"],candidate=list(candidate),
                baseline=evaluate(held,BASE),changed=evaluate(held,candidate),
                cases=len(held),release=False)


def independent():
    raw = (ROOT/"journey-51312676969.json").read_bytes()
    if sha256(raw).hexdigest()!="348ab6b34a5c263d0e6474d0bb61095d04bcef5a3b1276bada615d9dfa547a79":
        raise ValueError("changed second order")
    second = json.loads(raw)
    audit(second,"1acf3f8fad78e2dfee89facb85892a1064a04d4e","51312676969")
    return second


if __name__=="__main__":
    print(json.dumps(study(),indent=2))
