"""Shadow-only alarm admission study. Replay the measured contract before search."""
import json
from pathlib import Path
from checkpoint_lab import evaluate, investigate
from confluence_review import audit

BASE = "2079fda85487b7fb74d9389381a6dfb045027f7d"
PAIRED = "7af48b825688d1a38ab63a0a7b35167faf54c395"
FIELDS = ("can_interrupt_queue", "packet_budget")


def load(number,sha):
    path = Path(__file__).with_name("examples")/f"confluence-{number}.json"
    data = json.loads(path.read_bytes())
    audit(data,sha)
    return data


def records(rows):
    result = []
    for row in rows:
        for event in row["events"]:
            link = event["link"]
            busy = link["bytes"] > 0
            # Features use the policy, planned first packet and the supplied
            # service estimate. Observed completion is reserved for labeling.
            first = link["packets"][0][1] if busy else 0
            rate = event.get("service_ns",36_000_000)
            fields = dict(can_interrupt_queue=not busy or row["mode"]!="fifo",
                          packet_budget=first*rate<=100_000_000*16384)
            delay = link["response"][-1]-link["arrival"]
            result.append(dict(observations=fields,expected=True,resumed=delay<=250_000_000))
    return result


def study():
    baseline = records(load(51279660144,BASE)["trials"])
    paired = load(51280498543,PAIRED)["trials"]
    discovery = records(paired[:2])
    first = investigate(baseline,(),FIELDS)
    if not first["candidate"]:
        raise ValueError("baseline inconclusive")
    fit = baseline + discovery
    updated = investigate(fit,first["candidate"],FIELDS)
    for proposal in (first,updated):
        for prompt in proposal["challenge"]:
            prompt["anchor"]="both_alarms_within_250ms"
    # This is a retrospective split, not an independently blinded test.
    held = records(paired[2:])
    return dict(first=first,updated=updated,holdout_pairs=len(held),
                before=evaluate(held,first["candidate"]),
                after=evaluate(held,updated["candidate"]) if updated["candidate"] else None,
                release=False)


if __name__=="__main__":
    print(json.dumps(study(),indent=2))
