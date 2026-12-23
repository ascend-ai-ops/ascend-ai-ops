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


def challenge(data):
    """Hold back the emulator rate and completion time from every feature."""
    from collections import defaultdict
    audit(data,"2f045a9925c61a8c648c1c9fcb034fe17c7ef841")
    if data.get("design")!="rate-drift-v1":
        raise ValueError("incorrect challenge")
    features = study()["updated"]["candidate"]
    if not features:
        raise ValueError("inconclusive training evidence")
    groups = defaultdict(list)
    contrasts = defaultdict(dict)
    for row in data["trials"]:
        for frame,event in zip(row["frames"]["events"],row["events"]):
            link = event["link"]
            if link["bytes"]==0:
                continue
            first = link["packets"][0][1]
            # Only the announced estimate, planned quantum and configured
            # worst case are available. No case index or realized throughput.
            obs = dict(can_interrupt_queue=True,
                       packet_budget=first*event["estimate"]<=100_000_000*16384,
                       guaranteed_budget=first*400_000_000<=100_000_000*16384)
            target = link["response"][-1]-link["arrival"]<=250_000_000
            source = event["signal"]
            # Pair opposite outcomes within the same arm on usable features.
            # Absolute epoch numbers label phases in this fixture. Match on
            # source route and age, with the trace audit checking the epoch.
            if source["route"]==event["route"]:
                key = (row["arm"],event["route"],frame["time_ns"]-source["at_ns"],
                       source["ns_per_16k"],first,event["estimate"],link["bytes"])
                contrasts[key].setdefault(target,frame["case"])
            groups[row["mode"]].append(dict(observations=obs,expected=True,resumed=target))
    all_rows = sum(groups.values(),[])
    extension = features + ["guaranteed_budget"]
    finding = investigate(all_rows,features,extension)
    for question in finding["challenge"]:
        question["anchor"]="both_alarms_within_250ms"
    questions = []
    for (arm,route,age,reported,packet,estimate,size),outcomes in contrasts.items():
        if len(outcomes)==2:
            questions.append(dict(arm=arm,passed=outcomes[True],missed=outcomes[False],
                                  hold=dict(route=route,age_ns=age,reported_ns=reported,
                                            packet_bytes=packet,estimate_ns=estimate,total_bytes=size),
                                  vary="independently_measured_service_time",
                                  anchor="both_alarms_within_250ms",write=False))
    return dict(transfer_pairs=len(all_rows),questions=questions,by_policy={k:evaluate(rows,features)
                for k,rows in groups.items()},estimated=evaluate(all_rows,features),
                worst_case=evaluate(all_rows,extension),finding=finding,release=False)


if __name__=="__main__":
    drift = load(51281581514,"2f045a9925c61a8c648c1c9fcb034fe17c7ef841")
    print(json.dumps(dict(replay=study(),drift=challenge(drift)),indent=2))
