"""Explain the synthetic training bill after independent order and checkpoint review."""
from alarm_review import require
from lease_bill import match_epochs


def statement(order, steps, leases, run):
    """Keep arrival order for explanation. The lease ledger decides admissibility."""
    meter = order["meter"]
    status = match_epochs(steps, leases, run, meter)
    require(status == "matched", "unsettled training ledger")
    # order_review.check_business verified each recorded prefix against match_epochs.
    outcomes = order["outcomes"]
    require(len(outcomes) == len(meter) - len(steps) + 1 and outcomes[-1] == status,
            "incomplete training statement")
    events, history = {}, []
    net = 0
    for count, row in enumerate(meter, 1):
        line = row["line"]
        event = line["event"]
        # match_epochs checked the complete line AND epoch on every replay.
        delta = 0 if event in events else line["units"]
        events[event] = row
        net += delta
        if count >= len(steps):
            history.append(dict(received_lines=count, last_event=event, last_event_units=delta,
                                net_units=net, status=outcomes[count-len(steps)]))
    return events, history


def committed_charges(data, events, original):
    steps = data["steps"]
    active = {(row["line"]["step"], row["line"]["owner"], row["epoch"]): event
              for event, row in events.items() if row["line"]["units"] == 1 and event != original}
    committed = data["state_audit"]["committed"]
    require(len(active) == len(steps) == len(committed), "missing training charge or checkpoint")
    charges = {}
    for (step, owner, epoch, digest), receipt in zip(steps, committed):
        event = active.get((step, owner, epoch))
        require(event and step not in charges and (receipt["step"], receipt["digest"]) == (step, digest),
                "charge without unique committed checkpoint")
        charges[step] = dict(step=step, owner=owner, epoch=epoch, checkpoint_sha256=digest,
                             event=event, units=events[event]["line"]["units"])

    return charges


def review(data, report):
    """Join this drill's single reversed attempt to the replacement's durable receipt."""
    order, stop = data["order"], data["inflight"]
    run = report["run"]
    tenant, project = stop["scope"]
    require(order["run"] == stop["run"] == run and report["order"] == project
            and (tenant, project) == (order["contract"]["tenant"], order["contract"]["number"]),
            "wrong training order")
    events, history = statement(order, data["steps"], data["leases"], run)
    reversal, = [row["line"] for row in events.values() if row["line"]["reverses"]]
    original = reversal["reverses"]
    denied = events[original]
    charges = committed_charges(data, events, original)
    final = history[-1]
    require(len(charges) == final["net_units"] == report["billed_steps"]
            and final["status"] == report["synthetic_bill"], "training bill differs from delivery")

    attempt, reader = stop["attempt"], stop["reader"]
    step = attempt["step"]
    prior, replacement = charges[step-1], charges[step]
    restore, = [row for row in data["canary"] if row["step"] == step]
    # Equal payloads cannot confer the replacement's write authority on the old lease.
    require(attempt["status"] == "denied" and denied["line"]["step"] == step
            and denied["line"]["owner"] == attempt["owner"] == reader["owner"] == prior["owner"]
            and denied["epoch"] == prior["epoch"] < replacement["epoch"]
            and reader["row"] == [prior["step"], prior["checkpoint_sha256"]]
            and restore["source"] == prior["checkpoint_sha256"] and restore["owner"] == replacement["owner"]
            and restore["chosen"] == replacement["checkpoint_sha256"] == attempt["digest"]
            and stop["intake"]["durable"] < attempt["start"] < attempt["finish"]
            < stop["projection"]["durable"] < restore["committed_at"],
            "reversal does not explain the interrupted training write")
    adjustment = dict(step=step, original_event=original, owner=attempt["owner"], epoch=denied["epoch"],
                      write_status=attempt["status"], attempted_sha256=attempt["digest"],
                      source_step=prior["step"], reversal_event=reversal["event"],
                      original_net_units=denied["line"]["units"] + reversal["units"],
                      replacement_event=replacement["event"], replacement_committed_at_ns=restore["committed_at"])
    return dict(run=run, tenant=tenant, project=project, status=final["status"], net_units=final["net_units"],
                distinct_events=len(events), history=history, adjustment=adjustment, charges=list(charges.values()))
