"""Join independently audited alarm receipts and training admission for the pinned outage."""
from alarm_review import require
from blackout_review import AGE, recovery
from inflight_evidence import split_time


def training_admission(order):
    interruption = order["interruption"]
    late = interruption["primary"]
    readings = order["readings"]
    before = [r for r in readings if r["at"] <= interruption["checked"]]
    # The delayed Grafana 'up' reply has no free vector or generation. Only
    # actual pool observations enter the same recovery rule used by the controller.
    require(late["values"] == [1] and late["end"] < interruption["checked"]
            and not recovery(before) and interruption["admitted_after_late"] is False,
            "late liveness admitted training")
    samples = readings[len(before):]
    decisions = order["admission"]
    require(len(samples) == len(decisions) and decisions[-1] and not any(decisions[:-1])
            and recovery(samples), "no uninterrupted recovery pair")
    frames = [dict(epoch=r["epoch"][0] if r["epoch"] else None, up=r["up"][0],
                   at_ns=r["at"], telemetry_ready=ready) for r, ready in zip(samples, decisions)]
    events = {e["name"]: e for e in order["order"]["events"]}
    restored, reviewed, rollback, resumed = (events[k] for k in
                                             ("telemetry_restored", "reviewed", "rollback", "resumed"))
    active = order["states"][-2]
    require(samples[-1]["at"] < order["admitted_ns"] < restored["at"] < order["inflight"]["reviewed"]
            < reviewed["at"] < rollback["at"] < active["at"] < resumed["at"] < order["canary"][0]["begin"]
            and restored["snapshot"][2] == reviewed["snapshot"][2] == "manual"
            and restored["results"][0] == reviewed["results"][0] == "denied"
            and rollback["snapshot"] == resumed["snapshot"] and resumed["snapshot"][2] == "auto"
            and active["owner"] == order["canary"][0]["owner"] and active["alive"] is True,
            "training resumed outside the reviewed handover")
    return dict(late_up_ns=late["end"], admitted_after_late=interruption["admitted_after_late"],
                observations=frames, telemetry_ready_ns=order["admitted_ns"],
                lease_at_recovery=restored["results"][0], stop_reviewed_ns=order["inflight"]["reviewed"],
                lease_after_review=reviewed["results"][0], auto_restored_ns=rollback["at"],
                trainer_active_ns=active["at"], resumed_ns=resumed["at"],
                owner=active["owner"], epoch=resumed["snapshot"][3])


def review(order, report, evidence):
    """Read the verified journal by phase and observation. The same alarm IDs recur."""
    log = order["dispatch"]
    contract = order["order"]["contract"]
    require(log["scope"] == [contract["tenant"], contract["number"], report["run"]]
            and evidence["method"] == "parallel", "wrong fallback dispatch scope")
    entries = {(phase, nonce): (state, receipt) for phase, nonce, state, receipt in log["entries"]}
    probes = {p["phase"]: p for p in order["probes"]}
    batches, denied = {}, {}
    for index, check in enumerate(order["primary_checks"]):
        if check["decision"] == "responding":
            continue
        phase = check["phase"]
        probe = probes[phase]
        alarm = order["alarms"][index]
        state, receipt = entries[phase, probe["nonce"]]
        trail = [e for e in log["events"] if e["phase"] == phase]
        finish, = [e for e in trail if e["op"] == "finish"]
        require(state == finish["outcome"] == "completed" and finish["nonce"] == probe["nonce"]
                and receipt == finish["receipt"] == dict(end=alarm[4], ids=alarm[6])
                and probe["pid"] == alarm[1] and probe["decision"] == "executed"
                and 0 <= probe["checked"]-probe["seen"] < AGE, "unbound fallback receipt")
        latency = evidence["alarm_ns"][index]
        duplicates = [e["op"] for e in trail if e["outcome"] == "duplicate"]
        batch = dict(primary=check["decision"], arrival_ns=alarm[5]-latency, received_ns=alarm[5],
                     arrival_source="inflight.arrival" if phase == "other_free" else "primary_checks.due",
                     latency_ns=latency, **split_time(order, evidence, index),
                     actor=probe["pid"], observed_batches=probe["count"],
                     probe_age_ns=probe["checked"]-probe["seen"], request_ids=receipt["ids"],
                     journal_writer=finish["pid"], rejected_duplicates=duplicates)
        for event in trail:
            if event["op"] == "lookup":
                require(event["nonce"] == probe["nonce"] and event["receipt"] == receipt
                        and event["pid"] != finish["pid"] and finish["at"] < event["at"] < alarm[5],
                        "replacement did not recover the original receipt")
                batch["lookup"] = dict(worker=event["pid"], gap_ns=event["at"]-finish["at"])
        batches[phase] = batch

    for phase, probe in probes.items():
        if probe["decision"] == "executed":
            continue
        state, receipt = entries[phase, probe["nonce"]]
        require(state == probe["decision"] and receipt is None, "denied probe produced a receipt")
        denied[phase] = dict(outcome=state, probe_age_ns=probe["checked"]-probe["seen"],
                             withdrawn=probe["revoked"])
    require(sum("lookup" in b for b in batches.values()) == evidence["recovered_receipts"]
            and len(denied) == evidence["denied"], "incomplete fallback handover")
    return dict(batches=batches, delivered_requests=sum(len(b["request_ids"]) for b in batches.values()),
                denied=denied, training=training_admission(order))
