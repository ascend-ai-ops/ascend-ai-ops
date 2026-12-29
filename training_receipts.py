"""Explain the synthetic training bill after independent order and checkpoint review."""
from collections import Counter

from alarm_review import require, same
from inference_receipt import digest
from lease_bill import match_epochs
from order_compat import FEEDBACK_SOURCES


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


def harness_result(record, step, before, after):
    """Rebuild the pinned training split and table operations without loading a model."""
    version, model, prompts, commands = record["batch"]
    harness, revision, checkpoint, events = record["trace"]
    status, counts, reward, error = record["update"]
    require(same([version, model, revision, checkpoint, record["output_version"], record["output_model"]],
                 [step, before, step, before, step+1, after])
            and harness == "table-harness/v1" and status == "updated"
            and type(error) is float and 0 <= error <= 1e-5, "wrong policy or harness update")
    rows = [[a, b+4, c+8, 16] for a in range(4) for b in range(4) for c in range(8) if (a+b+c)%4] * 4
    require(same(prompts, rows) and len(commands) == len(events) == len(rows), "incomplete training split")
    calls, total = Counter(), 0
    for index, (row, command, event) in enumerate(zip(rows, commands, events)):
        op, column = command
        require(all(type(x) is int and 0 <= x < 4 for x in command), "unknown table command")
        first = 100*(row[2]-8) + 10*column + 1
        values = (first, first+2, first+6)
        result = (sum(values), min(values), max(values), max(values)-min(values))[op]
        require(same(event, [index, op, column, result]), "wrong training tool return")
        calls[("sum", "min", "max", "span")[op]] += 1
        total += int(op == row[0] and column+4 == row[1])
    require(same([counts, reward], [dict(calls), total]), "tool count or training reward mismatch")
    return dict(samples=len(rows), tools=dict(calls), reward_sum=total, reported_logp_error=error)


def feedback_totals(rows):
    calls = Counter()
    for row in rows:
        calls.update(row["tools"])
    return dict(updates=len(rows), samples=sum(r["samples"] for r in rows),
                tool_calls=sum(calls.values()), tools=dict(calls), reward_sum=sum(r["reward_sum"] for r in rows),
                update_cpu_ns=sum(r["cpu_ns"] for r in rows))


def review_feedback(data, report, training):
    """Join actual attempts only after independent checkpoint, lease and meter reconciliation."""
    log = data["state_audit"]
    receipts = data.get("training_feedback")
    require(log["machine"]["source"] == FEEDBACK_SOURCES and type(receipts) is list
            and same([r["step"] for r in receipts], [1, 2, 3, 4]), "missing committed training feedback")
    for receipt in receipts:
        require(receipt["sha256"] == digest(receipt["feedback"]), "changed training feedback")
    old = data["inflight"]["attempt"]
    direct, rollback = data["canary"]
    adjustment = training["adjustment"]
    require("feedback" in old and "comparison_feedback" in direct and "comparison_feedback" not in rollback
            and old["status"] == "denied" and adjustment["original_net_units"] == 0
            and direct["method"] == "direct" and rollback["method"] == "full",
            "missing denied attempt or recovery comparison")
    charges = training["charges"]
    models = [report["inference"]["model"]] + [c["state"]["reference"]["digest"] for c in log["committed"]]
    attempts = []

    def check(record, step, method, outcome, start, end):
        charge = charges[step-1]
        writer = adjustment if outcome == "denied" else charge
        binding = dict(scope=[training["tenant"], training["project"], training["run"]],
                       revision=report["revision"], owner=writer["owner"], epoch=writer["epoch"], step=step,
                       source_sha256=charges[step-2]["checkpoint_sha256"] if step > 1 else None)
        require(same(record["binding"], binding) and record["method"] == method
                and record["checkpoint_sha256"] == charge["checkpoint_sha256"]
                and all(type(record[k]) is int for k in ("begin_ns", "end_ns", "cpu_ns"))
                and start < record["begin_ns"] < record["end_ns"] < end and record["cpu_ns"] > 0,
                "unbound training attempt")
        result = harness_result(record, step, models[step-1], models[step])
        # Tool calls describe the work of this attempt. Only a committed step earns a billing unit.
        calls = sum(result["tools"].values())
        require(calls == result["samples"], "unaccounted training tool call")
        item = dict(**binding, method=method, outcome=outcome, feedback_sha256=digest(record),
                    checkpoint_sha256=record["checkpoint_sha256"], cpu_ns=record["cpu_ns"],
                    input_model=models[step-1], output_model=models[step],
                    tool_calls=calls, net_billed_steps=charge["units"] if outcome == "committed" else 0,
                    credited_event=charge["event"] if outcome == "committed" else None, **result)
        if outcome == "denied":
            item.update(reversed_event=adjustment["original_event"], reversal_event=adjustment["reversal_event"])
        attempts.append(item)
        return record["end_ns"]

    first, second, third, fourth = [r["feedback"] for r in receipts]
    alarm = data["alarms"][0]
    finished = check(first, 1, "full", "committed", data["order"]["events"][0]["at"], alarm[2])
    check(second, 2, "full", "committed", finished, alarm[2])
    check(old["feedback"], 3, "full", "denied", alarm[5], data["states"][1]["at"])
    check(direct["comparison_feedback"], 3, "full", "comparison_only", direct["begin"], direct["compared_at"])
    check(third, 3, "direct", "committed", direct["compared_at"], direct["ready"])
    check(fourth, 4, "full", "committed", rollback["begin"], rollback["compared_at"])
    effective = [r for r in attempts if r["credited_event"] is not None]
    require(len(effective) == training["net_units"] == report["billed_steps"]
            and sum(r["net_billed_steps"] for r in attempts) == training["net_units"]
            and [r["credited_event"] for r in effective] == [c["event"] for c in charges],
            "training feedback differs from settlement")
    summary = dict(scope="synthetic_cpu_table", harness="table-harness/v1",
                   cpu_scope="worker_process_sample_through_update", logp_check="worker_report_only",
                   attempted=feedback_totals(attempts), effective=feedback_totals(effective),
                   credited_events=[r["credited_event"] for r in effective],
                   model_improvement="unverified", recursive_gain="unverified", release=False)
    return dict(summary=summary, attempts=attempts)
