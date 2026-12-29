"""Delivery metrics for the paired ledger trials and the independently verified order archive."""
from collections import Counter
import json
from math import isfinite
import sys
from delivery_pressure import ARMS,SITES,pressure_schedule
from pathlib import Path

from delivery_protocol import MODES,schedule
from slot_protocol import MS
from slot_review import need

FIELDS = ("offered","timely","priority_missed","source","recovered","billed","discarded","standby","late_training")


CONFIRMED_FIELDS = FIELDS+("diverted","posted_timely","confirmed")


def metrics(source,target,review):
    extended = "manifests" in source
    rows = list((pressure_schedule if extended else schedule)(source["seed"]))
    def label(case):
        return case["site"]+"/"+case["mode"] if extended else case["mode"]
    modes = [s+"/"+m for s in SITES for m in ARMS] if extended else MODES
    fields = CONFIRMED_FIELDS if extended else FIELDS
    groups = {m:Counter({k:0 for k in fields}) for m in modes}
    for gen,(case,row) in enumerate(zip(rows,source["records"]),1):
        out = groups[label(case)]
        out["late_training"] += int(row["training"]["start"]-row["begin"]-case["train"]>75*MS)
        for event in row["events"]:
            out["offered"] += 1
            if event["state"]=="discard":
                out["discarded"] += 1
            accepted = event["state"]=="accept"
            i = event["index"]
            if extended:
                out["diverted"] += int(event.get("lane")=="priority")
                if accepted:
                    out["confirmed"] += int(event["finished"]<=event["accounted"]<=event["released"])
                    out["posted_timely"] += int(event["accounted"]-row["begin"]-10*i*MS<=25*MS)
            if accepted:
                elapsed = event["finished"]-row["begin"]-10*i*MS
                out["timely"] += int(elapsed<=25*MS)
                out["standby"] += int(event["epoch"]==3)
            out["priority_missed"] += int(i%16==0 and (not accepted or elapsed>100*MS))
    for name,host in (("source",source),("recovered",target)):
        for key,_,_ in host["accepted"]:
            gen = int(key.split("/")[0])
            item = groups[label(rows[gen-1])]
            item[name] += 1
            item["billed"] += 1
    for mode,row in groups.items():
        if extended:
            site,arm = mode.split("/")
            stats = review["reviews"][site]["results"][arm]
            need(row["confirmed"]==row["source"] and row["diverted"]==stats["diverted"]
                 and row["posted_timely"]==row["source"]-stats["posted_late"],"confirmation mismatch")
        else:
            stats = review["modes"][mode]
        need(row["offered"]==stats["offered"]==row["billed"] and
             row["source"]==stats["accept"] and row["recovered"]==stats["unserved"] and
             row["timely"]==row["source"]-stats["late"] and row["discarded"]==stats["discard"]
             and row["priority_missed"]==stats["priority_missed"] and
             row["late_training"]==stats["train_late"] and row["standby"]==stats["standby_accepted"],
             "panel and ledger disagree")
    return groups


def snapshot(extended):
    if extended:
        from pressure_archive import capture,TEST
        data = capture(TEST,"confirmed")
    else:
        from handoff_archive import paired
        data = paired()
    return metrics(data[1],data[3],data[4])


# Only these clock names may become labels. The original verifier owns all deadline rules.
USAGE_STAGES = ("writer", "prepare_order", "writer_exit_and_wait", "copy_order",
                "remove_sidecars", "remove_writer", "to_host_read", "host_read")


def trajectory_readings(order, report, decision):
    """Join the verified replacement, its one charged update and the recipient's actual load."""
    from inference_receipt import digest

    summary = report["training_feedback"]["trajectory"]
    prior, last = order["training_feedback"][-2:]
    update = last["feedback"]
    bridge = update["trajectory"]
    origin = report["checkpoint_delivery"]["origin"]
    charge = origin["charge"]
    loaded = order["table_task"]["model"]["events"][0]
    need(summary == decision["training_feedback"]["summary"]["trajectory"]
         and digest(update) == last["sha256"] == summary["feedback_sha256"]
         and digest(bridge) == summary["trajectory_sha256"] == origin["trajectory_sha256"]
         and origin == order["table_task"]["permit"]["origin"], "unrelated trajectory or task")
    # The original verifier reconciled retries and reversals. Count each event once.
    meter = {row["line"]["event"]: row for row in order["order"]["meter"]}
    billed = meter[charge["event"]]
    extra = sum(row["line"]["units"] for row in meter.values()
                if row["line"]["step"] == charge["step"]) - charge["units"]
    need(billed["epoch"] == charge["epoch"] and all(billed["line"][k] == charge[k]
         for k in ("step", "owner", "units")) and extra == summary["extra_billed_units"],
         "unreconciled trajectory billing")
    need(prior["step"] == 3 and last["step"] == charge["step"] == 4
         and prior["feedback"]["checkpoint_sha256"] == update["binding"]["source_sha256"] == summary["source_sha256"]
         and prior["feedback"]["output_model"] == update["batch"][1] == summary["input_model"]
         and prior["feedback"]["output_version"] == update["batch"][0] == summary["model_version"]
         and all(charge[k] == summary[k] for k in ("owner", "epoch", "event", "step", "checkpoint_sha256"))
         and charge["event"] == report["training_feedback"]["credited_events"][-1] and charge["units"] == 1
         and loaded["kind"] == "loaded" and loaded["readonly"] is True
         and loaded["checkpoint"] == charge["checkpoint_sha256"] == update["checkpoint_sha256"]
         and loaded["model"] == origin["model_sha256"] == update["output_model"] == summary["output_model"]
         and loaded["version"] == origin["model_version"] == update["output_version"],
         "trajectory source, charge or loaded checkpoint mismatch")

    # The pinned verifier already checked every slot, event and sampling logit.
    rows = bridge["rollouts"]
    events = sum(len(row["events"]) for row in rows)
    tokens = sum(len(row["events"][0]["data"]["response_log_probs"]) for row in rows)
    reward = sum(row["events"][2]["data"]["value"] for row in rows)
    elapsed = bridge["returned_ns"] - bridge["enqueue_ns"]
    need(len(rows) == summary["rollouts"] == len(update["batch"][2]) and events == 3 * len(rows)
         and tokens == summary["logp_tokens"] and reward == summary["reward"] == update["update"][2]
         and summary["update_logp_error_reported"] == update["update"][3]
         and summary["model_forward_replayed"] is False and elapsed > 0, "trajectory totals mismatch")
    return dict(
        trajectory=dict(rollouts=len(rows), events=events, logp_tokens=tokens, reward=reward,
                        extra_billed_units=extra),
        trajectory_link=dict(source_step=prior["step"], input_version=update["batch"][0],
                             charged_step=charge["step"], loaded_version=loaded["version"]),
        trajectory_logp_error=dict(sampling=summary["max_sampling_logp_error"], update=update["update"][3]),
        trajectory_seconds=dict(exchange=elapsed))


def order_text(report, decision, order):
    """Render one historical gauge set after operator_entry has checked the original four files."""
    resources = decision["resources"]
    evolution = decision["evolution"]
    strategy, local = evolution["strategic"], evolution["local"]
    task = report["review_task"]
    gates = strategy["gates"]
    accounts = evolution["accounts"]
    service, consumed, training = (accounts[k] for k in ("global_delivery", "local", "harness"))
    storage = report["metering"]["storage"]
    transfer, table = report["checkpoint_delivery"], report["table_task"]
    closeout = decision["business_closeout"]
    need(task == evolution["task"] == decision["dispatch"]["review_task"]
         and task["veto"] == strategy["veto"] and task["unverified"] == strategy["unverified"]
         and task["read_only"] is True and task["action"] == local["action"]
         and gates["lab_delivery"] is report["service_accepted"]
         and service["qualified_lab_orders"] == int(report["lab_accepted"])
         and not (task["veto"] or task["unverified"]), "unresolved strategic review")
    fallback = resources["fallback_dispatch"]["delivered_requests"]
    need(0 <= fallback <= service["on_time_protected"] == service["protected"]
         and consumed["included_in_order"] is True and consumed["on_time"] <= service["on_time_commands"]
         and training["effective_steps"] == report["billed_steps"] == len(training["credited_events"])
         and training["effective_steps"] <= training["attempts"] and training["effective_samples"] <= training["samples"]
         and storage["batches"] == report["inference"]["batches"], "unreconciled handoff counts")
    spans = transfer["usage_stages_ns"]
    need(set(spans) == set(USAGE_STAGES) and spans == local["stages_ns"]
         and sum(spans.values()) == storage["after_stop_ns"] == local["after_stop_ns"]
         and spans["host_read"] == storage["host_collection_ns"], "unreconciled host receipt")
    # Route only the measured usage interval selected by the original local review.
    action = task["action"]
    need(task["scope"] == "evidence_only" and action == "trace_usage_" + max(USAGE_STAGES, key=spans.get),
         "unrecognized duty handoff")

    prefix = "ascend_ops_order_history_"
    lines = []
    samples = 0

    def gauges(name, **values):
        nonlocal samples
        lines.append(f"# TYPE {prefix}{name} gauge")
        for kind, value in values.items():
            if name == "trajectory_logp_error":
                need(type(value) is float and isfinite(value) and value >= 0, "invalid logp error")
                number = repr(value)
            elif name.endswith("_seconds"):
                need(type(value) is int and value >= 0, "invalid interval")
                seconds, ns = divmod(value, 10**9)
                number = f"{seconds}.{ns:09d}"
            else:
                need(type(value) in (int, bool), "non-numeric historical reading")
                number = str(int(value))
            lines.append(f'{prefix}{name}{{kind="{kind}"}} {number}')
            samples += 1

    gauges("accepted", service=report["service_accepted"], order=report["lab_accepted"],
           retained=gates["retained_service"], ledger=gates["host_delivery"])
    gauges("delivery", protected=service["on_time_protected"], fallback=fallback,
           ordinary=service["on_time_commands"], after_decision=consumed["on_time"], batches=storage["batches"])
    gauges("training", attempts=training["attempts"], steps=training["effective_steps"],
           samples=training["samples"], effective_samples=training["effective_samples"],
           effective_reward=training["effective_reward"])
    if "trajectory" in report["training_feedback"]:
        for name, readings in trajectory_readings(order, report, decision).items():
            gauges(name, **readings)
    gauges("usage_seconds", **{k: spans[k] for k in USAGE_STAGES})
    gauges("task_seconds", read=transfer["payload_interval_ns"], development=table["elapsed_ns"])
    gauges("handoff", checkpoint=gates["checkpoint_delivery"], loaded=table["loaded"],
           prediction=table["prediction"], boot=table["boot"], serial=table["serial_verified"],
           harness=table["harness_verified"], shutdown=table["shutdown"])
    gauges("payload", bytes=transfer["received_bytes"], result=table["result"])
    returned = table["resources"]
    gauges("reclaimed", training=gates["lease"], emulator_exit=table["emulator_exit"],
           model_exit=table["model_exit"], guest_exit=table["guest_exit"],
           model_removed=1 if returned["model"] == "released" else -1,
           guest_removed=1 if returned["guest"] == "released" else -1,
           tag_removed=1 if returned["guest_image"] == "tag_removed" else -1)
    gauges("review", vetoes=len(strategy["veto"]), unverified=len(strategy["unverified"]),
           pending_tools=len(closeout["pending_tools"]))
    gauges("permission", customer=strategy["budget"]["customer_authority"],
           external_write=decision["live_authority"], publish=decision["release"],
           experiment=strategy["experiment_allowed"], resend=closeout["resend_allowed"])
    # Unknown external evidence cannot be reported as a zero balance or a customer success.
    states = {"hold": 0, "pending": 2, "unverified": -1}
    gauges("customer", **{k: states[closeout[k]] for k in ("decision", "provider", "recipient", "external_invoice")})
    lines.extend([f"# TYPE {prefix}review_action gauge",
                  f'{prefix}review_action{{action="{action}",domain="platform_metering"}} {int(task["read_only"])}',
                  f"# TYPE {prefix}verified_series gauge", f"{prefix}verified_series {samples+2}"])
    return ("\n".join(lines) + "\n").encode("ascii")


if __name__=="__main__":
    counts = snapshot(sys.argv[1:]==["--confirmed"])
    Path("delivery-metrics.json").write_text(json.dumps(counts,sort_keys=True)+"\n")
    print(json.dumps(counts,indent=2))
