"""Delivery metrics for the paired ledger trials and the independently verified order archive."""
from collections import Counter
import json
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


def order_text(report, decision):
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
            need(type(value) in (int, bool), "non-numeric historical reading")
            if name.endswith("_seconds"):
                need(value >= 0, "invalid interval")
                seconds, ns = divmod(value, 10**9)
                number = f"{seconds}.{ns:09d}"
            else:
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
