"""Trace the first accepted update after a stop, separately for each Ray order."""
from alarm_review import require, same
from checkpoint_retention import subject
from checkpoint_version import RUN as VERSION_RUN
from inference_receipt import batch_usage
from lease_bill import match_epochs
from pool_review import ready
from relay_evidence import TRIALS, read
from relay_review import audit


def first_progress(run, steps, leases, meter, stored):
    """Reconcile the interrupted step by owner and epoch, even for identical payloads."""
    require(match_epochs(steps, leases, run, meter) == "matched", "unsettled relay")
    old, new = leases
    require(old[0] != new[0] and old[1] < new[1], "no change of writer")
    prior = [row for row in steps if row[1:3] == old[:2]]
    resumed = [row for row in steps if row[1:3] == new[:2]]
    require(prior and resumed and steps == prior + resumed, "overlapping writers")
    step, owner, epoch, digest = resumed[0]
    record, = [r for r in stored if r["step"] == step]
    require(step == prior[-1][0]+1 and record["digest"] == digest, "missing first durable update")

    # match_epochs rejects conflicting redeliveries and checks each reversal's original.
    events = {r["line"]["event"]: r for r in meter}

    def units(lease, number=None):
        return sum(r["line"]["units"] for r in events.values()
                   if [r["line"]["owner"], r["epoch"]] == lease[:2]
                   and (number is None or r["line"]["step"] == number))

    reversal, = [r["line"] for r in events.values() if r["line"]["reverses"]]
    credit, = [event for event, r in events.items() if r["epoch"] == epoch and r["line"]["step"] == step]
    require(reversal["owner"] == old[0] and reversal["step"] == step
            and units(old, step) == 0 and units(new, step) == 1, "unresolved interrupted update")
    return dict(from_step=prior[-1][0], step=step, owner=owner, epoch=epoch, checkpoint_sha256=digest,
                reversed_event=reversal["reverses"], credited_event=credit, old_step_units=units(old, step),
                new_step_units=units(new, step), net_by_epoch={str(r[1]): units(r) for r in leases})


def local_handoff(order, resources, target):
    training = resources["training_review"]
    admission = resources["fallback_dispatch"]["training"]
    moving = resources["fallback_dispatch"]["batches"]["moving"]
    first = first_progress(target["run"], order["steps"], order["leases"], order["order"]["meter"],
                           order["state_audit"]["committed"])
    adjustment = training["adjustment"]
    window = resources["training_service"]["windows"][0]
    exited, active = order["states"][-3:-1]
    start, end = order["inflight"]["intake"]["durable"], window["commit_ack_ns"]
    require(ready(exited, adjustment["owner"]) and exited["service_alive"]
            and first["reversed_event"] == adjustment["original_event"]
            and first["credited_event"] == adjustment["replacement_event"] == window["training_event"]
            and first["step"] == adjustment["step"] == window["step"]
            and first["checkpoint_sha256"] == order["canary"][0]["chosen"] == order["canary"][1]["source"]
            and first["owner"] == active["owner"] == admission["owner"] == target["owner"]
            and first["epoch"] == admission["epoch"] == target["epoch"]
            and end == adjustment["replacement_committed_at_ns"]
            and sum(first["net_by_epoch"].values()) == training["net_units"],
            "unbound local relay")
    # pool_live closes the lease after the joint exit observation, before dispatching
    # 'moving'. Neither observation is a timestamp for the close itself.
    require(start < order["inflight"]["attempt"]["finish"] < exited["at"] < moving["arrival_ns"]
            < moving["received_ns"] < admission["telemetry_ready_ns"] < admission["stop_reviewed_ns"]
            < admission["auto_restored_ns"] < active["at"] < admission["resumed_ns"] < end
            and admission["lease_at_recovery"] == admission["lease_after_review"] == order["stale"] == "denied",
            "unfenced local relay")
    calls = [r for r in order["api"] if start <= r[2] < end]
    usage = batch_usage(order, calls)
    batches = resources["fallback_dispatch"]["batches"]
    phases = [r["phase"] for r in order["primary_checks"]
              if start <= batches.get(r["phase"], {}).get("arrival_ns", r["due"]) < end]
    require(phases == ["moving"] and moving["actor"] == resources["training_service"]["actor"],
            "different protected delivery during relay")
    usage.update(completed_in_window=sum(r[7] for r in calls if r[6] <= end),
                 protected_phase=phases[0], protected_requests=len(moving["request_ids"]),
                 protected_margin_ns=moving["margin_ns"])
    return dict(source_lease=order["leases"][0], target_lease=order["leases"][1],
                close_bounds_ns=[exited["at"], moving["arrival_ns"]], stop_durable_ns=start,
                auto_restored_ns=admission["auto_restored_ns"], first_commit_ns=end,
                stop_to_commit_ns=end-start, auto_to_commit_ns=end-admission["auto_restored_ns"],
                first_progress=first, arrivals=usage)


def standby(order, placement, local):
    """Check whether a second trainer would fit alongside the scheduled return."""
    frames = {}
    events = {e["name"]: e for e in order["order"]["events"]}
    for row in order["planning"]["track"]:
        if not local["stop_durable_ns"] <= row["start"] < local["first_commit_ns"]:
            continue
        name = row["name"]
        decision = placement["decisions"][name]
        # The returning trainer requires both one CPU and one training slot.
        training = int(row["free"][1]) - decision["returning"]
        require(training >= 0 and row["free"][0] == decision["free"]
                and same(row["policy"], events[name]["snapshot"]), "inconsistent relay frame")
        frames[name] = dict(policy=row["policy"], free=row["free"], returning=decision["returning"],
                            extra_slots=min(training, decision["spare"]))
    resumed = [events["open"]["snapshot"][0], 1, "auto", local["first_progress"]["epoch"], 0]
    require(all(k in frames for k in ("telemetry_restored", "reviewed", "rollback", "resumed"))
            and frames["telemetry_restored"]["policy"][2] == frames["reviewed"]["policy"][2] == "manual"
            and frames["rollback"]["policy"] == frames["resumed"]["policy"] == resumed,
            "missing handover policy")
    peak = max(r["extra_slots"] for r in frames.values())
    return dict(frames=frames, max_extra_slots=peak, additional_actor=False,
                reason="no_spare_slot" if not peak else "no_standby_authority")


def cross_host(data, target, revision, run):
    checked = audit(data, revision, run, warm=True, standby=True)
    old, new, screen = data["source"], data["target"], data["screen"]
    require(run.split("-")[0] != target["run"].split("-")[0]
            and data["grant"]["scope"] == [target["tenant"], target["project"]]
            and "required_mode" in old["contract"] and checked["release"] is False,
            "unrelated or unversioned relay")
    first = first_progress(run, new["steps"], new["closed"], new["meter"], new["readback"])
    a, b = old["clocks"], new["clocks"]
    require(first["from_step"] == old["contract"]["boundary"] and first["step"] == old["lost"]
            and first["epoch"] == data["grant"]["epoch"] and first["owner"] == screen["owner"]
            and list(first["net_by_epoch"].values()) == [checked["net_old"], checked["net_new"]]
            and sum(first["net_by_epoch"].values()) == checked["units"], "wrong takeover progress")
    return dict(status="verified_two_host_cpu_replay", source_cpu=checked.pop("source"),
                target_cpu=checked.pop("target"), source_policy=old["policy"],
                target_policies=new["policies"], source_exited=old["dead"], released=new["closed"],
                stale_write=old["stale"], local_retry=old["blocked"], active_leases_at_screen=screen["active_leases"],
                cut_to_exit_observed_ns=a["free"][0]-a["cut"][0],
                lease_to_commit_ns=b["step3"][0]-b["lease"][0], first_progress=first,
                receipts=new["receipts"], readback_steps=[r["step"] for r in new["readback"]],
                balance=new["balance"], **checked)


def review(order, resources):
    target = subject(resources)
    version = resources["checkpoint_object_version"]
    prior, archive = version["order"], version["reference"]
    replacement = resources["checkpoint_replacement"]["order"]
    (_, number, revision, digest), = [row for row in TRIALS if row[0] == "guarded"]
    require(same(target, resources["checkpoint_retention"]["subject"])
            and order["order"]["run"] == target["run"]
            and all(prior[k] == replacement[k] == target[k] for k in ("run", "step", "volume"))
            and prior["decision"] == replacement["decision"] == "hold"
            and prior["resume"] is replacement["migrate"] is archive["release"] is False
            and archive["status"] == "verified_isolated_cpu_replay"
            and archive["source"]["run"] == VERSION_RUN and archive["store"]["accepted_result"]
            and len({number, VERSION_RUN, target["run"].split("-")[0]}) == 3,
            "unbound training relay")
    local = local_handoff(order, resources, target)
    capacity = standby(order, resources["placement"], local)
    missing = list(dict.fromkeys(replacement["missing"] + prior["missing"]))
    current = dict(run=target["run"], step=target["step"], decision=replacement["decision"],
                   migrate=replacement["migrate"], issue_lease=False, resume=prior["resume"],
                   missing=missing + ["target_project_policy", "standby_authority"])
    reference = dict(source=dict(run=number, revision=revision, sha256=digest), release=False)
    try:
        reference.update(cross_host(read(number, digest), target, revision, number+"-1"))
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_training_relay_archive"
    else:
        contested = (reference["reserved_ns"] > 0 and capacity["max_extra_slots"] == 0
                     and local["arrivals"]["commands"] > 0)
        action = "review_shared_pool_standby" if contested else "await_site_receipts"
    return dict(order=current, local=local, standby=capacity, reference=reference, next_action=action)
