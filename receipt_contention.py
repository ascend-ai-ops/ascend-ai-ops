"""Join a recovered alarm receipt to an independent, two-tenant file-layout replay."""
from alarm_review import require
from capacity_evidence import WRITES
from inference_receipt import batch_usage
from meter_evidence import TRIALS, assess, load
from meter_review import compare
from pool_review import LIMIT, PERIOD


def confirmation(order, resources, report):
    """The journal timestamps operations inside transactions, before commit."""
    dispatch = resources["takeover_dispatch"]
    prior, trial = dispatch["order"], dispatch["reference"]
    phase = "other_free"
    batch = resources["fallback_dispatch"]["batches"][phase]
    contract = resources["contract"]
    log = order["dispatch"]
    require(prior["run"] == report["run"] == resources["source"]["run"] == order["inflight"]["run"]
            and log["scope"] == [contract["tenant"], contract["number"], prior["run"]]
            and prior["decision"] == "retain_parallel" and prior["change_authorized"] is False
            and trial["source"]["run"] == WRITES[0] and trial["status"] == "verified_isolated_cpu_replay"
            and trial["review_candidate"] == "offload" and trial["release"] is False
            and len({prior["run"].split("-")[0], WRITES[0], TRIALS["separate"][0]}) == 3
            and "meter_overlap" not in order, "unbound receipt review")

    alarm, = [a for a in order["alarms"] if a[0] == phase]
    probe, = [p for p in order["probes"] if p["phase"] == phase]
    finish, lookup = [e for e in log["events"] if e["phase"] == phase
                      and e["nonce"] == probe["nonce"] and e["op"] in ("finish", "lookup")]
    end, received = alarm[4:6]
    recorded, resolved = finish["at"], lookup["at"]
    arrival = prior["arrival_ns"]
    require((finish["op"], finish["outcome"]) == ("finish", "completed")
            and (lookup["op"], lookup["outcome"]) == ("lookup", "resolved")
            and finish["receipt"] == lookup["receipt"] == dict(end=end, ids=alarm[6])
            and alarm[6] == batch["request_ids"] and len(alarm[6]) == prior["protected_requests"]
            and prior["actor"] == alarm[1] == batch["actor"]
            and log["exits"] == [[finish["pid"], 75], [lookup["pid"], 0]]
            and batch["journal_writer"] == finish["pid"] != lookup["pid"]
            and batch["lookup"] == dict(worker=lookup["pid"], gap_ns=resolved-recorded)
            and batch["rejected_duplicates"] == ["claim", "reserve"]
            and batch["arrival_ns"] == arrival == order["inflight"]["arrival"]
            and arrival < end < recorded < resolved < received == batch["received_ns"]
            and received-arrival == prior["alarm_receipt_ns"] == LIMIT-batch["margin_ns"]
            and received-end == prior["alarm_confirmation_ns"] == batch["stages_ns"]["receipt"],
            "takeover and recovered receipt disagree")

    # Count only complete arrivals inside the narrower gap. These bills already exist.
    calls = [r for r in order["api"] if recorded <= r[2] <= r[6] <= resolved]
    ids = [r[0] for r in calls]
    lanes = report["lanes"]["completed_while_confirming"][phase]
    require(set(ids) <= set(lanes) and report["inference"]["duplicate_charge"] == 0
            and resources["training_review"]["net_units"] == report["billed_steps"],
            "unreconciled service during lookup")
    return dict(run=prior["run"], phase=phase, request_ids=alarm[6], actor=alarm[1],
                writer=finish["pid"], recovered_by=lookup["pid"], rejected_duplicates=batch["rejected_duplicates"],
                confirmation_ns=received-end, model_end_to_finish_record_ns=recorded-end,
                finish_to_lookup_ns=resolved-recorded, lookup_to_platform_ns=received-resolved,
                arrival_to_platform_ns=received-arrival, margin_ns=batch["margin_ns"],
                during_lookup_gap=dict(batches=ids, **batch_usage(order, calls)),
                write_wait_ns=None, other_tenant_usage=None, training_units=report["billed_steps"],
                decision="hold", missing=["file_layout_authorization", "other_tenant_meter_deadline"],
                change_authorized=False)


def deadlines(order, row):
    """Use the audited lock clocks and original scheduled arrivals, not dispatch times."""
    start = order["inflight"]["arrival"]
    due = start+LIMIT
    meter = order["meter_overlap"]
    writer = meter["writer"]
    (_, _, attempt, busy, locked), = meter["finish"]
    parts = row["parts_ns"]
    cohort = [r for r in order["api"] if r[2] >= start][:len(row["ordinary_ns"])]
    late = [r for r in cohort if r[6]-r[2] > PERIOD]
    require(locked-attempt == parts["write_wait"] and order["alarms"][1][5]-start == row["alarm_ns"][1]
            and [r[6]-r[2] for r in cohort] == row["ordinary_ns"], "inconsistent service clocks")
    return dict(run=meter["scope"][-1], model_ns=row["model_envelope_ns"],
                remaining_at_attempt_ns=due-attempt, write_wait_ns=locked-attempt,
                deadline_during_contention=busy is not None and busy <= due < writer["ending"] < locked,
                late_at_lock_ns=max(0, locked-due), alarm_ns=row["alarm_ns"][1],
                finish_to_lookup_ns=parts["restart"],
                late_requests=row["late"], ordinary_batches=len(cohort),
                ordinary_late=[r[0] for r in late],
                expired_by_lock=[r[0] for r in late if r[2]+PERIOD < locked],
                ordinary_max_ns=max(row["ordinary_ns"]), blue_training_units=row["units"],
                red_rows=len(meter["rows"]), red_units=row["usage"], red_replay_inserted_rows=writer["replay"],
                red_commit_ns=row["meter_ns"])


def file_review():
    orders, revision, key = load("separate")
    audit = compare(orders, revision, key)
    hosts = {host: {layout: deadlines(orders[host][layout], row) for layout, row in pair.items()}
             for host, pair in audit["results"].items()}
    # Replay the documented hypothetical deadline. It grants no rights on the order.
    allowed = assess(audit, "separate", extra_file=True, limit_ms=350)
    denied = assess(audit, "separate", extra_file=False, limit_ms=350)
    eligible = allowed["review"] and all(pair["shared"]["deadline_during_contention"]
                                        and not pair["separate"]["ordinary_late"] for pair in hosts.values())
    return dict(status="verified_isolated_cpu_replay", hosts=hosts, paired_gate=audit["paired_gate"],
                alarm_budget_ns=LIMIT, ordinary_budget_ns=PERIOD,
                separate_worst_commit_ns=max(pair["separate"]["red_commit_ns"] for pair in hosts.values()),
                synthetic_350ms=dict(extra_file=allowed, single_file=denied),
                review_candidate_if_authorized="separate" if eligible else None)


def review(order, resources, report):
    current = confirmation(order, resources, report)
    run, revision, digests = TRIALS["separate"]
    reference = dict(source=dict(run=run, revision=revision, sha256=digests), release=False)
    try:
        reference.update(file_review())
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_receipt_contention_archive"
    else:
        if (reference["review_candidate_if_authorized"]
                and "file_not_authorized" in reference["synthetic_350ms"]["single_file"]["veto"]):
            action = "review_same_file_metering"
        else:
            action = "review_service_continuity"
    return dict(order=current, reference=reference, next_action=action)
