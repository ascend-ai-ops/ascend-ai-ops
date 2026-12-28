"""Reconcile interrupted metering and service deadlines under a fixed container budget."""
from alarm_review import require
from meter_evidence import TRIALS as LAYOUTS
from meter_review import ordinary_cohort
from pool_review import LIMIT, PERIOD
from same_file_metering import METER_LIMITS_MS
from takeover_evidence import TRIALS, load
from takeover_review import ORDINARY_LIMIT_NS, compare


# Only the two host-verified container comparisons share the same resource envelope.
RUNS = ("51436333113", "51436994742")


def retained_order(order, resources):
    previous = resources["same_file_metering"]
    prior, trial = previous["order"], previous["reference"]
    contract = resources["contract"]
    closeout = resources["resource_closeout"]
    run = prior["run"]
    require(run == resources["source"]["run"] == order["order"]["run"]
            and order["dispatch"]["scope"] == [contract["tenant"], contract["number"], run]
            and contract == order["order"]["contract"] and resources["read_only"] is True
            and prior["decision"] == "hold" and prior["change_authorized"] is False
            and prior["ordinary_budget_ns"] == PERIOD and prior["alarm_budget_ns"] == LIMIT
            and prior["reviewable_limits_ms"] == [] and trial["paired_gate"] is True
            and trial["status"] == "verified_isolated_cpu_replay" and trial["release"] is False
            and trial["source"]["run"] == LAYOUTS["sliced"][0]
            and len({run.split("-")[0], trial["source"]["run"], *RUNS}) == 4
            and closeout["status"] == "pending" and {"billing", "storage"} <= set(closeout["missing_receipts"]),
            "unbound meter takeover")
    return dict(run=run, volume=contract["volume"], decision=prior["decision"],
                missing_receipts=closeout["missing_receipts"], ordinary_budget_ns=prior["ordinary_budget_ns"],
                alarm_budget_ns=prior["alarm_budget_ns"], reserve_standby=False, change_authorized=False,
                missing=prior["missing"]+["standby_reservation_authorization"])


def ledger(data, row):
    """Summarize the independently checked prefix and the remounted ledger per order."""
    writer = data["meter_overlap"]["writer"]
    handoff = writer["handoff"]
    anchor, mounted = handoff["anchor"], data["volume_check"]
    history = mounted["history"]
    require(history[3][1] < history[4][1] == mounted["authority"][0][2]
            and anchor["at"] < handoff["rejected"] < history[4][3]
            and sum(r[-1] for r in mounted["rows"]) == row["billed"]
            and handoff["confirmed"] == writer["chunks"][-1]["committed"] < mounted["at"],
            "unreconciled remounted usage")
    return dict(first_exit=handoff["first"]["exit"], staged_rows=anchor["rows"],
                billable_at_transfer=anchor["billed"], writer_epochs=[history[3][1], history[4][1]],
                old_write_rejected_before_resume=True,
                second_exit=int(data["containers"][1][6]) if row["mode"] == "warm" else handoff["second"]["exit"],
                replay_new_slices=writer["replay"], read_only_remount=mounted["read_only"],
                confirmed_rows=len(mounted["rows"]), red_units=row["billed"], blue_training_steps=row["training"])


def service(data, row, terms):
    h = data["meter_overlap"]["writer"]["handoff"]
    first, second = h["first"], h["second"]
    cohort = ordinary_cohort(data)
    budget = terms["ordinary_budget_ns"]
    late = [r for r in cohort if r[6]-r[2] > budget]
    # The last transaction's ending timestamp precedes commit. The supervisor
    # only confirms publication by reading the ledger after observing the exit.
    end = h["history"][-1][4]
    require(max(r[6]-r[2] for r in cohort) == row["ordinary_max_ns"]
            and h["confirmed"]-data["alarms"][1][4] == row["meter_ns"]
            and h["confirmed"]-end == row["confirmed_ns"]
            and end < second["observed"] < h["confirmed"], "inconsistent delivery or readback clocks")
    return dict(run=data["order"]["run"], alarm_ns=row["alarm_ns"][1], late_requests=row["late"],
                priority_timeout=row["priority_timeout"], ordinary_batches=len(cohort),
                ordinary_max_ns=row["ordinary_max_ns"], ordinary_late=[r[0] for r in late],
                late_commands=sum(r[7] for r in late),
                expired_before_dispatch=sum(r[2]+budget < r[3] for r in late),
                expired_before_execution=sum(r[2]+budget < r[4] for r in late),
                expired_before_interruption=sum(r[2]+budget < first["in_transaction"] for r in late),
                standby_ns=row["prestart_ns"], takeover_ns=row["takeover_ns"],
                last_transaction_end_to_exit_notice_ns=second["observed"]-end,
                exit_notice_to_readback_ns=h["confirmed"]-second["observed"],
                red_confirmation_ns=row["meter_ns"])


def container_review(terms):
    trials = {}
    allocations = {}
    volumes = set()
    common = None
    for number in RUNS:
        orders, revision, key, bounded = load(number)
        require(bounded and key == number+"-1" and revision == TRIALS[number][0], "wrong container comparison")
        audit = compare(orders, revision, key, bounded=bounded)
        hosts = {}
        for host, pair in audit["results"].items():
            raw = orders[host]
            results = {}
            for mode, row in pair.items():
                data = raw[mode]
                proof = ledger(data, row)
                limits = {role: dict(nanocpus=int(c[1]), memory_bytes=int(c[2]))
                          for role, c in zip(("primary", "standby"), data["containers"])}
                require(limits == allocations.setdefault(mode, limits), "inconsistent reservation")
                proof["total_nanocpus"] = sum(c["nanocpus"] for c in limits.values())
                proof["total_bytes"] = sum(c["memory_bytes"] for c in limits.values())
                if common is None:
                    common = proof
                require(proof == common, "unequal container budget or settlement")
                volumes.add(data["meter_overlap"]["writer"]["handoff"]["volume"])
                results[mode] = service(data, row, terms)
            hosts[host] = results
        trials[number] = dict(paired_gate=audit["paired_gate"], original_veto=audit["veto"], hosts=hosts)
    require(len(volumes) == 4*len(RUNS), "reused recovery volume")
    warm = [pair["warm"] for trial in trials.values() for pair in trial["hosts"].values()]
    ordinary_late = [r["run"] for r in warm if r["ordinary_late"]]
    expired = sum(r["expired_before_interruption"] for r in warm)
    late = sum(len(r["ordinary_late"]) for r in warm)
    passed = all(trial["paired_gate"] for trial in trials.values())
    policies = {}
    for ms in METER_LIMITS_MS:
        usage_late = [r["run"] for r in warm if r["red_confirmation_ns"] > ms*1_000_000]
        policies[str(ms)] = dict(review=passed and not ordinary_late and not usage_late, usage_late=usage_late)
    return dict(status="verified_isolated_cpu_replay", orders=len(volumes), per_order=common,
                allocations=allocations, original_ordinary_budget_ns=ORDINARY_LIMIT_NS, trials=trials,
                standby_ordinary_late=ordinary_late, standby_late_batches=late,
                standby_expired_before_interruption=expired, standby_by_limit_ms=policies)


def review(order, resources):
    current = retained_order(order, resources)
    sources = {n: dict(revision=TRIALS[n][0], sha256=TRIALS[n][2]) for n in RUNS}
    reference = dict(sources=sources, release=False)
    try:
        reference.update(container_review(current))
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_meter_takeover_archive"
    else:
        policies = reference["standby_by_limit_ms"]
        current["reviewable_limits_ms"] = [int(ms) for ms, p in policies.items() if p["review"]]
        # Earlier deadlines cannot be rescued by shortening the subsequent transfer.
        # A consistent remount leaves rolling the volume back to an older state untested.
        if (any(not trial["paired_gate"] for trial in reference["trials"].values())
                or reference["standby_expired_before_interruption"] < reference["standby_late_batches"]):
            action = "review_service_continuity"
        else:
            action = "review_meter_rewind"
    return dict(order=current, reference=reference, next_action=action)
