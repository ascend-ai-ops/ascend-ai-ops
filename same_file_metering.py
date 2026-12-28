"""Review a single-file batch against both tenants' clocks without granting write access."""
from alarm_review import require
from inference_receipt import batch_usage
from meter_evidence import TRIALS, assess, load
from meter_review import compare, ordinary_cohort
from pool_review import LIMIT, PERIOD

METER_LIMITS_MS = (350, 500)  # Existing sensitivity case and original slice budget.


def service_terms(order, resources):
    prior = resources["receipt_contention"]
    current, trial = prior["order"], prior["reference"]
    contract, work = resources["contract"], resources["workload"]
    run = current["run"]
    require(run == order["inflight"]["run"] == resources["source"]["run"]
            and order["dispatch"]["scope"] == [contract["tenant"], contract["number"], run]
            and current["actor"] == order["owners"][0] and current["phase"] == "other_free"
            and current["other_tenant_usage"] is None and current["change_authorized"] is False
            and current["decision"] == "hold" and resources["read_only"] is True
            and trial["status"] == "verified_isolated_cpu_replay" and trial["release"] is False
            and trial["source"]["run"] == TRIALS["separate"][0]
            and "file_not_authorized" in trial["synthetic_350ms"]["single_file"]["veto"]
            and len({run.split("-")[0], trial["source"]["run"], TRIALS["sliced"][0]}) == 3,
            "unbound single-file review")
    ordinary = work["inference"]["synthetic_deadline_ms"]
    require(ordinary == PERIOD/1e6 and work["alarm_budget_ms"] == LIMIT/1e6
            and current["arrival_to_platform_ns"]+current["margin_ns"] == LIMIT
            and current["training_units"] == work["training_steps"], "changed service terms")
    cohort = ordinary_cohort(order)
    usage = batch_usage(order, cohort)
    require(usage["on_time"] == usage["commands"] and not work["command_late"],
            "retained service already late")
    return dict(run=run, decision=current["decision"], change_authorized=False,
                alarm_budget_ns=LIMIT, ordinary_budget_ns=PERIOD,
                retained_window=dict(first_batch=cohort[0][0], last_batch=cohort[-1][0], **usage),
                missing=["staging_authorization", "other_tenant_meter_deadline"])


def host_review(pair, rows, terms):
    """Separate the alarm handoff, ordinary service and the final billing commit."""
    control, sliced = rows["shared"], rows["sliced"]
    data = pair["sliced"]
    meter = data["meter_overlap"]
    writer = meter["writer"]
    chunks = writer["chunks"]
    model_end, received = data["alarms"][1][4:6]
    budget = terms["ordinary_budget_ns"]
    cohort = ordinary_cohort(data)
    require([r[6]-r[2] for r in cohort] == sliced["ordinary_ns"]
            and received-data["inflight"]["arrival"] == sliced["alarm_ns"][1]
            and writer["committed"]-model_end == sliced["meter_ns"]
            and sum(r[-1] for r in meter["rows"]) == sliced["usage"] == control["usage"]
            and sliced["units"] == control["units"], "unreconciled tenant clocks or charges")
    late = [r for r in cohort if r[6]-r[2] > budget]
    # Reconstruct the last confirmed view. No reader sampled exactly at the cutoff.
    confirmed = {}
    for limit in METER_LIMITS_MS:
        prefix = [c for c in chunks if c["committed"] <= model_end+limit*1_000_000]
        confirmed[str(limit)] = dict(commits=len(prefix), billable_rows=prefix[-1]["visible"] if prefix else 0)

    shared = dict(run=pair["shared"]["order"]["run"], late_requests=control["late"],
                  ordinary_late_batches=sum(ns > budget for ns in control["ordinary_ns"]),
                  red_commit_ns=control["meter_ns"])
    candidate = dict(run=meter["scope"][-1], alarm_ns=sliced["alarm_ns"][1],
                     late_requests=sliced["late"], write_wait_ns=sliced["parts_ns"]["write_wait"],
                     priority_timeout=sliced["priority_timeout"],
                     first_commit_to_resume_ns=writer["until"]-chunks[0]["committed"],
                     ack_to_platform_ns=received-meter["ack"], ordinary_batches=len(cohort),
                     ordinary_max_ns=max(sliced["ordinary_ns"]), ordinary_late=[r[0] for r in late],
                     late_commands=sum(r[7] for r in late),
                     expired_before_execution=[r[0] for r in late if r[2]+budget < r[4]],
                     late_batches_due_after_receipt=[r[0] for r in late if r[2] >= received],
                     blue_training_units=sliced["units"], red_units=sliced["usage"],
                     red_commit_ns=sliced["meter_ns"], red_replay_new_slices=writer["replay"],
                     visible_rows_after_commits=[c["visible"] for c in chunks], confirmed_by_ms=confirmed)
    return dict(shared=shared, sliced=candidate)


def file_review(terms):
    orders, revision, key = load("sliced")
    audit = compare(orders, revision, key, sliced=True)
    hosts = {host: host_review(orders[host], rows, terms) for host, rows in audit["results"].items()}
    # The original pair gate only compared ordinary maxima. Preserve its verdict.
    ordinary_veto = [host+"_ordinary_late" for host, pair in hosts.items() if pair["sliced"]["ordinary_late"]]
    policies = {}
    for limit in METER_LIMITS_MS:
        policy = assess(audit, "sliced", extra_file=False, limit_ms=limit)
        veto = policy["veto"]+ordinary_veto
        policies[str(limit)] = dict(original_review=policy["review"], joint_review=not veto, veto=veto)
    return dict(status="verified_isolated_cpu_replay", hosts=hosts, paired_gate=audit["paired_gate"],
                if_staging_allowed_ms=policies)


def review(order, resources):
    current = service_terms(order, resources)
    run, revision, digests = TRIALS["sliced"]
    reference = dict(source=dict(run=run, revision=revision, sha256=digests), release=False)
    try:
        reference.update(file_review(current))
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_same_file_metering_archive"
    else:
        policies = reference["if_staging_allowed_ms"]
        current["reviewable_limits_ms"] = [int(ms) for ms, p in policies.items() if p["joint_review"]]
        missing = resources["resource_closeout"]["missing_receipts"]
        if (reference["paired_gate"] and not current["reviewable_limits_ms"]
                and "billing" in missing and "storage" in missing):
            action = "review_meter_takeover"
        else:
            action = "await_site_receipts" if current["reviewable_limits_ms"] else "review_service_continuity"
    return dict(order=current, reference=reference, next_action=action)
