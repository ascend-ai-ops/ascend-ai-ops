"""Compare sender acknowledgements with retained recipient entries before closing a bill."""
from alarm_review import require, same
from closed_book import original_position
from cut_review import fingerprint
from cut_trial import delivery_message
from fork_journal import head
from meter_review import ordinary_cohort
from order_receipt_restart import recipient_check
from receipt_evidence import KEY as RESTART, PIN as RESTART_PIN
from remote_evidence import KEY, PIN, REV, verified_archive


def pending_queries(order, resources):
    restart = resources["receipt_restart"]
    prior, ref = restart["order"], restart["reference"]
    closeout, bill = resources["resource_closeout"], resources["training_review"]
    endpoint = resources["endpoint_settlement"]["order"]
    run, meter = order["order"]["run"], order["order"]["meter"]
    require(run == prior["run"] == bill["run"] == resources["source"]["run"]
            and order["dispatch"]["scope"] == [prior["tenant"], prior["project"], run]
            and all(endpoint[k] == prior[k] for k in ("tenant", "project", "run"))
            and endpoint["training_steps"] == bill["net_units"]
            and endpoint["local_commands"] == resources["workload"]["inference"]["commands"]
            and endpoint["external_invoice"] == "hold" and endpoint["external_billable_units"] is None
            and same(order["order"]["contract"], resources["contract"])
            and prior["local_delivery_sha256"] == fingerprint(meter)
            and prior["local_net_units"] == bill["net_units"] and bill["status"] == "matched"
            and prior["decision"] == "hold" and prior["recipient"]["confirmed"] is None
            and prior["recipient"]["replacement"] == "request_independent_progress"
            and prior["recipient"]["replacement_delta"] is None
            and prior["recipient"]["reversal"] == "blocked" and resources["read_only"] is True
            and all(prior[k] is False for k in ("resend_allowed", "promote_allowed", "reserve_standby"))
            and closeout["status"] == "pending" and "billing" in closeout["missing_receipts"]
            and prior["missing_receipts"] == closeout["missing_receipts"]
            and ref["status"] == "verified_isolated_cpu_replay" and ref["release"] is False
            and (ref["source"]["run"], ref["source"]["archive_sha256"]) == (RESTART, RESTART_PIN),
            "unbound remote receipt review")
    charge, credit = prior["receipt_queries"]
    adjustment = bill["adjustment"]
    require(charge["requires_receipt"] is None and charge["event"] == adjustment["replacement_event"]
            and credit["requires_receipt"] == charge["event"] and credit["event"] == adjustment["reversal_event"]
            and charge["deliveries"] + credit["deliveries"] ==
            list(range(resources["closed_order"]["order"]["snapshot_deliveries"]+1, len(meter)+1)),
            "wrong correction sequence")
    queries = {}
    for query in (charge, credit):
        rows = [meter[i-1] for i in query["deliveries"]]
        require(rows and all(fingerprint(row) == query["local_event_sha256"]
                             and row["line"]["event"] == query["event"] for row in rows),
                "wrong remote receipt query")
        queries[query["event"]] = delivery_message(order, rows[0])
    return queries


def sender_position(snapshot):
    """The journal, witness, sender floor and local mirror must agree on the full prefix."""
    local = snapshot["local"]
    position = local["history"]
    require(same(position, snapshot["copy"]["head"]) and snapshot["copy"]["phase"] == "mirror"
            and all(same(position, local[key][0][3:]) for key in ("witness", "sender")),
            "inconsistent sender copies")
    return position[0]


def ack_totals(first, retry, credit, repeat, *, opening, posted, reversed_units, restored, before, frozen):
    """Count observed confirmations across a rollback without changing the recipient's ledger."""
    position = restored + 1
    require(frozen in (restored, position) and before == restored + int(first is not None)
            and before <= frozen and posted == 1 and reversed_units == -1, "sender_progress")

    def check(reply, index, delta):
        expected = ["inserted" if delta else "duplicate", index, delta]
        require(type(reply) is dict and same([reply.get(k) for k in ("result", "position", "delta")], expected),
                "sender_reply")

    if first is not None:
        check(first, position, posted)
    check(retry, position, 0 if frozen == position else posted)
    check(credit, position + 1, reversed_units)
    check(repeat, position + 1, 0)
    returned = (first["delta"] if first is not None else 0) + retry["delta"]
    return dict(replacement_returned=returned, reply_only_net=opening + returned + credit["delta"],
                recipient_net=opening + posted + reversed_units)


def reconcile_case(messages, case, plan, audited):
    exchange = {step: msg["body"][case] for step, msg in messages.items()}
    window, alive, take = exchange["window"], exchange["alive"], exchange["take"]
    held, issued, done = window["held"], exchange["creditable"], exchange["settled"]
    rows = done["rows"]
    restored = sender_position(take["restored"])
    check = recipient_check(plan, restored, held, rows[:held["head"][0]])
    first = window["ack"]["receipt"] if window["ack"] else None
    retry = issued["correction"]["receipt"]
    credit, repeat = done["reversal"]["receipt"], done["duplicate"]["receipt"]
    position = original_position(rows, take["message"])
    reversal = original_position(rows, exchange["reverse"]["message"])
    final = sender_position(exchange["report"])
    require(check["confirmed"] == audited["initially_confirmed"]
            and check["replacement_delta"] == retry["delta"] == audited["additional"]
            and (first is None or first["position"] == position and same(first["origin"], retry["origin"]))
            and position == retry["position"] == sender_position(exchange["reverse"]["local"])
            and reversal == credit["position"] == repeat["position"] == final
            and same(head(rows), exchange["report"]["copy"]["head"]), "unreconciled remote positions")

    before = sender_position(alive["seen"])
    posted = rows[position-1][2]["units"]
    opening = sum(m["units"] for _, _, m, _ in rows[:restored])
    totals = ack_totals(first, retry, credit, repeat, opening=opening, posted=posted,
                        reversed_units=rows[reversal-1][2]["units"], restored=restored,
                        before=before, frozen=check["confirmed"])
    require(totals["replacement_returned"] == audited["positive_returned"]
            and totals["recipient_net"] == audited["total"], "inconsistent external acknowledgements")
    return dict(sender_before=before, sender_restored=restored,
                recipient_at_freeze=check["confirmed"], replacement_action=check["replacement"],
                first_reply_delta=first["delta"] if first else None, retry_delta=retry["delta"],
                replacement_posted=posted, replacement_returned=totals["replacement_returned"], replacement_position=position,
                reversal_position=reversal, reversal_delta=credit["delta"], duplicate_delta=repeat["delta"],
                reply_only_net=totals["reply_only_net"], recipient_net=totals["recipient_net"],
                sender_final=final, live_writer_refusal=exchange["hold"]["denial"],
                sender_exit=take["exit"]["code"], offline_refusal=take["offline"],
                writer_epochs=[held["epoch"], issued["grant"]["epoch"]],
                duplicate_grant_refusal=issued["duplicate_grant"],
                late_request_refusal=done["late"], former_writer_reversal_refusal=done["former_credit"])


def compare(order, queries, budget):
    data, report = verified_archive()
    archived, messages = data["order"], data["messages"]
    run = archived["order"]["run"]
    require(report["release"] is False and run != order["order"]["run"], "unrelated remote archive")
    events = {}
    for row in archived["order"]["meter"]:
        message = delivery_message(archived, row)
        require(same(events.setdefault(message["event"], message), message), "conflicting remote event")
    plan = list(events.values())
    cases, matches = {}, []
    for case, audited in report["cases"].items():
        cases[case] = reconcile_case(messages, case, plan, audited)
        rows = messages["settled"]["body"][case]["rows"]
        for event, query in queries.items():
            if original_position(rows, query) is not None:
                matches.append([case, event])
    require(not matches, "cross-run remote receipt accepted")
    cohort = ordinary_cohort(archived)
    late = [r for r in cohort if r[6]-r[2] > budget]
    return dict(status="verified_isolated_cpu_replay", run=run, hosts=report["hosts"], messages=len(messages),
                same_contract=same(order["order"]["contract"], archived["order"]["contract"]),
                simulated_approvals=["operations", "billing"], cases=cases,
                reply_only_mismatch=[k for k, c in cases.items() if c["reply_only_net"] != c["recipient_net"]],
                sender_lost_progress=[k for k, c in cases.items() if c["sender_before"] > c["sender_restored"]],
                current_order_lookups=len(cases)*len(queries), current_order_matches=matches,
                alarm_late=report["late"], red_confirmation_ns=report["meter_ns"],
                ordinary_budget_ns=budget, ordinary_batches=len(cohort), ordinary_late=[r[0] for r in late],
                expired_before_execution=[r[0] for r in late if r[4]-r[2] > budget],
                ordinary_max_ns=max(r[6]-r[2] for r in cohort))


def review(order, resources):
    queries = pending_queries(order, resources)
    prior = resources["receipt_restart"]["order"]
    current = {k: prior[k] for k in ("run", "tenant", "project", "local_net_units", "decision",
                                     "resend_allowed", "promote_allowed", "reserve_standby", "missing_receipts")}
    # Preserve the original lookup even if the comparison archive is unavailable.
    endpoint = resources["endpoint_settlement"]["order"]
    billing = dict(run=current["run"], pending_events=list(queries), action=prior["recipient"]["replacement"],
                   recipient_net=None, replacement_returned=None, local_commands=endpoint["local_commands"],
                   external_billable_units=endpoint["external_billable_units"], provider_costs=None,
                   decision=endpoint["external_invoice"])
    reference = dict(source=dict(run=KEY, revision=REV, archive_sha256=PIN), release=False)
    try:
        reference.update(compare(order, queries, resources["meter_takeover"]["order"]["ordinary_budget_ns"]))
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_remote_post_archive"
    else:
        # Neither sender history after rewind nor response deltas alone explain the account.
        if reference["reply_only_mismatch"] or reference["sender_lost_progress"]:
            billing["action"] = "request_recipient_and_ack_history"
        action = "await_site_receipts"
        if ("device" in current["missing_receipts"] and resources["placement"]["training_return"]["lease"] == "released"
                and resources["trial"]["admission"]["mode"] == "hold"):
            action = "review_returned_slot"

    return dict(order=current, reference=reference, next_action=action), billing
