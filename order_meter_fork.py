"""Reconcile a restored meter replica with its journal without promoting or sending."""
import json

from alarm_review import require, same
from cut_review import fingerprint
from file_identity import verified_bytes
from fork_journal import head, prefix, replay_deltas, snapshot
from meter_outbox import settlement
from meter_volume import Fenced
from order_meter_volume import PIN as VOLUME_PIN, RUN as VOLUME
from recovery_orders import ROOT
from rewind_review import ORIGINAL
from site_review import ARCHIVE_BYTES

RUN, REV, PIN = ORIGINAL
REPLAY_CONTRACT = "bytes"


def pending_history(order, resources):
    """Keep local delivery commitments separate from an independent journal position."""
    volume = resources["meter_volume"]
    current, proof = volume["order"], volume["reference"]
    local = resources["meter_rewind"]["order"]
    closeout = resources["resource_closeout"]
    bill = closeout["billing_review"]
    lookup = bill["volume_lookup"]
    candidate, = resources["placement"]["candidates"]
    network = candidate["dependencies"]["network"]
    meter = order["order"]["meter"]
    run = current["run"]
    require(run == order["order"]["run"] == bill["run"] == lookup["run"] == local["run"] == candidate["run"]
            and order["dispatch"]["scope"] == [lookup["tenant"], lookup["project"], run]
            and len({run.split("-")[0], RUN, VOLUME}) == 3
            and (proof["source"]["run"], proof["source"]["archive_sha256"]) == (VOLUME, VOLUME_PIN)
            and proof["status"] == "verified_isolated_cpu_replay" and proof["release"] is False
            and proof["recovered_credit"]["anchor_only"] == "pending"
            and current["decision"] == bill["decision"] == "hold" and resources["read_only"] is True
            and current["resend_allowed"] is current["promote_allowed"] is candidate["dependencies"]["apply"] is False
            and current["recipient_net"] is bill["recipient_net"] is local["independent_confirmation"] is None
            and closeout["status"] == "pending" and "billing" in closeout["missing_receipts"]
            and fingerprint(meter) == local["local_delivery_sha256"]
            and network["host_interfaces_up"] == resources["host"]["interfaces"].get("up", 0),
            "unbound replica review")

    charge, credit = bill["pending_events"]
    event = lookup["local_events"][credit]
    first = event["first"]
    visits = [first, *event["retries"]]
    require(charge == lookup["request_first"] and credit == lookup["blocked_until_confirmed"]
            and visits == bill["publication_queries"][credit]["deliveries"]
            and all(meter[i-1]["line"]["event"] == credit and fingerprint(meter[i-1]) == event["event_sha256"]
                    for i in visits), "unrelated credit retry")
    # A correct local balance can precede the last delivery. Bind each prefix to the raw order.
    positions = [p["deliveries"] for p in local["prefixes"] if p["status"] == "matched"
                 and p["first_delivery"] == first and p["net_units"] == current["local_net_units"]]
    require(positions == visits and positions[-1] == len(meter), "missing local retry history")
    query = dict(run=run, request_first=charge, compare_original_and_retries=credit,
                 matched_local_prefixes=[head(meter[:i]) for i in positions],
                 independent_head=local["independent_confirmation"], decision=bill["decision"])
    return dict(**current, host_interfaces_up=network["host_interfaces_up"],
                missing_path=network["unverified"], route=None), query


def catchup(data, confirmed):
    fork = data["fork"]
    rows = fork["records"]
    seed, lost = fork["seed"], fork["lost"]
    ready = fork["caught"][1][1]["head"]
    for marker in (seed, lost, ready):
        prefix(rows, marker)
    start, end = seed[0], ready[0]
    before = fork["inflight"]["head"]
    after = fork["held"][2]
    require(start < lost[0] < end == confirmed and fork["nodes"]["spare"]["start"] == seed
            and before == ready and fork["held"] == [ready]*3,
            "replica and journal did not reach the same boundary")
    main = rows[:end]
    deltas = replay_deltas(main)
    book = snapshot(main, RUN)
    require(all(m["run"] == RUN for _, _, m, _ in main) and None not in deltas
            and main[lost[0]-1][2]["units"] == -1 and deltas[lost[0]-1] == -1
            and same(main[lost[0]][2], main[lost[0]-1][2]) and deltas[lost[0]] == 0
            and same(book, fork["caught"][0][1]) and same(book, data["receiver"])
            and settlement(RUN, data["records"], book) == "matched"
            and sum(deltas) == sum(m["units"] for m in book["events"]), "unsettled replica")
    tail = [dict(position=i, event=msg["event"], step=msg["step"], result=status, delta=deltas[i-1])
            for i, (_, _, msg, status) in enumerate(main[start:], start+1)]
    return dict(restored=seed, lost_reply=lost[0], caught_up=ready, deliveries=tail,
                original_events=sum(item["result"] == "inserted" for item in tail),
                seed_net=sum(deltas[:start]), recovered_net_change=sum(deltas[start:]),
                new_journal_units_during_takeover=sum(deltas[before[0]:after[0]]),
                total_net=sum(deltas), unique_events=len(book["events"]), receiver_sha256=fingerprint(book))


def transfer(data, end):
    fork = data["fork"]
    rows = fork["records"]
    probe = fork["inflight"]["message"]["run"]
    old, new = fork["epochs"]
    require(probe != RUN and all(epoch == old and writer == fork["writers"][0] for epoch, writer, _, _ in rows[:end])
            and all(epoch == new and writer == fork["writers"][1] and msg["run"] == probe
                    for epoch, writer, msg, _ in rows[end:]), "unexpected writer or cross-run delivery")
    denied = {name: [code for code, _ in fork[name]] for name in ("early", "late", "stale", "offline")}
    main_book, probe_book = snapshot(rows, RUN), snapshot(rows, probe)
    probe_status = settlement(probe, data["records"], probe_book)
    require(fork["resume"]["point"] == "resumed" and denied["late"] == [503]
            and all(denied[k] == [503, 503] for k in ("early", "stale", "offline"))
            and fork["final"] == [head(rows[:end]), head(rows), head(rows)]
            and same(main_book, fork["online"][-1][1]) and same(main_book, data["receiver"])
            and same(probe_book, fork["online"][-2][1]) and probe_status == "disputed",
            "unfenced transition or leaked dispute")
    return dict(writer_epochs=[old, new], before_grant=denied["early"], inflight_write=denied["late"][0],
                old_writer=denied["stale"], disconnected=denied["offline"],
                offline_positions=[h[0] for h in fork["held"]], final_positions=[h[0] for h in fork["final"]],
                probe=dict(run=probe, responses=[r[0] for r in fork["online"][:3]], status=probe_status),
                main_unchanged=True)


def review(order, resources):
    current, query = pending_history(order, resources)
    # The rewind stage already ran fork_review.audit on this exact source. Reuse its pinned input.
    audited = resources["meter_rewind"]["reference"]
    reference = dict(source=dict(run=RUN, revision=REV, archive_sha256=PIN), release=False)
    try:
        require(audited["status"] == "verified_isolated_cpu_replay" and audited["release"] is False
                and audited["sources"].get(RUN) == dict(revision=REV, sha256=PIN), "unaudited fork source")
        # The local replay contract pins content only. No receiver identity is inferred.
        raw = verified_bytes(ROOT / f"fork-{RUN}.json", REPLAY_CONTRACT, ARCHIVE_BYTES, PIN)
        data = json.loads(raw)
        restored = catchup(data, audited["confirmed_deliveries"])
        transfer_result = transfer(data, restored["caught_up"][0])
        require(restored["total_net"] == audited["net_units"]
                and restored["unique_events"] == audited["unique_events"], "different baseline bill")
        reference.update(status="verified_isolated_cpu_replay", archive_bytes=len(raw),
                         catchup=restored, transfer=transfer_result)
    except (FileNotFoundError, ValueError, Fenced) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_meter_fork_archive"
    else:
        action = "review_meter_path" if current["missing_path"] else "await_site_receipts"
    return dict(order=current, reference=reference, next_action=action), query
