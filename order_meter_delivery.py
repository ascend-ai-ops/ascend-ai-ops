"""Reconcile a separate delivery drill while keeping the order's receipt inquiry open."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from alarm_review import require, same
from cut_review import fingerprint
from delivery_book import initialize_invoice, reconcile
from delivery_review import audit
from order_meter_path import pending_read
from recovery_orders import read_pinned
from rewind_review import ORIGINAL
from window_review import PIN as PATH_PIN, REV as PATH_REV, RUN as PATH_RUN

RUN = "51308475342"
REV = "08d90794f810675035d99660ac76ca1fe3c25719"
PIN = "ac35885ecca7e261dee77645460e2df85c7b6768d7900f457c56eb4a4fad128f"


def pending_delivery(order, resources):
    current, request = pending_read(order, resources)
    bill = resources["resource_closeout"]["billing_review"]
    publication = bill["publication_queries"]
    event = request["event"]
    credit = bill["volume_lookup"]["blocked_until_confirmed"]
    require(same(current, resources["meter_path"]["order"]) and same(request, bill["read_request"])
            and request["run"].split("-")[0] != RUN and current["read_allowed"] is False
            and publication[credit]["requires_receipt"] == event
            and bill["pending_events"] == [event, credit] and bill["external_billable_units"] is None,
            "unbound delivery inquiry")
    # Local outbox positions identify the events to investigate, never a remote tracking number.
    lookup = dict(run=request["run"], read_request_sha256=fingerprint(request), event=event,
                  local_deliveries=publication[event]["deliveries"], deferred_event=credit,
                  deferred_local_deliveries=publication[credit]["deliveries"],
                  missing=["issued_tracking", "endpoint_consumption", "client_readback", "invoice_history"],
                  decision=bill["decision"])
    return dict(**current, durable_copies=None, external_billable_units=bill["external_billable_units"]), lookup


def replay(path):
    data = json.loads(read_pinned(RUN, {"delivery": PIN})["delivery"])
    checked = audit(data, REV, RUN)
    digest, size = path["archive_sha256"], path["archive_bytes"]
    require(path["source"] == dict(run=PATH_RUN, revision=PATH_REV, archive_sha256=PATH_PIN)
            and path["status"] == "verified_isolated_cpu_replay" and path["release"] is False
            and path["durable_copies"] is None and path["complete_responses"] > 0
            and (path["archive_run"], digest) == (ORIGINAL[0], ORIGINAL[2])
            and all(row["expected"] == digest and row["size"] == size for row in data["orders"]),
            "different meter delivery source")

    # Replay only the verified receipt metadata. No file transfer or reconstruction of lost copies.
    with TemporaryDirectory() as root:
        invoice = Path(root) / "invoice.db"
        initialize_invoice(invoice)
        rounds = [reconcile(invoice, data["orders"], data["grants"], data["endpoint"]) for _ in range(2)]
    require(same(rounds, data["rounds"]), "delivery settlement differs from audited rounds")
    first, again = rounds
    receipts = []
    for i, row in enumerate(data["orders"]):
        attempt, retry = data["requests"][i]
        stored = row["stored"]
        receipts.append(dict(seq=row["seq"], tracking=row["tracking"], fault=attempt["fault"],
                             grant=data["endpoint"]["grants"][i][3], reply=attempt["reply"],
                             client_exit=attempt["client"], retry=retry["reply"],
                             readback_bytes=stored["size"] if stored else None,
                             first=first["actions"][i][1], replay=again["actions"][i][1]))
    copies = sum(r["readback_bytes"] is not None for r in receipts)
    posts = len(first["posted"])
    require(copies == posts == checked["complete"]
            and len(again["posted"]) - posts == checked["new_on_replay"], "delivery totals")
    return dict(status="verified_isolated_cpu_replay", archive_run=path["archive_run"],
                archive_sha256=digest, archive_bytes=size, receipts=receipts,
                first_posts=posts, overcount_if_charged_on_use=checked["consumed"] - posts,
                application_receipts=None, **checked)


def review(order, resources):
    current, lookup = pending_delivery(order, resources)
    reference = dict(source=dict(run=RUN, revision=REV, archive_sha256=PIN), release=False)
    try:
        reference.update(replay(resources["meter_path"]["reference"]))
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_meter_delivery_archive"
    else:
        action = ("review_meter_file_identity" if reference["complete"] and reference["application_receipts"] is None
                  else "await_site_receipts")
    return dict(order=current, reference=reference, next_action=action), lookup
