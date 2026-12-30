"""Simulated supplemental receipts for the pinned order. No provider or customer calls."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import unittest

from cut_review import fingerprint
from fork_journal import head
from order_closeout import review

ROOT = Path(__file__).resolve().parent
ORDER = ROOT / "examples" / "order-52215406551"


def packet_for(resources, entries, network_due=0):
    """A paid training allocation, a retained volume and one metered network window."""
    archived = resources["resource_closeout"]
    target = archived["device_review"]["target"]
    basis = archived["compute_review"]["basis"]
    scope = dict(order=target["order"], run=target["run"], return_sha256=fingerprint(target))
    ids = dict(allocation_id="lab-allocation", node_id="lab-node", device_id="lab-device")
    assignment = dict(**ids, **{k: target[k] for k in ("order", "run", "boot", "owner", "epoch")})
    device = dict(**scope, **ids, state="released", receipt_id="return", network_due=network_due)
    window = dict(path="lab-route", start_ns=10, end_ns=50, bytes=100, due=network_due)
    network = dict(**scope, allocation_id=ids["allocation_id"], meter_id="link", clock_id="net",
                   tariff_id="lab-network", windows=[window])
    obj = dict(object_id="final", storage_epoch=1, bytes=100,
               **{k: target[k] for k in ("owner", "epoch", "step", "checkpoint_sha256")})
    volume = dict(**scope, volume=target["order"]["volume"], volume_id="vol", mount_id="mount",
                  filesystem_id="fs", catalog_generation=1, objects=[obj], clock_id="disk",
                  start_ns=50, end_ns=60, tariff_id="lab-store", due=0)
    disk = dict(volume, receipt_id="retained", retained_bytes=obj["bytes"], state="retained")
    allocation = dict(**ids, leases=[[row["owner"], row["epoch"]] for row in basis["leases"]],
                      start_ns=10, stop_ns=50, stop_receipt_id="stop", accrued=7, settled=7, settlement_id="paid")
    compute = dict(**scope, scope="managed_training", basis_sha256=fingerprint(basis),
                   release_receipt_id=device["receipt_id"], meter_id="cpu", clock_id="provider",
                   tariff_id="lab-compute", allocations=[allocation])
    billing = dict(order=target["order"], run=target["run"], compute=0, storage=0, network=network_due,
                   storage_receipt_sha256=fingerprint(disk), network_receipt=dict(network, receipt_id="traffic"),
                   compute_receipt=dict(compute, receipt_id="compute"))
    rows = [dict(receipt_id=f"original-{i}", entry=row) for i, row in enumerate(entries, 1)]
    witness = dict(**scope, meter_sha256=basis["meter_sha256"], head=head(rows))
    return dict(independent=dict(assignment=assignment, network=network, volume=volume,
                                 compute=compute, recipient=witness),
                receipts=dict(device=device, storage=disk, billing=billing, recipient=rows))


def sender_attempt(originals, phase, delivery, delta):
    pos = min(delivery, 6)
    row = originals[pos-1]
    reply = None if delta is None else dict(receipt_id=row["receipt_id"], position=pos,
                                           result="inserted" if delta else "duplicate", delta=delta)
    line = row["entry"]["line"]
    return dict(run=line["run"], phase=phase, event=line["event"], delivery=delivery, reply=reply)


def add_sender(packet, frozen, first, retry):
    independent, receipts = packet["independent"], packet["receipts"]
    originals = receipts["recipient"]
    history = [sender_attempt(originals, phase, delivery, delta) for phase, delivery, delta in
               (("before", 5, first), ("after", 5, retry), ("after", 6, -1), ("after", 7, 0))]
    receipts["sender"] = history
    independent["sender"] = dict(independent["recipient"], head=head(history), recipient_head=head(originals),
                                 sender_before=head(originals[:5 if first else 4]),
                                 sender_restored=head(originals[:4]), recipient_at_freeze=head(originals[:frozen]))
    return history


def work_order_packet(order, resources, ticket=None, *, omit_prior=False):
    """Synthetic original and independent observations, never inputs to the decision archive."""
    lookup = resources["tool_review"]["recipient_lookup"]
    run, scope = lookup["run"], ["blue", "train-1", 1]
    repair = ["blue", "train-1", "repair", 1, "v1", "lab-device", run]
    prior = ["blue", "train-1", "prior", 1, "v1", "valve", run]
    store, instance = "a"*32, "b"*64
    registration = dict(store=store, instance=instance, run=run, scope=scope,
                        boot=resources["source"]["boot"], registered_ns=order["states"][0]["at"]-1,
                        batch_sha256=fingerprint([prior, repair]))
    rows = [["prior", fingerprint(prior), 1], ["repair", fingerprint(repair), ticket]]
    if omit_prior:
        rows.pop(0)
    seal = fingerprint([store, scope, rows])
    witness = dict(request=dict(lookup_sha256=fingerprint(lookup), order=repair), registration=registration,
                   first_seal=dict(registration_sha256=fingerprint(registration), instance=instance, seal=seal))
    manifest = dict(store=store, scope=scope, rows=rows, seal=seal)
    probe = dict(store=store, order=repair.copy(), seal=seal, ticket=ticket,
                 status="absent" if ticket is None else "present")
    return dict(independent=dict(work_order=witness), receipts=dict(work_order=dict(manifest=manifest, probe=probe)))


class BusinessCloseout(unittest.TestCase):
    def closeout(self, packet):
        run = subprocess.run([sys.executable, "-B", str(ROOT / "operator_entry.py"), "closeout"],
                             input=json.dumps(packet), capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        return json.loads(run.stdout)

    def test_work_order_evidence(self):
        order = json.loads((ORDER / "order.json").read_bytes())
        resources = json.loads((ORDER / "decision.json").read_bytes())["resources"]
        tools = resources["tool_review"]

        def held(result, status, action):
            work = result["work_order"]
            self.assertEqual((work["status"], work["next_action"]), (status, action))
            self.assertIn("unresolved_work_order", result["blockers"])
            self.assertEqual(result["decision"], "hold")
            self.assertIsNone(work["work_order_decision"])
            self.assertFalse(any(work[k] for k in ("authenticity_verified", "resend_allowed", "cancel_allowed",
                                                   "post_allowed", "release")))
            self.assertFalse(result["release"] or result["resend_allowed"])
            if status in ("unknown", "dispute"):
                self.assertIsNone(work["proved_absent"])
                self.assertIsNone(work["ticket"])
            return work

        packet = work_order_packet(order, resources)
        result = self.closeout(packet)
        self.assertFalse(result["live_authority"])
        self.assertEqual(result["next_action"], "review_work_order_absence")
        absent = held(result, "absent", "review_work_order_absence")
        self.assertIs(absent["proved_absent"], True)
        self.assertEqual(absent["duty_handoff_sha256"], fingerprint(tools["duty_handoff"]))
        self.assertEqual(absent["request_sha256"], fingerprint(packet["independent"]["work_order"]["request"]["order"]))
        found = held(review(order, resources, work_order_packet(order, resources, 4)),
                     "present", "review_existing_ticket")
        self.assertEqual((found["ticket"], found["asset"], found["proved_absent"]), (4, "lab-device", False))

        # Neither matched meter receipts nor the recorded alert review resolve repair.
        paid = review(order, resources, packet_for(resources, order["order"]["meter"][:6]))
        self.assertEqual(paid["recipient"]["decision"], "matched")
        pending = held(paid, "unknown", "obtain_original_recipient_evidence")
        self.assertEqual(pending["missing"], tools["recipient_lookup"]["missing"])
        blind = deepcopy(packet)
        blind["receipts"]["work_order"]["probe"] = dict(status="no_reply")
        held(review(order, resources, blind), "unknown", "obtain_matching_recipient_probe")
        held(review(order, resources, dict(independent={}, receipts=packet["receipts"])),
             "unknown", "obtain_original_recipient_evidence")

        # A self-consistent seal cannot borrow the west ticket or omit prior.
        invalid = [work_order_packet(order, resources, 2), work_order_packet(order, resources, omit_prior=True)]
        conflicting = work_order_packet(order, resources, 4)
        conflicting["receipts"]["work_order"]["probe"].update(status="absent", ticket=None)
        invalid.append(conflicting)
        for part, changes in (("first_seal", dict(instance="c"*64)),
                              ("registration", dict(registered_ns=order["states"][0]["at"])),
                              ("request", dict(lookup_sha256=fingerprint(tools["duty_handoff"])))):
            bad = deepcopy(packet)
            bad["independent"]["work_order"][part].update(changes)
            invalid.append(bad)
        for i, value in ((1, "west"), (3, 5), (4, "v2"), (5, "other-asset"), (6, "another-run")):
            bad = deepcopy(packet)
            bad["receipts"]["work_order"]["probe"]["order"][i] = value
            invalid.append(bad)
        for bad in invalid:
            result = review(order, resources, bad)
            self.assertEqual(result["next_action"], "resolve_work_order_dispute")
            held(result, "dispute", "resolve_work_order_dispute")

    def test_external_invoice_basis(self):
        order = json.loads((ORDER / "order.json").read_bytes())
        resources = json.loads((ORDER / "decision.json").read_bytes())["resources"]
        packet = packet_for(resources, order["order"]["meter"][:6])
        add_sender(packet, frozen=5, first=1, retry=0)
        independent, receipts = packet["independent"], packet["receipts"]
        scope = resources["resource_closeout"]["consistency"]["scope"]
        independent["invoice"], receipts["invoice"] = {}, {}

        def attach(kind, unit, source, items):
            common = dict(scope, unit=unit, terms_id="lab-terms", acceptance_id="lab-accept-"+kind)
            acceptance = dict(common, source=source, items=items)
            independent["invoice"][kind] = acceptance
            receipts["invoice"][kind] = dict(common, line_id="lab-line-"+kind, acceptance_sha256=fingerprint(acceptance),
                                             units=sum(row["accepted"] for row in items))

        correction = dict(recipient_head=independent["recipient"]["head"], sender_head=independent["sender"]["head"],
                          reversed_receipt="original-3", replacement_receipt="original-5", reversal_receipt="original-6",
                          replacement_returned=1, reversal_delta=-1, duplicate_delta=0)
        attach("training", "accepted_checkpoint", correction,
               [dict(event=c["event"], receipt_id=f"original-{pos}", checkpoint_sha256=c["checkpoint_sha256"],
                     accepted=pos in (4, 5)) for c, pos in zip(resources["training_review"]["charges"], (1, 2, 5, 4))])
        attach("online", "accepted_batch", dict(scope="local-ray-client", model=resources["workload"]["inference"]["model"]),
               [dict(batch=i, delivery_sha256=digest, accepted=i in (0, 1, 223))
                for i, digest, _, _ in order["inference"]["bills"]])
        result = self.closeout(packet)
        basis = result["external_invoice_basis"]
        self.assertEqual(basis["review_mode"], "offline_synthetic_order")
        self.assertEqual(basis["decision"], "matched")
        self.assertEqual((basis["training"]["accepted_units"], basis["online"]["accepted_units"]), (2, 3))
        self.assertEqual(result["blockers"], ["external_invoice", "unresolved_work_order"])
        self.assertIsNone(basis["external_billable_units"])
        self.assertIsNone(basis["receivable_amount"])
        self.assertEqual(result["decision"], "hold")
        self.assertFalse(basis["invoice_allowed"] or basis["collection_allowed"] or result["release"]
                         or result["resend_allowed"] or result["live_authority"])

        # Even a new statement digest cannot revive a reversed attempt or count a replay.
        for kind, index, change in (("training", 2, dict(receipt_id="original-3", event="step-3")),
                                    ("online", 223, independent["invoice"]["online"]["items"][0])):
            bad = deepcopy(packet)
            evidence = bad["independent"]["invoice"][kind]
            evidence["items"][index].update(change)
            bad["receipts"]["invoice"][kind]["acceptance_sha256"] = fingerprint(evidence)
            disputed = review(order, resources, bad)
            self.assertEqual(disputed["next_action"], "resolve_invoice_dispute")
            self.assertIsNone(disputed["external_invoice_basis"][kind]["accepted_units"])
        bad = deepcopy(packet)
        bad["receipts"]["invoice"]["online"]["units"] = 896
        bad["receipts"]["invoice"]["training"]["run"] = "another-run"
        disputed = review(order, resources, bad)["external_invoice_basis"]
        self.assertTrue(disputed["training"]["conflicts"] and disputed["online"]["conflicts"])

        add_sender(packet, frozen=5, first=None, retry=0)
        gap = review(order, resources, packet)
        self.assertEqual(gap["next_action"], "resolve_sender_ack_gap")
        self.assertIsNone(gap["external_invoice_basis"]["training"]["accepted_units"])
        self.assertEqual(gap["external_invoice_basis"]["online"]["accepted_units"], 3)
        independent["recipient"]["run"] = "another-run"
        self.assertEqual(review(order, resources, packet)["next_action"], "resolve_recipient_dispute")

    def test_sender_ack_history(self):
        order = json.loads((ORDER / "order.json").read_bytes())
        resources = json.loads((ORDER / "decision.json").read_bytes())["resources"]
        packet = packet_for(resources, order["order"]["meter"][:6])
        independent, receipts = packet["independent"], packet["receipts"]
        originals = receipts["recipient"]

        for expected, frozen, first, retry in (("before_commit", 4, None, 1), ("reply_lost", 5, None, 0),
                                               ("confirmed_before_rollback", 5, 1, 0)):
            history = add_sender(packet, frozen, first, retry)
            result = self.closeout(packet) if expected == "reply_lost" else review(order, resources, packet)
            sender = result["sender"]
            self.assertEqual(sender["interruption"], expected)
            self.assertEqual(result["recipient"]["recipient_net"], 4)
            self.assertEqual(result["decision"], "hold")
            self.assertFalse(result["resend_allowed"] or result["release"])
            if expected == "reply_lost":
                self.assertEqual((sender["replacement_returned"], sender["reply_only_net"], sender["confirmation_gap"]),
                                 (0, 3, 1))
                self.assertEqual(result["next_action"], "resolve_sender_ack_gap")
            else:
                self.assertEqual((sender["replacement_returned"], sender["reply_only_net"]), (1, 4))
                self.assertEqual(result["blockers"], ["external_invoice", "unresolved_work_order"])

        independent["sender"]["sender_before"] = head(originals[:4])
        conflict = review(order, resources, packet)
        self.assertEqual(conflict["sender"]["conflicts"], ["sender_witness"])
        independent["sender"]["sender_before"] = head(originals[:5])
        # Even a freshly witnessed transcript cannot move or re-credit an original receipt.
        original, retry, credit, again = history
        for rows in ([dict(original, run="52092437509-1"), retry, credit, again],
                     [original, sender_attempt(originals, "after", 5, 1), credit, again],
                     [original, retry, credit, dict(again, reply=dict(again["reply"], receipt_id="original-5"))],
                     [original, retry, credit, sender_attempt(originals, "after", 7, -1)],
                     [original, retry, again, credit], [retry, credit, again]):
            receipts["sender"] = rows
            independent["sender"]["head"] = head(rows)
            disputed = review(order, resources, packet)
            self.assertEqual(disputed["next_action"], "resolve_sender_dispute")
            self.assertIsNone(disputed["sender"]["replacement_returned"])
            self.assertEqual(disputed["recipient"]["recipient_net"], 4)

    def test_provider_and_recipient(self):
        order = json.loads((ORDER / "order.json").read_bytes())
        resources = json.loads((ORDER / "decision.json").read_bytes())["resources"]
        meter = order["order"]["meter"]
        # Same net amount, but original step 3 is still attributed to the interrupted trainer.
        packet = packet_for(resources, meter[:4])
        short = self.closeout(packet)
        self.assertIs(short["provider"]["zero_balance"], True)
        self.assertEqual(short["recipient"]["recipient_net"], 4)
        self.assertEqual(short["recipient"]["pending_events"], ["replacement", "cancel"])
        self.assertEqual(short["recipient"]["next_query"]["deliveries"], [5])
        self.assertEqual(short["decision"], "hold")
        self.assertFalse(short["live_authority"] or short["resend_allowed"] or short["release"])

        paid = review(order, resources, packet_for(resources, meter[:6]))
        self.assertEqual(paid["recipient"]["recipient_net"], 4)
        self.assertEqual(paid["recipient"]["decision"], "matched")
        self.assertEqual(paid["recipient"]["original_receipts"], {"replacement": "original-5", "cancel": "original-6"})
        self.assertEqual(paid["blockers"], ["sender_ack_history", "external_invoice", "unresolved_work_order"])
        self.assertEqual(paid["decision"], "hold")
        due = review(order, resources, packet_for(resources, meter[:5], network_due=1))
        self.assertEqual(due["provider"]["status"], "matched")
        self.assertIs(due["provider"]["zero_balance"], False)
        self.assertEqual(due["recipient"]["next_query"]["deliveries"], [6, 7])
        self.assertEqual(due["next_action"], "review_outstanding_charges")

        foreign = packet_for(resources, meter[:6])
        foreign["independent"]["recipient"]["run"] = "52092437509-1"
        for invalid in (foreign, packet_for(resources, meter[:3]), packet_for(resources, meter),
                        packet_for(resources, meter[:4] + meter[5:6])):
            disputed = review(order, resources, invalid)
            self.assertTrue(disputed["provider"]["zero_balance"])
            self.assertIsNone(disputed["recipient"]["recipient_net"])
            self.assertIsNone(disputed["recipient"]["next_query"])
            self.assertEqual(disputed["next_action"], "resolve_recipient_dispute")
