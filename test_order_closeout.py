"""Simulated supplemental receipts for the pinned order. No provider or customer calls."""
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


class BusinessCloseout(unittest.TestCase):
    def closeout(self, packet):
        run = subprocess.run([sys.executable, "-B", str(ROOT / "operator_entry.py"), "closeout"],
                             input=json.dumps(packet), capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        return json.loads(run.stdout)

    def test_sender_ack_history(self):
        order = json.loads((ORDER / "order.json").read_bytes())
        resources = json.loads((ORDER / "decision.json").read_bytes())["resources"]
        packet = packet_for(resources, order["order"]["meter"][:6])
        independent, receipts = packet["independent"], packet["receipts"]
        originals = receipts["recipient"]

        def attempt(phase, delivery, delta):
            pos = min(delivery, 6)
            row = originals[pos-1]
            reply = None if delta is None else dict(receipt_id=row["receipt_id"], position=pos,
                                                   result="inserted" if delta else "duplicate", delta=delta)
            return dict(run=order["order"]["run"], phase=phase, event=row["entry"]["line"]["event"],
                        delivery=delivery, reply=reply)

        for expected, frozen, first, retry in (("before_commit", 4, None, 1), ("reply_lost", 5, None, 0),
                                               ("confirmed_before_rollback", 5, 1, 0)):
            history = [attempt("before", 5, first), attempt("after", 5, retry),
                       attempt("after", 6, -1), attempt("after", 7, 0)]
            receipts["sender"] = history
            independent["sender"] = dict(independent["recipient"], head=head(history), recipient_head=head(originals),
                                         sender_before=head(originals[:5 if first else 4]),
                                         sender_restored=head(originals[:4]), recipient_at_freeze=head(originals[:frozen]))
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
                     [original, attempt("after", 5, 1), credit, again],
                     [original, retry, credit, dict(again, reply=dict(again["reply"], receipt_id="original-5"))],
                     [original, retry, credit, attempt("after", 7, -1)],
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
