import unittest
from copy import deepcopy

from alarm_reserve import CASES, Permit, alarms, observe, verify
from evening import replay, simulate, trace


class AlarmTests(unittest.TestCase):
    def test_permit_scope_and_ttl(self):
        for role in ("dedicated", "b"):
            self.assertFalse(Permit(role).grant("r", 1))
        p = Permit("a")
        self.assertTrue(p.grant("r", 1))
        for args in [("wrong", 9, alarms()), ("r", 10, alarms()),
                     ("r", 9, alarms()[:1]), ("r", 9, trace()[:2])]:
            self.assertFalse(p.consume(*args, 2))
        self.assertTrue(p.consume("r", 9, alarms(), 2))
        self.assertFalse(p.consume("r", 9, alarms(), 2))
        self.assertFalse(p.grant("r", 3))
        self.assertTrue(p.grant("r2", 3))
        self.assertFalse(p.consume("r2", 9, alarms(), 8))
        p.revoke()
        self.assertTrue(p.grant("r3", 10))
        p.revoke()
        self.assertFalse(p.consume("r3", 9, alarms(), 11))

    def test_identity_counter_and_challenge(self):
        ids = {"a": "x", "b": "y"}
        rows = [dict(role=k, actor=ids[k], calls=4, challenge="new") for k in ids]
        def check(samples, elapsed=.1):
            return observe(samples, ids, "new", dict(a=4, b=4), elapsed)
        self.assertTrue(check(rows))
        for samples in (rows[1:], rows[::-1], rows[:1]*2):
            self.assertFalse(check(samples))
        self.assertFalse(check(rows, 3))
        for change in [dict(challenge="old"), dict(actor="z"), dict(calls=5)]:
            self.assertFalse(check([{**rows[0], **change}, rows[1]]))

    def test_evidence_and_denial(self):
        base = simulate("closing")
        results = {}
        for name in CASES:
            permit = Permit("a")
            permit.grant(name, 0)
            if name != "authorized":
                permit.revoke()
            def backup(tick, waiting, receipts):
                if permit.consume(name, tick, alarms(), 1):
                    return [(j[0], True) for j in alarms()]
                return []
            row = replay("closing", trace(), lambda groups: [[(j[0], True) for j in g]
                         for g in groups], lambda t, c: t != 9, backup)
            results[name] = dict(fresh=name != "stale", granted=True, revoked=name=="revoked",
                                 accepted=name=="authorized", replayed=False, recovery_epochs=2,
                                 report=row)
        self.assertFalse(verify(results, base)["release"])
        for change in [dict(replayed=True), dict(recovery_epochs=1), dict(report=base)]:
            bad = deepcopy(results)
            bad["authorized"].update(change)
            with self.assertRaises(ValueError):
                verify(bad, base)
