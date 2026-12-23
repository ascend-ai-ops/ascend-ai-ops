from unittest import TestCase
from unittest.mock import patch

from command_review import check_trace
from command_reuse import Window


class Frame:
    dtype,shape = "int64",(16,4)

    def __init__(self,value):
        self.value = value

    def tobytes(self):
        return bytes([self.value])


class PredictionReuse(TestCase):
    def issue(self,*,tenant=1,revision=0,value=3,delay=1000):
        cache = Window(lambda x:[x.value],[],0,True)
        with patch("command_reuse.time.monotonic_ns",side_effect=[10,delay]):
            original = cache.predict(Frame(3),0,0,1,False,1,0)
            original.clear()
            result = cache.predict(Frame(value),1,500,1,True,tenant,revision)
        self.assertEqual(result,[value])
        return cache.events[-1][1]

    def test_scoped_retry_and_expiry(self):
        self.assertEqual(self.issue(),0)
        for kwargs in [dict(tenant=0),dict(value=2),dict(revision=1),dict(delay=20_000_000)]:
            self.assertEqual(self.issue(**kwargs),-1)

    def test_reviewer_rejects_revoked_reuse(self):
        items = [[0,5,1,False],[100,5,1,True]]
        events = [[5,-1,1,5],[110,0,0,5]]
        rows = [[0,1,10,[1]],[100,101,120,[1]]]
        self.assertRaises(ValueError,check_trace,items,events,rows,"reuse")
        events[1][1] = -1
        self.assertEqual(check_trace(items,events,rows,"reuse")["calls"],2)

    def test_lost_reply_does_not_reset_original_deadline(self):
        from retry_delivery import deliveries
        items = [[0,5,1,False],[4_000_000,5,1,True]]
        rows = [[0,1,2,[1]],[4_000_000,4_000_010,20_000_001,[1]]]
        result = deliveries(items,rows)
        self.assertEqual((result["timely"],result["protected"],result["missing"]),(0,[],[5]))
        rows[1][2] -= 1
        self.assertEqual(deliveries(items,rows)["retried_on_time"],1)
        items[1][2] = 0
        self.assertRaises(ValueError,deliveries,items,rows)

    def test_dtype_object_cannot_collapse_equal_display_names(self):
        from command_reuse import key
        class Type:
            def __str__(self):
                return "same"
        a,b = Frame(1),Frame(1)
        a.dtype,b.dtype = Type(),Type()
        self.assertEqual(key(a,0,False),key(b,0,False))
        self.assertNotEqual(key(a,0,True),key(b,0,True))

    def test_first_holdout_retains_cost_vetoes(self):
        from retry_delivery import audit
        import json
        from pathlib import Path
        result = audit(json.loads(Path("examples/commands-51445656813.json").read_bytes()))
        self.assertEqual(len(result["original_veto"]),5)
        self.assertFalse(result["retest"])

    def test_rotated_archive_and_ignored_replies(self):
        from command_evidence import load,replay
        from command_review import rotated
        summary = replay()
        self.assertFalse(summary["release"])
        self.assertEqual(len(summary["summary"]),4)
        _,trial = load()
        samples = trial["samples"]
        arm, = [s["receipt"] for s in samples["A"]["trials"] if s["receipt"]["mode"]=="native"]
        arm["events"][0][0][1] = 0
        self.assertRaisesRegex(ValueError,"cross-scope",rotated,samples,trial["rev"],trial["key"])
