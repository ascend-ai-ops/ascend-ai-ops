from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from recipient_book import Book,digest


class ReceiptBook(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/"state"
        self.store = "1"*32
        self.order = ["blue","desk","abc",1,"stable","pump","output"]
        self.db = Book(self.path,"job",True)
        self.addCleanup(self.db.close)
        self.db.begin(self.store,[self.order],"a"*64)

    def fixture(self,ticket):
        scope = ["blue","desk",self.order[3]]
        rows = [["abc",digest(self.order),ticket]]
        seal = digest([self.store,scope,rows])
        return (dict(scope=scope,rows=rows,store=self.store,seal=seal),
                dict(store=self.store,order=self.order,ticket=ticket,seal=seal,
                     status="absent" if ticket is None else "present"))

    def test_pending_until_fenced(self):
        self.db.claim(1,"abc")
        cut,evidence = self.fixture(3)
        self.assertEqual(self.db.observe(1,"abc",evidence),"hold")
        with self.assertRaises(ValueError):
            self.db.seal(1,dict(cut,rows=[]),"a"*64)
        self.db.seal(1,cut,"a"*64)
        for value in (dict(status="unavailable"),dict(evidence,store="other"),dict(evidence,seal=None)):
            self.assertEqual(self.db.observe(1,"abc",value),"hold")
        self.assertEqual(self.db.observe(1,"abc",evidence),"posted")
        self.assertEqual(self.db.observe(1,"abc",evidence),"duplicate")
        self.assertEqual(self.db.observe(1,"abc",dict(evidence,ticket=1)),"dispute")
        self.assertEqual(len(self.db.snapshot()["units"]),1)

    def test_conflict_after_approval(self):
        self.db.claim(1,"abc")
        manifest,proof = self.fixture(None)
        self.db.seal(1,manifest,"a"*64)
        self.assertEqual(self.db.observe(1,"abc",proof),"absent")
        next_order = [*self.order[:3],2,*self.order[4:]]
        with self.assertRaises(ValueError):
            self.db.begin("2"*32,[next_order],"b"*64)
        self.assertEqual(self.db.decide("abc",1,proof["seal"],"vote","retry","ops","owner"),"approved")
        self.db.begin("2"*32,[next_order],"b"*64)
        self.assertEqual(self.db.observe(1,"abc",dict(proof,ticket=1,status="present")),"dispute")
        self.assertIsNone(self.db.claim(2,"abc"))

    def test_approval_lost_after_claim_retains_ticket_without_posting(self):
        self.db.claim(1,"abc")
        first,absent = self.fixture(None)
        self.assertTrue(self.db.seal(1,first,"a"*64))
        self.assertEqual(self.db.observe(1,"abc",absent),"absent")
        self.assertEqual(self.db.decide("abc",1,first["seal"],"vote","retry","ops","owner"),"approved")
        self.order = [*self.order[:3],2,*self.order[4:]]
        self.store = "2"*32
        self.db.begin(self.store,[self.order],"b"*64)
        self.assertEqual(self.db.claim(2,"abc"),[self.store,self.order])
        with self.db.db:
            self.db.db.execute("DELETE FROM review WHERE id='abc'")
        second,present = self.fixture(1)
        with closing(Book(self.path,"job")) as recovered:
            self.assertTrue(recovered.seal(2,second,"b"*64))
            self.assertEqual(recovered.observe(2,"abc",present),"dispute")
            self.assertIn(["abc",2,"dispute",1],recovered.snapshot()["phases"])
            self.assertEqual(recovered.snapshot()["units"],[])
            self.assertIsNone(recovered.claim(2,"abc"))

    def test_single_claim(self):
        def claim(_):
            with closing(Book(self.path,"job")) as db:
                return db.claim(1,"abc")
        with ThreadPoolExecutor(4) as pool:
            issued = [g for g in pool.map(claim,range(12)) if g]
        self.assertEqual(issued,[[self.store,self.order]])
        with self.assertRaises(ValueError):
            Book(self.path,"wrong")

    def test_unclaimed_service(self):
        self.assertIsNone(self.db.claim(2,"abc"))
        with self.assertRaises(ValueError):
            self.db.seal(1,self.fixture(1)[0],"a"*64)
        self.assertEqual(self.db.snapshot()["grants"][0][-1],None)

    def test_copy_cannot_originate_a_negative(self):
        self.db.claim(1,"abc")
        old,missing = self.fixture(None)
        self.assertFalse(self.db.seal(1,old,"b"*64))
        self.assertEqual(self.db.observe(1,"abc",missing),"hold")
        self.assertEqual(self.db.decide("abc",1,old["seal"],"vote","retry","ops","owner"),"denied")
        current,present = self.fixture(1)
        self.assertTrue(self.db.seal(1,current,"a"*64))
        with self.assertRaises(ValueError):
            self.db.seal(1,old,"b"*64)
        self.assertTrue(self.db.seal(1,current,"c"*64))
        self.assertEqual(self.db.observe(1,"abc",present),"posted")
