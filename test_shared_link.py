from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from shared_link import CHUNK, transfer


class PacketScheduling(unittest.TestCase):
    def test_replica(self):
        raw = bytes(range(256))*200
        with TemporaryDirectory() as folder:
            for mode,order in (("fifo","DDDDA"),("priority","DADDD")):
                file = Path(folder)/mode
                replies = []
                record = transfer(raw,file,"frame-2",mode,replies.append,0)
                self.assertEqual(file.read_bytes(),raw)
                self.assertEqual(replies,["frame-2"])
                self.assertEqual("".join(p[0] for p in record["packets"]),order)
                self.assertEqual(record["packets"][0][1],CHUNK)

    def test_only_alarm(self):
        with TemporaryDirectory() as folder:
            file = Path(folder)/"no-write"
            r = transfer(b"",file,"hold","priority",str)
            self.assertEqual(r["response"],"hold")
            self.assertFalse(file.exists())

    def test_quantum_at_boundaries(self):
        from shared_link import block_size
        for delay,expected in [(36,16384),(100,16384),(101,8192),(200,8192),(201,4096),(400,4096)]:
            self.assertEqual(block_size("bounded",delay*1_000_000),expected)
            self.assertEqual(block_size("priority",delay*1_000_000),16384)
        for delay in (None,True,-1,400_000_001):
            with self.assertRaises(ValueError):
                block_size("bounded",delay)
