from tempfile import TemporaryDirectory
import unittest

from shards import describe, encode, Staging, SIZE


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.stage = Staging(directory.name, ["blue", "job"])
        self.scope = ["blue","job"]
        self.raw = b"x"*SIZE+b"y"
        self.m, self.parts = describe(self.scope, 1, 3, self.raw)
        self.assertEqual(self.stage.begin(self.m), "ready")

    def test_conflicts(self):
        for field, value, expected in (("epoch",0,"invalid"),("scope",["red","job"],"scope"),
                                       ("root","0"*64,"conflict"),("step",5,"step")):
            self.assertEqual(self.stage.begin(dict(self.m, **{field:value})), expected)
        self.assertEqual(self.stage.begin(self.m), "duplicate")
        for index in (-1, 2, False):
            self.assertEqual(self.stage.put(self.scope,1,3,index,""), "index")
        self.assertEqual(self.stage.put(self.scope,1,3,0,encode(self.parts[1])), "digest")
        with self.assertRaisesRegex(ValueError, "missing"):
            self.stage.assemble()

    def test_epoch_clears_files(self):
        for i in (1,0):
            self.assertEqual(self.stage.put(self.scope,1,3,i,encode(self.parts[i])), "stored")
        self.assertEqual(self.stage.assemble(), self.raw)
        self.assertEqual(self.stage.begin(dict(self.m, epoch=3)), "ready")
        self.assertEqual(self.stage.put(self.scope,1,3,1,encode(self.parts[1])), "epoch")
        with self.assertRaisesRegex(ValueError, "missing"):
            self.stage.assemble()

    def test_whole_object(self):
        self.assertEqual(self.stage.begin(dict(self.m, step=4, root="0"*64)), "ready")
        for i, part in enumerate(self.parts):
            self.stage.put(self.scope,1,4,i,encode(part))
        with self.assertRaisesRegex(ValueError, "root"):
            self.stage.assemble()
