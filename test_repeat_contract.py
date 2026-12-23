from copy import deepcopy
from pathlib import Path
import unittest

from repeat_review import review


class NumericalTests(unittest.TestCase):
    def test_equal_seed_is_insufficient(self):
        baseline = dict(stages=[str(i)*64 for i in range(8)],generated="0"*64,
                        threads=1, options={},changed=0,max_abs=0,
                        evaluation=dict(version=7,digest="7"*64,expected_reward=.5))
        settings = {"native":{},"repeat":{},"aten":{"ATEN_CPU_CAPABILITY":"default"},
                    "mkl":{"MKL_CBWR":"COMPATIBLE"}}
        settings["both"]=dict(settings["aten"],**settings["mkl"])
        trials = {name:dict(deepcopy(baseline),options=options) for name,options in settings.items()}
        d = dict(machine="x86_64",mkl=True,commit="id",release=False,elements=9380,trials=trials)
        shards = dict(commit="id",continuous=baseline["evaluation"])
        trials["aten"]["generated"]="f"*64
        self.assertFalse(review(d,shards,"id")["aten"]["same_initial_draw"])
        trials["aten"]["stages"][0]="f"*64
        with self.assertRaises(ValueError):
            review(d,shards,"id")

    def test_reviewer_exit_status(self):
        workflow = Path(__file__).parent/".github/workflows/shards.yml"
        command, = [line for line in workflow.read_text().splitlines() if "repeat_review.py" in line]
        self.assertNotIn("|",command)
        self.assertIn("> repeat-summary.txt",command)

    def test_summary_pipelines(self):
        for p in (Path(__file__).parent/".github/workflows").glob("*.yml"):
            for step in p.read_text().split("\n      - "):
                if " | tee" in step:
                    self.assertTrue("shell: bash" in step or "pipefail" in step,p.name)
