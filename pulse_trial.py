"""Linux cgroup v2 experiment. Both workers keep the same container quota."""
import json
import multiprocessing as mp
import os
from pathlib import Path
import torch
from clock_trial import trainer, trial
from noise_review import AA, split, measurements, thresholds
from pulse_review import TEST, assess

ROOT = Path("/sys/fs/cgroup")


class Probe:
    def __init__(self):
        self.pool = sorted(os.sched_getaffinity(0))
        if len(self.pool) < 2:
            raise RuntimeError("need at least two logical CPUs to compare placement")

    def place(self, arm):
        os.sched_setaffinity(0, self.pool[:1] if arm == "pinned" else self.pool)
        return sorted(os.sched_getaffinity(0))

    def sample(self):
        stat = dict(s.split() for s in (ROOT / "cpu.stat").read_text().splitlines())
        return [int(stat[key]) for key in ("nr_throttled", "throttled_usec")]


if __name__ == "__main__":
    probe = Probe()
    quota = (ROOT / "cpu.max").read_text().split()
    if quota != ["10000", "10000"]:
        raise RuntimeError("unexpected quota")
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    bus = ctx.Array("q", 3)
    proc = ctx.Process(target=trainer, args=(child, bus, AA+TEST, probe))
    proc.start()
    child.close()
    try:
        aa = trial(parent, bus, AA, split(), probe=probe)["runs"]
        limits = thresholds(measurements(aa, AA, split()))
        print("FROZEN", json.dumps(limits), flush=True)
        rows = trial(parent, bus, TEST, split(), probe=probe)["runs"]
        proc.join(15)
        if proc.exitcode != 0:
            raise RuntimeError("trainer failed")
        report = dict(schema="pulse/v1", commit=os.environ["GITHUB_SHA"], torch=torch.__version__,
                      pool=probe.pool, quota=quota, aa=aa, limits=limits,
                      comparison=rows, auto_promote=False)
        result = assess(report)
        Path("clock.json").write_text(json.dumps(report))
        print("EVIDENCE", json.dumps(result))
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
