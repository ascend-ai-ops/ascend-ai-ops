"""Run the control replicates before the comparison in a single CPU container."""
import json
import multiprocessing as mp
import os
from pathlib import Path
import torch

from clock_trial import trainer, trial
from noise_review import AA, TEST, assess, calibrate, split
from pressure import schedule


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    bus = ctx.Array("q", 3)
    proc = ctx.Process(target=trainer, args=(child, bus, AA+TEST))
    proc.start()
    child.close()
    try:
        aa = trial(parent, bus, AA, schedule("compressed"))["runs"]
        limits = calibrate(aa)
        print("FROZEN", json.dumps(limits), flush=True)
        experiments = trial(parent, bus, TEST, split(), limits["target"])["runs"]
        proc.join(15)
        if proc.exitcode != 0:
            raise RuntimeError("trainer failed")
        report = dict(schema="noise/v1", commit=os.getenv("GITHUB_SHA", "local"),
                      torch=torch.__version__, aa=aa, limits=limits,
                      comparison=experiments, auto_promote=False)
        result = assess(report)
        Path("clock.json").write_text(json.dumps(report))
        print("EVIDENCE", json.dumps(result))
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
