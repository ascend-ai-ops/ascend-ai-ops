"""Run only a frozen placement in a disposable container. Retired +12 runs are not allowed."""
import os
from cpu_sharing import run_trial


if __name__=="__main__":
    i,mode = int(os.environ["TRIAL"]),os.environ["MODE"]
    if i not in range(6) or mode not in ("free","nice","both"):
        raise ValueError("not an approved shadow test")
    run_trial(mode,6,i>=3)
