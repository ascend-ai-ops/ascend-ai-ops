"""The parent warms both models in every container. Only timed arrivals differ."""
import os
from cpu_sharing import run_trial

if __name__=="__main__":
    i = int(os.environ["TRIAL"])
    mode = os.environ["MODE"]
    if i not in range(4) or mode not in ("training-only","free"):
        raise ValueError("invalid calibration")
    run_trial(mode,0,i>=2,training_only=mode=="training-only")
