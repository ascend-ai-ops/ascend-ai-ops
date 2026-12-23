"""A single isolated four-window arm. Only receives the chosen mode."""
import json
import os
from pathlib import Path
import time
from holdout import schedule
from matrix_review import CELLS
from matrix_trial import run

if __name__=="__main__":
    case=os.environ["CASE"]
    seed=int(os.environ["SEED"])
    items=schedule(seed,case)
    order=[CELLS[i] for i in json.loads(os.environ["CELLS"])]
    data=run(order,items)
    data.update(case=case,seed=seed)
    path=Path("receipt.json")
    path.write_text(json.dumps(data))
    print(case,data["gc_mode"],len(data["runs"]))
