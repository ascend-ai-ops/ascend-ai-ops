"""Run alternating full-prefix and last-query prediction at the approved CPU quota."""
import json
import os
from pathlib import Path

from rollback_cross import execute


if __name__=="__main__":
    result = execute(int(os.environ["SEED"]),json.loads(os.environ["ROLLBACK"]),decoder_pair=True)
    result["ray"] = os.environ["RAY_REV"]
    Path("query.json").write_text(json.dumps(result,separators=(",",":")))
