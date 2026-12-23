"""Verify the retained two crash traces, then repeat with fresh local files and processes."""
import json
from pathlib import Path
from alarm_review import require,same
from cut_review import fingerprint
from receipt_restart import trial
from receipt_restart_review import audit


def replay():
    path = Path(__file__).with_name("examples")/"restart-receipts-51442966131.json"
    data = json.loads(path.read_bytes())
    require(fingerprint(data)=="9a44990c5e9afaf1da1435320d577c0cdf43164b1418b6056b72a65964ae815f"
            and data["sha"]=="f198ce616d48844c25a24d2bca93996439cea95d"
            and data["key"]=="51442966131-1","different experiment")
    expected = audit(data["result"])
    require(same(expected,audit(trial())),"different receipt decisions")
    return expected


if __name__=="__main__":
    print(json.dumps(replay(),sort_keys=True))
