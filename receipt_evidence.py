"""Verify the retained two crash traces, then repeat with fresh local files and processes."""
import json
from pathlib import Path
from alarm_review import require,same
from cut_review import fingerprint
from receipt_restart_review import audit

KEY = "51442966131-1"
REV = "f198ce616d48844c25a24d2bca93996439cea95d"
PIN = "9a44990c5e9afaf1da1435320d577c0cdf43164b1418b6056b72a65964ae815f"
ARCHIVE = Path(__file__).with_name("examples")/("restart-receipts-"+KEY.split("-")[0]+".json")


def verified_archive():
    """Read both retained boundaries without launching a writer or opening a ledger."""
    data = json.loads(ARCHIVE.read_bytes())
    require(fingerprint(data)==PIN and (data["sha"],data["key"])==(REV,KEY),"different experiment")
    return data["result"],audit(data["result"])


def replay():
    from receipt_restart import trial
    _,expected = verified_archive()
    require(same(expected,audit(trial())),"different receipt decisions")
    return expected


if __name__=="__main__":
    print(json.dumps(replay(),sort_keys=True))
