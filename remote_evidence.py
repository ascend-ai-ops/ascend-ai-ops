"""Offline audit of the traces from all four runners."""
import json
from pathlib import Path

from alarm_review import require,same
from cut_review import fingerprint
from remote_post_review import audit

KEY = "51444706161-1"
REV = "6c57b4b6ebd57939c425ed6b274e5ecc0ed9c11b"
PIN = "7c94bce5b96b8399de0c2c4c8811d9f98adf40692677cf1f4e72069d593dc589"
ARCHIVE = Path(__file__).with_name("examples")/("remote-post-"+KEY.split("-")[0]+".json")


def verified_archive():
    """Expose the message chain only after verifying its source and independent review."""
    data = json.loads(ARCHIVE.read_bytes())
    require(fingerprint(data)==PIN and (data["rev"],data["key"])==(REV,KEY),"wrong exchange")
    report = audit(data["order"],data["messages"],data["rev"],data["key"],data["reviewer"])
    require(same(data["result"],report),"changed remote decision")
    return data,report


def replay():
    return verified_archive()[1]


if __name__=="__main__":
    print(json.dumps(replay(),sort_keys=True))
