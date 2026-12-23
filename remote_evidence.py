"""Offline audit of the traces from all four runners."""
import json
from pathlib import Path

from alarm_review import require,same
from cut_review import fingerprint
from remote_post_review import audit


def replay():
    data = json.loads(Path(__file__).with_name("examples").joinpath("remote-post-51444706161.json").read_bytes())
    require(fingerprint(data)=="7c94bce5b96b8399de0c2c4c8811d9f98adf40692677cf1f4e72069d593dc589"
            and data["rev"]=="6c57b4b6ebd57939c425ed6b274e5ecc0ed9c11b" and data["key"]=="51444706161-1",
            "wrong exchange")
    report = audit(data["order"],data["messages"],data["rev"],data["key"],data["reviewer"])
    require(same(data["result"],report),"changed remote decision")
    return report


if __name__=="__main__":
    print(json.dumps(replay(),sort_keys=True))
