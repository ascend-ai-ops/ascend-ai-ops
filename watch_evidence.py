"""Validate the dashboard series, actual read-only subprocess exits, and review decisions."""
import json
from pathlib import Path

from alarm_review import require
from cut_review import fingerprint
from sharing_watch_review import audit

ROOT = Path(__file__).with_name("examples")
RUN = "51456417795"
REV = "b2a054a5849277086110d87e22f7d3cd18c478c5"
PIN = "fee9da244537681635cf891e01e64fc3d9d05c0db251b9ebf82c78221de20ceb"


def load():
    return json.loads((ROOT/f"watch-{RUN}.json").read_bytes())


def replay(data):
    require(data["key"]==RUN+"-1" and data["sha"]==REV and fingerprint(data)==PIN,"watch archive")
    return audit(data["result"],REV,data["key"])


if __name__=="__main__":
    print(json.dumps(replay(load()),sort_keys=True))
