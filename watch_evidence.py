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


LATER = "51457382812"
LATER_REV = "bd971e32da7914bfbd103ec41e3945b9009a00d2"
LATER_PIN = "4cfefaf8e4458c352f32352441e9a598fce95f4c96add2e0e1403c0d916049ef"


def followup():
    return json.loads((ROOT/f"watch-{LATER}.json").read_bytes())


def verify_followup(data):
    require(data["key"]==LATER+"-1" and data["sha"]==LATER_REV and fingerprint(data)==LATER_PIN,
            "changed follow-up archive")
    return audit(data["result"],LATER_REV,data["key"],with_veto=True)


if __name__=="__main__":
    print(json.dumps(replay(load()),sort_keys=True))
    print(json.dumps(verify_followup(followup()),sort_keys=True))
