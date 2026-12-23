"""Rebuild all calibration windows from the retained raw clocks and model outputs."""
import json
from pathlib import Path

from alarm_review import require,same
from cut_review import fingerprint
from paired_control import audit

ROOT = Path(__file__).with_name("examples")


def replay():
    def read(name):
        return json.loads((ROOT/f"calibration-51447984057-{name}.json").read_bytes())
    data = dict(read("review"),samples={g:read(g) for g in "ABC"})
    require(data["key"]=="51447984057-1" and data["rev"]=="49d15e6cc19d0173a2bf35d5cc7cac06244299cb"
            and fingerprint(data)=="77115067b6a1c6a080d8a37a57e642d02a2dfa8066742acc46ac8e6413c61107",
            "wrong control experiment")
    result = audit(data["samples"],data["rev"],data["key"])
    require(same(result,data["decision"]),"different control decision")
    return result


if __name__=="__main__":
    print(json.dumps({k:v for k,v in replay().items() if k!="hosts"},sort_keys=True))
