"""Recheck primary loss, independent approval evidence and restoration on a different host."""
import json
from functools import lru_cache
from pathlib import Path

from alarm_review import require,same
from cut_review import fingerprint
from sharing_handoff import audit

REV = "3d4e2bb9b32145994373a404a2bb67fa22916839"
KEY = "51459697672-1"
PIN = "d73da85707fdaa694d2e11b56c7aa9b7317bacc5570f7de93a8116529d769533"


def load():
    return json.loads((Path(__file__).with_name("examples")/"controller-51459697672.json").read_bytes())


def replay(data):
    require(data["key"]==KEY and data["sha"]==REV and fingerprint(data)==PIN,"different controller run")
    o = data["orders"]
    result = audit(o["handoff"],o["watch"],o["decision"],REV,KEY)
    require(same(result,data["report"]),"different controller verdict")
    return result


@lru_cache(maxsize=1)
def parent():
    data = load()
    replay(data)
    return data["orders"]["decision"]["review"]


if __name__=="__main__":
    print(json.dumps(replay(load()),sort_keys=True))
