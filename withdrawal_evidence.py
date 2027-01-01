"""Pin the held rollback attempt, including both role changes and delivery clocks."""
import json
from pathlib import Path

from alarm_review import require
from cut_review import fingerprint
from dispatch_restore_review import audit

PIN = "0ab2eb770ad62ac6a07b4be5e04949e0b298b05b35481c6032dbbde13725439c"


def read():
    path = Path(__file__).with_name("examples")/"withdrawals-51450360008.json"
    return json.loads(path.read_bytes())


def replay(bundle,*,include_dispatch=False):
    require(bundle["key"]=="51450360008-1" and bundle["sha"]=="d761dddae25876006df5a6fc8c3aab1d6a9dca98"
            and fingerprint(bundle)==PIN,"changed withdrawal archive")
    return audit(bundle["result"],bundle["sha"],bundle["key"],include_dispatch=include_dispatch)


if __name__=="__main__":
    print(json.dumps(replay(read()),sort_keys=True))
