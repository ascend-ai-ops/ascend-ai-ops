"""Replay the sealed proposals and both draws before authorizing a rollback drill."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path
import sys

from alarm_review import require,same
from cut_review import fingerprint
from dispatch_review import compare

ROOT = Path(__file__).with_name("examples")
PIN = "d89c97df84ce151af6ab3e53c72631e18130cc65718cf6e7febc7f3329cfa96c"
_verified = ContextVar("verified_dispatch_archives", default=None)


def load():
    def read(label):
        return json.loads((ROOT/f"dispatch-run-51448895205-{label}.json").read_bytes())
    data = read("review")
    for g in "AB":
        data["samples"][g]["trials"] = [trial for n in "123" for trial in read(g+n)]
    return data


def replay(data):
    require(data["rev"]=="ea9e5ff74054f7d117cea328f327228f891b30c6" and data["key"]=="51448895205-1"
            and fingerprint(data)==PIN,"invalid dispatch archive")
    # The pin covers all trials, the selection and the complete verdict. Even a
    # second reader in the same review must independently match that pin.
    verified = _verified.get()
    if verified is not None and PIN in verified:
        return data["decision"]
    report = compare(data["samples"],data["selection"],data["rev"],data["key"])
    require(same(report,data["decision"]),"changed dispatch verdict")
    if verified is not None:
        verified.add(PIN)
    return report


def reviewed_order():
    """Bind the withdrawal input and the review to a single verified archive read."""
    data = load()
    report = replay(data)
    choices = {k:v["policy"] for k,v in report["strategies"].items()}
    require(report["strategies"]["P1"]["decision"]=="restore-fifo" and report["proposer"]=="retain-P0"
            and not report["release"],"no withdrawal")
    decision = dict(source=PIN,goal=data["selection"]["goal"]["target"],choices=choices,
                    method=report["proposer"],policy=report["strategies"]["P1"]["decision"],
                    release=False,**{"from":choices["P1"]})
    return data["selection"], report, decision


@contextmanager
def shared_review():
    """Share only the pins verified during this call, never a caller's decision."""
    token = _verified.set(set())
    try:
        yield
    finally:
        _verified.reset(token)


def order():
    return reviewed_order()[2]


if __name__=="__main__":
    result = json.dumps(order(),sort_keys=True)
    print(result)
    if sys.argv[1:]==["order"]:
        Path("rollback.json").write_text(result)
