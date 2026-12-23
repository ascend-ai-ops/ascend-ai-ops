"""Fixed lab inventory. Prometheus supplies readings, never tenant identity or permission."""
from dataclasses import replace
import math
from time import monotonic

from domain_ops import DEMAND, Resource, plan


PATHS = {"east": list(DEMAND), "west": ["backup" if k == "port" else k for k in DEMAND]}
KINDS = dict({k:k for k in DEMAND}, backup="port")
TARGET = {"job":"ascend-ops-path", "instance":"127.0.0.1:8101"}
PREFIX = "ascend_ops_path_"
FIELDS = ("free","age_s","healthy")
CASES = (
    ("initial", "schedule","east",3),
    ("stable", "lab-candidate","east",3),
    ("port_down", "schedule","west",2),
    ("controller_rebuild", "hold",None,None),
    ("volume_full", "hold",None,None),
    ("inode_limit", "hold",None,None),
    ("stale_metadata", "hold",None,None),
    ("missing_mount", "hold",None,None),
    ("offline", "hold",None,None),
    ("recovering", "schedule","east",3),
    ("stable_again", "lab-candidate","east",3),
)


def inventory():
    result = {}
    for name, kind in KINDS.items():
        unit, reserve = DEMAND[kind]
        result[name] = Resource(name, kind, unit, 0, reserve, "shared", 0, False)
    return result


def sample(index):
    case = CASES[index][0]
    items = inventory()
    for name, r in items.items():
        items[name] = replace(r, free=r.reserve*(3 if name=="backup" else 4), healthy=True, age_s=2)
    if case == "port_down":
        items["port"] = replace(items["port"],healthy=False)
    if case == "stale_metadata":
        items["metadata"] = replace(items["metadata"], age_s=16)
    for cause, name in (("controller_rebuild","controller"),("volume_full","volume"),("inode_limit","mount")):
        if case == cause:
            items[name] = replace(items[name],free=items[name].reserve)
    yield PREFIX+"frame", {}, index
    for name,r in items.items():
        for field in FIELDS:
            if case == "missing_mount" and name == "mount" and field == "free":
                continue
            yield PREFIX+field, dict(resource=name,unit=r.unit if field=="free" else
                                     "s" if field=="age_s" else "bool"), int(getattr(r,field))


def decode(rows):
    """Decode a single target at one PromQL instant. Fail closed on schema drift."""
    empty = None
    items = inventory()
    frame = None
    try:
        seen = {}
        for row in rows:
            labels = row["metric"].copy()
            metric = labels.pop("__name__")
            value = float(row["value"][1])
            if not math.isfinite(value) or not value.is_integer() or not 0 <= value < 2**53:
                return None, empty
            name = labels.pop("resource",None)
            unit = labels.pop("unit",None)
            if labels != TARGET or (metric,name) in seen:
                return None, empty
            if metric in ("up", PREFIX+"frame"):
                if name is not None or unit is not None:
                    return None, empty
            else:
                resource = items[name]
                expected = {PREFIX+"age_s":"s", PREFIX+"healthy":"bool", PREFIX+"free":resource.unit}
                if unit != expected[metric] or (metric == PREFIX+"healthy" and value > 1):
                    return None, empty
            seen[metric,name] = int(value)
        if seen.get(("up",None)) != 1:
            return None, empty
        frame = seen[PREFIX+"frame",None]
        for name,r in items.items():
            if not all((PREFIX+field,name) in seen for field in FIELDS):
                items[name] = replace(r,healthy=False)
                continue
            items[name] = replace(r, free=seen[PREFIX+"free",name],age_s=seen[PREFIX+"age_s",name],
                                  healthy=bool(seen[PREFIX+"healthy",name]))
    except (KeyError, ValueError, TypeError, IndexError, OverflowError):
        return None, empty
    return frame, items


class History:
    """Single exporter session. Restarting the exporter requires a new session."""
    def __init__(self, clock=monotonic):
        self.clock = clock
        self.latest = -1
        self.reference = None
        self.previous_time = None

    def observe(self, rows, authorized):
        frame, items = decode(rows)
        now = self.clock()
        if frame is None or frame <= self.latest:
            self.reference = None
            return dict(mode="hold",reason="telemetry",apply=False)
        previous = self.latest
        self.latest = frame
        # Evidence for experimental headroom must cover both routes. Ordinary
        # scheduling can still use one complete route during a port outage.
        complete = all(r.healthy and r.age_s <= 15 for r in items.values())
        signature = tuple((k,r.free) for k,r in sorted(items.items()))
        stable = (complete and previous+1 == frame and self.reference == signature
                  and 0 < now-self.previous_time <= 5)
        result = plan(PATHS,items,"blue",authorized,stable)
        self.reference = signature if complete and result["mode"] != "hold" else None
        self.previous_time = now
        return dict(result,apply=False)
