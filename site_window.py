"""Read-only joint planner for live Linux probes and simulated capacity pressure."""
from dataclasses import replace
import json
import math

from domain_ops import plan
from observability.paths import PATHS, PREFIX, TARGET, decode, sample
from site_path import choose, digest

TTL = 5_000_000_000


def binding(seq,frame):
    # Correlation label only. This is neither a credential nor an identity proof.
    raw = json.dumps([seq,frame],sort_keys=True,separators=(",",":")).encode()
    return int(digest(raw)[:12],16)


def exposition(seq,frame,expected,stress):
    if stress=="offline":
        return None
    health = choose(frame,expected,True)
    lines = ["site_binding "+str(binding(seq,frame))]
    for metric,labels,value in sample(3 if stress=="rebuild" else 0):
        if metric==PREFIX+"frame":
            value = seq
        if metric==PREFIX+"healthy" and labels["resource"] in ("port","backup"):
            route = "east" if labels["resource"]=="port" else "west"
            value = int(route not in health["failures"])
        names = ",".join(f'{k}="{v}"' for k,v in labels.items())
        lines.append(metric+("{"+names+"}" if names else "")+" "+str(value))
    return "\n".join(lines)+"\n"


def bound_resources(seq,frame,observed):
    """Decode a fresh scrape correlated with this discovery frame."""
    try:
        start,stamp,at = (observed[k] for k in ("issued","scraped","at"))
        if not (0<start<stamp<=at and at-start<5):
            return None
        rows,tags = [],[]
        for row in observed["rows"]:
            if not math.isclose(row["value"][0],at,abs_tol=.002,rel_tol=0):
                return None
            if row["metric"]==dict(TARGET,__name__="site_binding"):
                tags.append(float(row["value"][1]))
            else:
                rows.append(row)
        number,items = decode(rows)
        return items if number==seq and tags==[binding(seq,frame)] else None
    except (KeyError,ValueError,IndexError,TypeError,OverflowError):
        return None


def decide(seq,frame,observed,expected,allowed,elapsed):
    held = dict(route=None,streams=0,experiment=False)
    if allowed is not True:
        return dict(held,reason="manual")
    if (type(elapsed)!=int or not 0<elapsed<TTL or type(frame["age_ms"])!=int or
            not 0<=frame["age_ms"]<=5000):
        return dict(held,reason="expired")
    items = bound_resources(seq,frame,observed)
    if items is None:
        return dict(held,reason="telemetry")
    gate = choose(frame,expected,True)
    options = []
    for side in PATHS:
        if side in gate["failures"]:
            continue
        mount = frame["services"][side]["mount"]
        local = items.copy()
        for name,key,scale in (("mount","inodes",1),("volume","available",2**20)):
            value = mount.get(key)
            if type(value)!=int or value<0:
                return dict(held,reason="missing")
            local[name] = replace(local[name],free=min(local[name].free,value//scale))
        result = plan({side:PATHS[side]},local,"blue",True,False)
        if result["mode"]=="schedule":
            options.append((result["streams"],side))
    if not options:
        return dict(held,reason="capacity")
    streams,route = max(options)
    return dict(route=route,streams=streams,experiment=False,reason="read")


def compatible(first,last):
    """A reservation needs a newer observation on both clocks, each in its own time domain."""
    side = first["decision"]["route"]
    if not side or last["decision"]["route"]!=side or last["seq"]!=first["seq"]+1:
        return False
    def reference(point):
        service = point["inventory"]["services"][side]
        return service["volume"],service["mount"]["group"],service["mount"]["object"]
    try:
        return (first["allowed"] is last["allowed"] is True
                and first["monitor"]["at"]<last["monitor"]["issued"]
                and all(0<p["end"]-p["start"]<TTL for p in (first,last))
                and first["end"]<last["start"] and last["end"]-first["start"]<2*TTL
                and reference(first)==reference(last))
    except (KeyError,TypeError):
        return False
