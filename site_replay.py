"""Counterfactual cross-product only. Never combine two historic traces as live telemetry."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

from domain_ops import plan
from observability.paths import decode, PATHS
from path_replay import ARCHIVE as METRICS, DIGEST, recorded
from site_path import choose, digest
from site_review import ARCHIVE, audit

SITE = "discovery-51305639476.json"
HASH = "833506c2d0f9a8f5ccdd1bd9fc0cfa9abf3bb21bb03ad92dcac7cbfc5a792866"
EXAMPLES = Path(__file__).with_name("examples")


def load_site():
    raw = (EXAMPLES/SITE).read_bytes()
    if digest(raw)!=HASH or digest((EXAMPLES/"fork-51300143809.json").read_bytes())!=ARCHIVE:
        raise ValueError("changed archive")
    evidence = json.loads(raw)
    audit(evidence,"c405f2c08e4a43e216efc6abff287904111ee73e","51305639476")
    return evidence["frames"]


def overlay(sample,rows):
    frame = sample["inventory"]
    gate = choose(frame,ARCHIVE,sample["authorized"])
    route = gate["route"]
    result = dict(mode="hold",apply=False,experiment=False)
    if not route or gate!=sample["decision"]:
        return dict(result,reason="binding_or_authority")
    reply = sample["outcome"] or {}
    if reply.get("status")!=200 or reply.get("object")!=ARCHIVE or reply.get("bytes")!=44582:
        return dict(result,reason="unconfirmed_read")
    seq,resources = decode(rows)
    if seq is None:
        return dict(result,reason="telemetry")
    # A read-only observation can lower a simulated ceiling. It cannot grant a write.
    mount = frame["services"][route]["mount"]
    for field,key,scale in (("volume","available",2**20),("mount","inodes",1)):
        r = resources[field]
        if type(mount.get(key))!=int or mount[key]<0:
            return dict(result,reason="filesystem")
        resources[field] = replace(r,free=min(r.free,mount[key]//scale))
    proposal = plan({route:PATHS[route]},resources,"blue",sample["authorized"],False)
    if proposal["mode"]=="hold":
        return dict(result,reason="capacity")
    return dict(result,mode="shadow",route=route,streams=proposal["streams"])


def replay():
    frames = load_site()
    raw = (EXAMPLES/METRICS).read_bytes()
    if digest(raw)!=DIGEST:
        raise ValueError("changed capacity record")
    events = json.loads(raw)["events"]
    if list(recorded())!=[(e["case"],e["decision"].get("path")) for e in events]:
        raise ValueError("capacity replay")
    return [(sample["case"],event["case"],overlay(sample,event["rows"]))
            for sample in frames for event in events]


if __name__=="__main__":
    results = replay()
    print(json.dumps(dict(pairs=len(results),outcomes=Counter(
        p.get("route") or p["reason"] for _,_,p in results),apply=False,experiment=False)))
