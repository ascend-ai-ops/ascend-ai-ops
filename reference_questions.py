"""Find shared dependencies under different resource names. Offline questions only."""
import json

from alarm_review import require
from cotenant_evidence import load,replay
from domain_ops import plan
from observability.paths import PATHS,decode
from path_replay import ARCHIVE,recorded
from site_replay import EXAMPLES,load_site
from topology_review import expected


def compare(left,right,required):
    """One aligned observation, two distinct endpoints. Never infer physical independence."""
    require(left["name"] and right["name"] and left["name"]!=right["name"] and required,
            "need two endpoints and a dependency scope")
    shared,unknown = [],[]
    for domain in sorted(required):
        a,b = left.get(domain),right.get(domain)
        if not (isinstance(a,set) and isinstance(b,set) and a and b
                and all(type(v)==str and v.strip()==v and v for v in a|b)):
            unknown.append(domain)
        elif a&b:
            shared.append(domain)
    return dict(shared=shared,unknown=unknown,release=False,
                action="verify-bindings" if unknown else "measure-solo" if shared else "repeat-control")


def cpu(device,masks):
    groups = expected(device)["compact"]
    def endpoint(side):
        ids = set(masks[side])
        return dict(name=side,thread=set(map(str,ids)),
                    core={k for k,v in groups.items() if ids.intersection(v)})
    return compare(endpoint("shared"),endpoint("apart"),{"thread","core"})


def mounts():
    rows = {}
    for frame in load_site():
        # Exclude stale bindings, failed reads, missing ports and manual holds.
        gate = frame["decision"]
        if (not frame["authorized"] or gate["failures"] or not gate["route"]
                or frame["outcome"]["status"]!=200):
            continue
        def endpoint(side):
            service = frame["inventory"]["services"][side]
            return dict(name=service["volume"],filesystem={service["mount"]["group"]})
        rows[frame["case"]] = compare(endpoint("east"),endpoint("west"),{"filesystem","controller"})
    return rows


def paths():
    # Measured Prometheus/Grafana replay with simulated resources. Only compare usable paths.
    verified = list(recorded())
    events = json.loads((EXAMPLES/ARCHIVE).read_bytes())["events"]
    require(verified==[(e["case"],e["decision"].get("path")) for e in events],"changed path replay")
    rows = {}
    for e in events:
        if e["decision"]["mode"]!="lab-candidate":
            continue
        frame,resources = decode(e["rows"])
        require(frame is not None,"incomplete telemetry")
        def endpoint(side):
            names = PATHS[side]
            require(plan({side:names},resources,"blue",True,False)["mode"]=="schedule","unusable path")
            result = dict(name=side)
            for n in names:
                result.setdefault(resources[n].kind,set()).add(n)
            return result
        rows[e["case"]] = compare(endpoint("east"),endpoint("west"),
                                  {"port","compute","volume","mount","controller","metadata","uplink"})
    return rows


def questions():
    data = load()
    replay(data)
    pools = {k:cpu(v["topology"],v["masks"]) for k,v in data["later"].items()}
    return dict(cpu=pools,mount=mounts(),simulated_paths=paths(),release=False)


if __name__=="__main__":
    print(json.dumps(questions(),sort_keys=True))
