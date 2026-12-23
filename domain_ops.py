"""Synthetic operator inventory and reversible planning. No device writes."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Resource:
    name: str
    kind: str
    unit: str
    free: int
    reserve: int
    tenant: str
    age_s: int
    healthy: bool = True


# Per checkpoint stream. A path may depend on several interfaces and volumes.
DEMAND = {"compute":("slot",1),"port":("Mbit/s",800),"controller":("IOPS",300),
          "volume":("MiB",800),"mount":("inode",4),"metadata":("ops/s",25)}


def plan(paths,inventory,tenant,authorized,stable):
    """Evaluate complete paths against one snapshot. Select at most one path."""
    if authorized is not True or not tenant:
        return dict(mode="hold",reason="authorization")
    candidates=[]
    failures={}
    for path,names in paths.items():
        if (len(names)!=len(set(names)) or any(n not in inventory for n in names)
                or {inventory[n].kind for n in names}!=set(DEMAND)):
            failures[path]=["incomplete"]
            continue
        issues=[]
        headroom=[]
        for n in names:
            r=inventory[n]
            unit,need=DEMAND[r.kind]
            if (r.name!=n or r.unit!=unit or r.tenant not in (tenant,"shared")
                    or r.healthy is not True or any(type(x)!=int or x<0 for x in (r.free,r.reserve,r.age_s))
                    or r.age_s>15):
                issues.append(n+":untrusted")
                continue
            count=(r.free-r.reserve)//need
            if count<1:
                issues.append(n+":reserved")
            headroom.append(count)
        if issues:
            failures[path]=issues
        else:
            candidates.append((min(headroom),path))
    if not candidates:
        return dict(mode="hold",failures=failures)
    count,path=max(candidates)
    return dict(mode="lab-candidate" if stable is True and count>=2 else "schedule",
                path=path,streams=count,failures=failures,apply=False)


def affected(paths,resource):
    return sorted(k for k,path in paths.items() if resource in path)
