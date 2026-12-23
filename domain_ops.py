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


@dataclass(frozen=True)
class Binding:
    """Owner's declared dependencies at one inventory revision, for shadow planning only."""
    revision: str
    age_s: int
    groups: tuple[str,...]


def protected_pair(paths,inventory,bindings,revision,tenant,authorized,stable):
    """Capacity cannot establish independence. Reject a common resource or declared risk."""
    from itertools import combinations

    result = dict(mode="hold",apply=False,excluded={},conflicts=[])
    if authorized is not True or not tenant:
        return dict(result,reason="authorization")
    if not isinstance(revision,str) or not revision.strip():
        return dict(result,reason="missing revision")
    eligible = {}
    for name,objects in sorted(paths.items()):
        single = plan({name:objects},inventory,tenant,authorized,stable)
        if single["mode"]=="hold":
            result["excluded"][name] = single["failures"][name]
            continue
        hazards = set()
        missing = []
        for obj in objects:
            link = bindings.get(obj)
            if (not isinstance(link,Binding) or link.revision!=revision
                    or type(link.age_s)!=int or not 0<=link.age_s<=15
                    or not isinstance(link.groups,tuple) or not link.groups
                    or not all(isinstance(h,str) and h.strip()==h and h for h in link.groups)):
                missing.append(obj+":unverified")
            else:
                hazards.update(link.groups)
        if missing:
            result["excluded"][name] = missing
        else:
            eligible[name] = single["streams"],hazards
    choices = []
    for first,second in combinations(eligible,2):
        left,a = eligible[first]
        right,b = eligible[second]
        shared = set(paths[first]).intersection(paths[second])
        if shared or a&b:
            result["conflicts"].append(dict(paths=[first,second],resources=sorted(shared),
                                            groups=sorted(a&b)))
        else:
            choices.append((min(left,right),first,second))
    if not choices:
        return dict(result,reason="no verified pair")
    copies,first,second = min(choices,key=lambda c:(-c[0],c[1],c[2]))
    mode = "lab-candidate" if stable is True and copies>=2 else "schedule"
    return dict(result,paths=[first,second],protected_streams=copies,mode=mode,revision=revision)
