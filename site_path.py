"""Read-only single-site lab. Collect network and mount evidence without exporting addresses."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


def digest(data):
    return sha256(data).hexdigest()


def probe(config):
    ports = {}
    for path in Path("/sys/class/net").iterdir():
        mac = (path/"address").read_text().strip()
        for name,expected in config["ports"].items():
            if expected and mac==expected:
                if name in ports:
                    raise ValueError("ambiguous interface")
                ports[name] = dict(up=(path/"operstate").read_text().strip()=="up",
                                   carrier=int((path/"carrier").read_text()),
                                   mtu=int((path/"mtu").read_text()))
    report = dict(ports=ports)
    if config["server"]:
        root = Path("/copy")
        stat,fs = root.stat(),os.statvfs(root)
        dev = f"{os.major(stat.st_dev)}:{os.minor(stat.st_dev)}"
        lines = [line.split() for line in Path("/proc/self/mountinfo").read_text().splitlines()
                 if line.split()[4]=="/copy"]
        mount, = lines
        report["mount"] = dict(matches=mount[2]==dev,
            readonly="ro" in mount[5].split(",") and bool(fs.f_flag & os.ST_RDONLY),
            kind=mount[mount.index("-")+1],group=digest((config["scope"]+"/"+dev).encode()),
            inodes=fs.f_favail,available=fs.f_bavail*fs.f_frsize,
            object=digest((root/"receipt").read_bytes()))
    return report


def fetch(source,target,permit=None):
    from http.client import HTTPConnection, HTTPException
    from time import monotonic_ns
    start = monotonic_ns()
    conn = HTTPConnection(target,8081,timeout=2,source_address=(source,0))
    try:
        conn.request("GET","/receipt",headers={"X-Lab-Read":permit} if permit else {})
        res = conn.getresponse()
        data = res.read(100000)
        return dict(status=res.status,bytes=len(data),object=digest(data),
                    elapsed_ns=monotonic_ns()-start)
    except (OSError,HTTPException):
        return dict(status=0,elapsed_ns=monotonic_ns()-start)
    finally:
        conn.close()


def choose(frame,expected,allowed):
    """Only permit a read of a pinned synthetic receipt. Never certify redundancy or writes."""
    routes,groups,failures = [],set(),{}
    for side in ("east","west"):
        endpoint = frame["services"].get(side)
        if not endpoint:
            failures[side] = "unknown"
            continue
        mount = endpoint["mount"]
        groups.add(mount["group"])
        links = [item["ports"].get(side) for item in (frame["client"],endpoint)]
        if any(not p or p["up"] is not True or type(p["carrier"])!=int or p["carrier"]!=1
               or type(p["mtu"])!=int or p["mtu"]<1280 for p in links):
            failures[side] = "unlinked"
        elif (endpoint["volume"]!="site-"+side or endpoint["read_only"] is not True
              or mount["matches"] is not True or mount["readonly"] is not True):
            failures[side] = "binding"
        elif mount["object"]!=expected:
            failures[side] = "content"
        else:
            routes.append(side)
    eligible = (allowed is True and type(frame["age_ms"])==int and 0<=frame["age_ms"]<=5000)
    return dict(route=routes[0] if routes and eligible else None,failures=failures,
                filesystems=len(groups),redundancy="unverified",write=False)


if __name__=="__main__":
    data = json.load(sys.stdin)
    print(json.dumps(probe(data) if sys.argv[1]=="probe" else fetch(**data)))
