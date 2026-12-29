"""Read-only single-site lab. Collect network and mount evidence without exporting addresses."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


def digest(data):
    return sha256(data).hexdigest()


def mount_info(root, scope, *, strict=False):
    stat, fs = root.stat(), os.statvfs(root)
    dev = f"{os.major(stat.st_dev)}:{os.minor(stat.st_dev)}"
    mount, = [line.split() for line in Path("/proc/self/mountinfo").read_text().splitlines()
              if line.split()[4] == str(root)]
    readonly = "ro" in mount[5].split(",")
    if strict and readonly != bool(fs.f_flag & os.ST_RDONLY):
        raise ValueError("inconsistent mount flags")
    return dict(matches=mount[2] == dev, readonly=readonly and bool(fs.f_flag & os.ST_RDONLY),
                kind=mount[mount.index("-")+1], group=digest((scope+"/"+dev).encode()),
                inodes=fs.f_favail, available=fs.f_bavail*fs.f_frsize)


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
        report["mount"] = dict(mount_info(root, config["scope"]), object=digest((root/"receipt").read_bytes()))
    return report


MAX_OBJECT = 8*1024*1024


def read_object(response):
    from http.client import HTTPException
    lengths = response.headers.get_all("Content-Length",[])
    if (response.getheader("Transfer-Encoding") is not None or len(lengths)!=1 or
            not lengths[0].isascii() or not lengths[0].isdigit() or len(lengths[0])>8 or
            not 0<=int(lengths[0])<=MAX_OBJECT or response.length!=int(lengths[0])):
        raise HTTPException("missing, ambiguous or oversized object length")
    # HTTPResponse.read with no size enforces its already bounded Content-Length.
    return response.read()


def receive(source,target,permit=None):
    from http.client import HTTPConnection
    conn = HTTPConnection(target,8081,timeout=4,source_address=(source,0) if source else None)
    try:
        conn.request("GET","/receipt",headers={"X-Lab-Read":permit} if permit else {})
        res = conn.getresponse()
        return res.status,read_object(res)
    finally:
        conn.close()


def fetch(source,target,permit=None):
    from http.client import HTTPException
    from time import monotonic_ns
    start = monotonic_ns()
    try:
        status,data = receive(source,target,permit)
        return dict(status=status,bytes=len(data),object=digest(data),elapsed_ns=monotonic_ns()-start)
    except (OSError,HTTPException):
        return dict(status=0,elapsed_ns=monotonic_ns()-start)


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
