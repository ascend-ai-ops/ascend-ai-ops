"""Independent receipt replay for the single-host network and filesystem discovery trial."""
import json
from pathlib import Path
import re
import sys

from restart_review import require, same

ARCHIVE = "2ef6b5ba9e0c5d4f4d547e0de526683cbf2fba917d68114f6a15c8aca89b6dc0"
ARCHIVE_BYTES = 44_582
STAGES = (
    ("normal","east"),("cut_after_choice","east"),("rediscover","west"),
    ("wrong_mount",None),("manual_hold",None),("restored","east"))


def audit(data,commit,run):
    require(data["commit"]==commit and data["run"]==run and data["release"] is False
            and data["archive"]==ARCHIVE and len(data["frames"])==len(STAGES),"source")
    groups = {}
    for i,(sample,(case,route)) in enumerate(zip(data["frames"],STAGES)):
        require(sample["case"]==case and sample["authorized"] is (i!=4),"scenario")
        inventory = sample["inventory"]
        require(type(inventory["age_ms"])==int and 0<=inventory["age_ms"]<=5000,"age")
        ports = inventory["client"]["ports"]
        require(set(ports)==({"west"} if i in (2,3,4) else {"east","west"}),"client links")
        services = inventory["services"]
        require(set(services)=={"east","west"},"endpoints")
        observed = list(ports.values())
        for side,server in services.items():
            require(set(server["ports"])=={side},"server link")
            observed.append(server["ports"][side])
            expected = "east" if i==3 else side
            require(server["volume"]=="site-"+expected and server["read_only"] is True,"mount")
            mount = server["mount"]
            require(mount["matches"] is True and mount["readonly"] is True
                    and mount["object"]==ARCHIVE and mount["kind"]
                    and all(type(mount[k])==int and mount[k]>=0 for k in ("inodes","available")),
                    "filesystem observation")
            group = mount["group"]
            require(re.fullmatch("[0-9a-f]{64}",group) and
                    groups.setdefault(expected,group)==group,"scope")
        for port in observed:
            require(port["up"] is True and type(port["carrier"])==int and port["carrier"]==1
                    and type(port["mtu"])==int and port["mtu"]>=1280,"interface state")
        failures = {"east":"unlinked"} if i in (2,3,4) else {}
        if i==3:
            failures["west"] = "binding"
        require(same(sample["decision"],dict(route=route,failures=failures,
            filesystems=1 if i==3 else len(set(groups.values())),redundancy="unverified",write=False)),
            "read decision")
        out = sample["outcome"]
        if route is None:
            require(out is None,"read while held")
        else:
            require(type(out["elapsed_ns"])==int and out["elapsed_ns"]>0,"timing")
            if i==1:
                require(same(out,dict(status=0,elapsed_ns=out["elapsed_ns"])),"cut was ineffective")
            else:
                require(same(out,dict(status=200,object=ARCHIVE,bytes=ARCHIVE_BYTES,
                        elapsed_ns=out["elapsed_ns"])),"payload")
    return dict(reads=3,failed_after_choice=1,held=2,volumes=2,
                filesystem_groups=len(set(groups.values())),release=False)


if __name__=="__main__":
    print(json.dumps(audit(json.loads(Path("discovery.json").read_bytes()),*sys.argv[1:])))
