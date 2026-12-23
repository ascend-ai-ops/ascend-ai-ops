"""Linux lab probe. No tenant IDs, addresses, serials or raw mount options leave the process."""
from collections import Counter
import json
import os
from pathlib import Path
import time


def read_site(root=Path("/"),sysfs=Path("/sys"),mounts=Path("/proc/self/mountinfo")):
    started=time.monotonic_ns()
    st=os.stat(root)
    fs=os.statvfs(root)
    device=f"{os.major(st.st_dev)}:{os.minor(st.st_dev)}"
    kinds=[line.split(" - ",1)[1].split()[0] for line in mounts.read_text().splitlines()
           if line.split()[2]==device and line.split()[4]=="/"]
    if len(kinds)!=1:
        raise ValueError("ambiguous root")
    net=Counter()
    for port in (sysfs/"class/net").iterdir():
        net[(port/"operstate").read_text().strip()]+=1
    blocks=Counter()
    for disk in (sysfs/"block").iterdir():
        kind="virtual" if "/virtual/" in str(disk.resolve()) else "other"
        blocks[kind]+=1
    linked=(sysfs/"dev/block"/device).exists()
    return dict(root_type=kinds[0],available_bytes=fs.f_bavail*fs.f_frsize,
                available_inodes=fs.f_favail,interfaces=dict(net),block_inventory=dict(blocks),
                root_block_link=linked,elapsed_ns=time.monotonic_ns()-started,
                mapping="unverified",mode="hold",write_allowed=False)


if __name__=="__main__":
    report=read_site()
    report["commit"]=os.environ["GITHUB_SHA"]
    print("SITE",report)
    Path("site-probe.json").write_text(json.dumps(report))
