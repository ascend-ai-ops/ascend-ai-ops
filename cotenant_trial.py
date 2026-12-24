"""Join two network-disabled containers on one Linux monotonic clock."""
import json
import os
from pathlib import Path
import sys
import time

from clock_trial import trainer
from cpu_sharing import Learner,run_trial

SYNC = Path("/sync")
clock = time.monotonic_ns


def publish(name,value):
    staging = SYNC/(name+".tmp")
    staging.write_text(str(value))
    staging.replace(SYNC/name)


def wait(name):
    until = clock()+60_000_000_000
    while clock()<until:
        try:
            return int((SYNC/name).read_text())
        except FileNotFoundError:
            time.sleep(.002)
    raise TimeoutError(name)


def start_group(i):
    wait(f"ready-{i}")
    tick = clock()+200_000_000
    publish(f"start-{i}",tick)
    return tick


class Rendezvous:
    """Use the same on-policy trainer and sample clocks as the new order."""

    def __init__(self,solo=False):
        self.solo = solo
        self.rows = []

    def send(self,value):
        if isinstance(value,str):
            self.row = dict(initial=value,ready=clock())
            publish(f"ready-{len(self.rows)}",self.row["ready"])
        else:
            self.row.update(training=value,finish=clock())
            self.rows.append(self.row)

    def recv(self):
        if "training" in self.row:
            return True
        tick = clock()+200_000_000 if self.solo else wait(f"start-{len(self.rows)}")
        self.row.update(start=tick,received=clock())
        return tick,0


if __name__=="__main__":
    if sys.argv[1:] in (["resident"],["solo"]):
        channel = Rendezvous(sys.argv[1]=="solo")
        trainer(channel,None,["mixed"]*4,Learner("free"))
        root = Path("/sys/fs/cgroup")
        receipt = dict(key=os.environ["PAIR"],commit=os.environ["GITHUB_SHA"],
                       cpus=sorted(os.sched_getaffinity(0)),runs=channel.rows,
                       limit=int((root/"memory.max").read_text()),peak=int((root/"memory.peak").read_text()),
                       quota=(root/"cpu.max").read_text().strip())
        publish("resident.json",json.dumps(receipt,separators=(",",":")))
    elif len(sys.argv)==1:
        mode = os.environ["IMPLEMENTATION"]
        if mode not in ("last","table"):
            raise ValueError("unknown implementation")
        run_trial("free",0,False,decoder_variant=mode,barrier=start_group)
        publish("guest",os.environ["PAIR"])
    else:
        raise ValueError("unknown role")
