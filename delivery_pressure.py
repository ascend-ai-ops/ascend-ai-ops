"""Matched dynamic dispatch with fixed ledger ownership and an observable queue."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from random import Random
import socket
import sys
from tempfile import TemporaryFile
from threading import Lock,get_native_id
from time import monotonic_ns as clock,sleep

from delivery_protocol import delivery_contract
from handoff_contract import MS,cases
from slot_protocol import SLO,sha

ARMS = ("shared","dedicated","adaptive")
SITES = ("quiet","writer","flush","transport")
THRESHOLD = 6*MS
PROBES = ((15,73),(14,92))
SIZE = 65536


def pressure_contract(commit,run):
    return dict(delivery_contract(commit,run),modes=list(ARMS),pressure=list(SITES),
                probes=[list(p) for p in PROBES],threshold=THRESHOLD,bytes=SIZE,
                copies=len(PROBES),priority_db="fixed",release=False)


def confirmed_contract(commit,run):
    return dict(pressure_contract(commit,run),confirmed=True,accounting="witness-after-service")


def pressure_schedule(seed):
    rng = Random(seed+1)
    blocks = [(c,s) for c in cases(seed,rounds=len(PROBES)) for s in SITES]
    rng.shuffle(blocks)
    for index,(case,site) in enumerate(blocks):
        at,ms = PROBES[case["rep"]]
        j = index%len(ARMS)
        for policy in ARMS[j:]+ARMS[:j]:
            yield dict(case,mode=policy,site=site,at=at,ms=ms,block=index)


def select(policy,index,age,secondary_busy=False,slack=0):
    if policy=="guarded":
        return age>=THRESHOLD and (index%16==0 or (not secondary_busy and slack>SLO["priority_ms"]*MS))
    if policy=="borrow":
        return age>=THRESHOLD and (index%16==0 or not secondary_busy)
    return index%16==0 and (policy=="dedicated" or (policy=="adaptive" and age>=THRESHOLD))


def transport(body,delay):
    # Only the test envelope travels over loopback. Hold the response at the peer.
    payload = body.encode()
    with socket.socket() as server:
        server.settimeout(3)
        server.bind(("127.0.0.1",0))
        server.listen(1)
        with socket.create_connection(server.getsockname(),timeout=3) as client,server.accept()[0] as peer:
            peer.settimeout(3)
            sent = clock()
            client.sendall(payload)
            if peer.makefile("rb").read(len(payload))!=payload:
                raise ValueError("request in transit")
            arrived = clock()
            sleep(delay/1000)
            sent_back = clock()
            peer.sendall(payload)
            if client.makefile("rb").read(len(payload))!=payload:
                raise ValueError("reply in transit")
            return [sent,arrived,sent_back,clock(),sha(body)]


def file_probe(body,delay):
    with TemporaryFile(dir="/tmp") as f:
        data = (body.encode()*(1+SIZE//len(body.encode())))[:SIZE]
        before = clock()
        f.write(data)
        f.flush()
        prepared = clock()
        sleep(delay/1000)
        syncing = clock()
        os.fsync(f.fileno())
        synced = clock()
        f.seek(0)
        if f.read()!=data:
            raise ValueError("readback")
        return [before,prepared,syncing,synced,clock(),len(data),os.fstat(f.fileno()).st_dev,sha(body)]


class Pressure:
    def __init__(self,policy,writer,urgent,normal_db,priority_db,origin=0):
        self.origin = origin
        self.policy = policy
        self.executors = (writer,urgent)
        self.stores = (normal_db,priority_db)
        self.guard = Lock()
        self.priority_lock = Lock()
        self.ordinary_lock = Lock()
        self.secondary = set()
        self.active = {}
        self.writes = []
        self.transfers = []
        self.channel = ThreadPoolExecutor(1)

    def submit(self,event,args,site,delay):
        if site=="transport":
            self.transfers.append(self.channel.submit(self.exchange,event,args,delay))
        else:
            self.enqueue(event,args,site,delay)

    def exchange(self,event,args,delay):
        event["transport"] = transport(args[2],delay)
        self.enqueue(event,args,"quiet",0)

    def enqueue(self,event,args,site,delay):
        idx = args[1]
        with self.guard:
            now = clock()
            age = now-min(self.active.values(),default=now)
            # Only the fixed arrival contract and current clock are available.
            slack = self.origin+((idx//16)+1)*160*MS-now
            priority = select(self.policy,idx,age,bool(self.secondary),slack)
            if priority:
                self.secondary.add(idx)
            event.update(enqueued=now,age=age,lane="priority" if priority else "normal")
            if not priority:
                self.active[idx] = now
            self.writes.append(self.executors[priority].submit(self.write,event,args,site,delay,priority))

    def write(self,event,args,site,delay,priority):
        idx = args[1]
        event.update(started=clock(),writer_id=get_native_id())
        if site=="writer":
            sleep(delay/1000)
        if site=="flush":
            event["flush"] = file_probe(args[2],delay)
        # Batch identity fixes the database even as the worker lane changes.
        if idx%16==0:
            with self.priority_lock:
                receipt = self.stores[1].deliver(*args)
        else:
            with self.ordinary_lock:
                receipt = self.stores[0].deliver(*args)
        with self.guard:
            event.update(receipt,released=clock())
            if priority:
                self.secondary.remove(idx)
            else:
                del self.active[idx]

    def drain(self):
        self.channel.shutdown(wait=True)
        for task in self.transfers+self.writes:
            task.result(timeout=8)
        if self.active or self.secondary:
            raise ValueError("incomplete drain")


if __name__=="__main__":
    rule = confirmed_contract if sys.argv[3:]==["confirmed"] else pressure_contract
    Path("slot-seal.json").write_text(json.dumps(rule(*sys.argv[1:3]),sort_keys=True)+"\n")
