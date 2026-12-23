"""A durable stop must win even if the controller exits during a Grafana stall."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event
from time import sleep
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from time import monotonic_ns as now

from alarm_review import require
from handover_stop import install,project,request,resolve
from assistant_drill import Desk
from lease_ledger import Ledger,SCOPE
from order_flow import refusal
from outage_live import Burst
from reclaim_live import wait_for


class Joint(Burst):
    def bind(self,root,desk,order,d):
        self.root = root
        self.run = order.run
        order.duty = "ops-duty"
        install(root,desk,self.run)
        self.log = d["inflight"] = dict(run=self.run,scope=list(SCOPE),driver=os.getpid())

    def controller(self,action):
        proc = subprocess.run([sys.executable,"-B","handover_stop.py",action,str(self.root),self.run],
                              capture_output=True,text=True,timeout=8)
        if proc.returncode!=42:
            raise RuntimeError(proc.stderr)
        return dict(json.loads(proc.stdout),exit=proc.returncode,observed=now())

    def prime(self,token,owner):
        self.mode = os.environ.get("STOP_PATH")
        if not self.mode:
            return
        if self.mode not in ("inline","parallel"):
            raise ValueError("unreviewed intake method")
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.go,ready = Event(),Event()

        def prior():
            with closing(Desk(self.root)) as desk:
                ledger = Ledger(desk)
                with desk.control as db:
                    db.execute("BEGIN IMMEDIATE")
                    ledger._check(token,owner)
                    row = db.execute("SELECT step,digest FROM progress ORDER BY step DESC LIMIT 1").fetchone()
                    acquired = now()
                    ready.set()
                    if not self.go.wait(15):
                        raise TimeoutError("no arrival")
                    # The prior read holds both files. The forced delay is not device latency.
                    sleep(.350)
                    ending = now()
                return dict(owner=owner,row=row,acquired=acquired,ending=ending,released=now())

        self.reader = self.pool.submit(prior)
        if not ready.wait(8):
            raise TimeoutError("no authorized read")

    def before_probe(self):
        if self.mode:
            self.log.update(mode=self.mode,arrival=now())
            self.go.set()
            self.pending = self.pool.submit(self.controller,"accept")
            if self.mode=="parallel":
                return
        self.begin_attempt()

    def begin_attempt(self):
        if self.mode:
            self.log["intake"] = self.pending.result(timeout=6)
            self.log["reader"] = self.reader.result(timeout=6)
            self.pool.shutdown()

        # A separate writer contends only on the project projection, not the stop inbox.
        self.writer = sqlite3.connect(self.root/"control.db")
        self.writer.execute("BEGIN IMMEDIATE")
        self.log["locked"] = now()
        if not self.mode:
            self.log["intake"] = self.controller("accept")
        self.log["resend"] = request(self.root,self.run)
        (self.root/"continue").touch()
        wait_for(self.root/"publishing")
        self.log["ready"] = now()

    def unlock(self):
        if self.mode=="parallel":
            self.begin_attempt()
        if self.mode:
            sleep(max(0,(self.log["ready"]+450_000_000-now())/1e9))
        self.log["unlock"] = now()
        self.writer.rollback()
        self.writer.close()

    def settle(self,desk,attempt):
        self.log.update(attempt=attempt,prior=desk.snapshot(SCOPE),
                        stale_ticket=refusal(desk.submit,SCOPE,"repair"))
        require(attempt["status"]=="denied","old worker submitted")
        self.log["projection"] = self.controller("project")
        self.log["replay"] = project(desk,self.run)
        self.log["projected"] = desk.snapshot(SCOPE)

    def release(self,desk):
        resolve(desk,self.run)
        self.log["reviewed"] = now()
        self.log["late"] = request(self.root,self.run)
        self.log["record"] = desk.control.execute("SELECT * FROM operator.intent").fetchall()
