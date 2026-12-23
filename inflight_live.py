"""A durable stop must win even if the controller exits during a Grafana stall."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from time import monotonic_ns as now

from alarm_review import require
from handover_stop import install,project,request,resolve
from lease_ledger import SCOPE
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

    def before_probe(self):
        # A separate writer contends only on the project projection, not the stop inbox.
        self.writer = sqlite3.connect(self.root/"control.db")
        self.writer.execute("BEGIN IMMEDIATE")
        self.log["locked"] = now()
        self.log["intake"] = self.controller("accept")
        self.log["resend"] = request(self.root,self.run)
        (self.root/"continue").touch()
        wait_for(self.root/"publishing")
        self.log["ready"] = now()

    def unlock(self):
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
