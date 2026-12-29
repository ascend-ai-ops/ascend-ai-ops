"""Join a live scrape failure to the shared-pool handover."""
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import time
from uuid import uuid4

import ray
from assistant_drill import Desk
from blackout_review import audit, recovery
from observability.live import api, query, wait
from pool_live import clock, exercise, get


class Exporter(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        epoch = self.server.epoch
        if not epoch:
            self.server.failed += 1
            self.send_error(503)
            return
        free = ray.available_resources()
        body = f'pool_epoch {epoch}\npool_online {free.get("online",0)}\npool_training {free.get("training",0)}\n'
        self.send_response(200)
        self.send_header("Content-Type","text/plain; version=0.0.4")
        self.end_headers()
        self.wfile.write(body.encode())


class Monitor:
    def __init__(self, server):
        self.server = server

    def observe(self, d, epoch):
        self.server.epoch = epoch
        limit = clock()+15_000_000_000
        while clock() < limit:
            up = query('up{job="evening"}')
            values = {k:query("pool_"+k) for k in ("epoch","online","training")}
            if (up == [int(bool(epoch))] and values["epoch"] == ([epoch] if epoch else [])
                    and values["online"] == ([0] if epoch else [])
                    and values["training"] == ([int(epoch>=2)] if epoch else [])):
                d["readings"].append(dict(values,up=up,at=clock(),failed=self.server.failed))
                return
            time.sleep(.08)
        raise TimeoutError((epoch,up,values))

    def attempt(self, d, service, phase):
        nonce = uuid4().hex
        due = clock()
        pid,seen,count = get(service.probe.remote(phase,nonce))
        online = ray.available_resources().get("online",0)
        if online or pid != d["owners"][0] or not count:
            raise RuntimeError("service unavailable")
        grant = get(service.reserve.remote(phase,nonce))
        if phase == "expired":
            time.sleep(.30)
        if phase == "revoked":
            get(service.withdraw.remote())
        checked,decision,result = get(service.consume.remote(phase,nonce))
        done = clock()
        d["probes"].append(dict(phase=phase,pid=pid,nonce=nonce,due=due,seen=seen,checked=checked,
                                count=count,online=online,decision=decision,revoked=phase=="revoked"))
        if result is not None:
            end,ids,retry = result
            d["alarms"].append([phase,pid,due,grant,end,done,ids,retry])

    def dispatch(self, d, service, phase):
        if phase == "busy":
            d.update(readings=[],probes=[],admission=[])
            self.observe(d,1)
        if phase == "other_free":
            self.observe(d,0)
            self.attempt(d,service,"expired")
            self.attempt(d,service,"revoked")
        self.attempt(d,service,phase)
        time.sleep(.2)

    def recover(self,d):
        d["flap"] = True
        for epoch in (0,2,0,3,4):
            self.observe(d,epoch)
            d["admission"].append(recovery(d["readings"]))
        if d["admission"] != [False,False,False,False,True]:
            raise RuntimeError("cannot readmit training")
        d["admitted_ns"] = clock()


def run(order=None, review=audit, output="/tmp/blackout.json", monitor_factory=Monitor):
    ray.init(num_cpus=3,resources={"training":1,"online":1},
             include_dashboard=False,object_store_memory=128*1024**2)
    try:
        wait(lambda: api("health")["database"] == "ok")
        api("datasources",dict(uid="ops-prom",name="Ops",type="prometheus",
                               access="proxy",url="http://127.0.0.1:9090"))
        with ThreadingHTTPServer(("127.0.0.1",8100),Exporter) as server:
            server.epoch, server.failed = -1,0
            Thread(target=server.serve_forever,daemon=True).start()
            try:
                with TemporaryDirectory() as directory, closing(Desk(directory)) as desk:
                    raw = json.dumps(exercise(Path(directory),desk,monitor_factory(server),order))
                    # Retain the raw evidence even if the independent checks reject this run.
                    Path(output).write_text(raw)
                    if os.environ.get("OPS_ADMISSION_SHA256"):
                        from hashlib import sha256
                        ready = dict(ready_ns=clock(), writer_sha256=sha256(raw.encode()).hexdigest())
                        Path("/signals/order-ready").write_text(json.dumps(ready))
                    print(review(json.loads(raw),os.environ["GITHUB_SHA"]))
            finally:
                server.shutdown()
    finally:
        ray.shutdown()


if __name__ == "__main__":
    run()
