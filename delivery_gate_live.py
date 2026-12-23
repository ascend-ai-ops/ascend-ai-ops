"""Observe the running Ray job through Prometheus and the Grafana proxy before routing."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import os
from pathlib import Path
from threading import Thread
from time import monotonic_ns as clock,sleep

import ray
from ray.util.placement_group import placement_group,remove_placement_group

from delivery_turn import program
from delivery_gate import Gate,STEPS,NAMES,readings,prior,task
from observability.live import api,query,wait
from slot_live import get
from slot_protocol import sha
from slot_review import need


class Exporter(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_GET(self):
        frame = self.server.current
        if not frame:
            self.server.failed += 1
            self.send_error(503)
            return
        data = "".join(f"dispatch_gate_{k} {v}\n" for k,v in frame.items())
        self.send_response(200)
        self.send_header("Content-Type","text/plain; version=0.0.4")
        self.end_headers()
        self.wfile.write(data.encode())


@contextmanager
def collector():
    wait(lambda:api("health")["database"]=="ok")
    api("datasources",dict(uid="ops-prom",name="Ops",type="prometheus",access="proxy",
                           url="http://127.0.0.1:9090"))
    with ThreadingHTTPServer(("127.0.0.1",8100),Exporter) as server:
        server.current,server.failed = None,0
        Thread(target=server.serve_forever,daemon=True).start()
        try:
            yield server
        finally:
            server.shutdown()


def resource_sample(root,bound,n,previous):
    fs = os.statvfs(root)
    def group(path):
        return sha([bound,os.stat(path).st_dev])
    return dict(at=clock(),scope=sha([bound,n]),free=ray.available_resources().get("CPU",0),
                space=fs.f_bavail*fs.f_frsize,fs=group(root),
                partitions=[group(root/k) for k in ("ordinary.db","priority.db")],
                mtu=int(Path("/sys/class/net/lo/mtu").read_text()),prior=prior(previous))


def observe(server,epoch,probe,fault):
    published = readings(epoch,probe) if fault!="down" else {}
    before = server.failed
    server.current = published
    limit = clock()+2_750_000_000
    while clock()<limit:
        up = query('up{job="evening"}')
        values = {k:query("dispatch_gate_"+k) for k in NAMES}
        if published:
            if up==[1] and all(values[k]==[v] for k,v in published.items()):
                return {k:v[0] for k,v in values.items()},1
        elif server.failed>before and up==[0] and not any(values.values()):
            return {},0
        sleep(.045)
    raise RuntimeError("live scrape did not confirm expected lab conditions")


def reserve(actors,workers,name,order,n,probe):
    nonce = sha([order,n,probe])
    begin = clock()
    replies = get([a.pulse.remote(nonce) for a in actors])
    end = clock()
    expected = [[nonce,w[0],w[1]] for w in workers]
    if name=="expired":
        sleep(.21)
    return dict(permit=sha([order,name]),withdrawn=name=="withdraw",challenge=nonce,
                match=replies==expected,workers=[r[1] for r in replies],replies=replies,
                at=begin,returned=end)


def exercise(bound,keys,actors,workers,invoke,expanded=False):
    from handoff_pair import pair,reconcile
    root = Path("/tmp/routing")
    root.mkdir()
    policy = Gate(bound)
    rows = []
    with collector() as server,pair(root,bound,"routing",keys,True) as stores:
        # Wait for the first actual scrape before timing the observation window.
        wait(lambda:query('up{job="evening"}')==[0])
        for n,(scenario,variation) in enumerate(program(expanded),1):
            fault,name,cmd = STEPS[scenario-1]
            occupied = None
            try:
                if fault=="busy":
                    occupied = placement_group([{"CPU":1}])
                    get(occupied.ready())
                wait(lambda:ray.available_resources().get("CPU",0)==int(fault!="busy"))
                probe = resource_sample(root,bound,n,rows[-1] if rows else None)
                observed,up = observe(server,n,probe,fault)
                received = clock()
                fallback = reserve(actors,workers,name,bound,n,probe) if name else None
                frame = dict(order=bound,epoch=n,probe=probe,command=cmd,up=up,observed=observed,
                             failures=server.failed,received=received,fallback=fallback,used=clock())
                decision = policy.apply(n,frame,frame["used"])
                result = invoke(n,dict(task(scenario,decision["mode"]),**variation),stores)
                rows.append(dict(result,frame=frame,routing=decision))
            finally:
                if occupied is not None:
                    remove_placement_group(occupied)
        accepted = sorted(row for store in stores for row in store.seal())
    with pair(root,bound,"routing",keys) as both:
        manifest = reconcile(both,bound,"routing",keys)
        need(not manifest["unconfirmed"] and accepted==manifest["accepted"],"not closed")
    return rows,accepted,{"routing":sha(manifest)}
