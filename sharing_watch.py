"""Deploy lab gauges into Prometheus and Grafana. Only an offline evidence reader may run."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
from pathlib import Path
import select
import subprocess
import sys
from threading import Thread
import time
from urllib.parse import urlencode

from alarm_review import require,same
from cut_review import fingerprint
from sharing_evidence import load,replay,table
from sharing_repeat import denied_table
from sharing_gate import WITH_VETO,Gate,decode,lines,readings


def worker(epoch):
    rows = table(replay(load()))
    result = dict(epoch=epoch,pid=os.getpid(),table=fingerprint(rows))
    print(json.dumps(result),flush=True)
    response = "expired"
    if select.select([sys.stdin],[],[],5)[0]:
        response = "drained" if sys.stdin.readline().strip()==str(epoch) else "invalid"
    print(json.dumps(dict(result,response=response)),flush=True)


def millis():
    return time.time_ns()//1_000_000


class Collector(ThreadingHTTPServer):
    failures = 0

    def handle_error(self,request,client_address):
        self.failures += 1
        super().handle_error(request,client_address)


class Export(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_GET(self):
        case,frame = self.server.stage
        if case=="down":
            self.send_error(503)
            return
        source = self.server.denied if case=="review" else self.server.verified
        values = readings(case,frame,millis(),source)
        self.send_response(200)
        self.send_header("Content-Type","text/plain; version=0.0.4")
        self.end_headers()
        self.wfile.write(("\n".join(lines(values))+"\n").encode())


def live(manager=None):
    from observability.live import api,wait,query
    expected = table(replay(load()))
    denied = denied_table()
    gate = Gate(expected,denied) if manager is None else manager.connect(expected,denied)
    server = Collector(("127.0.0.1",8102),Export)
    server.stage,server.verified = (WITH_VETO[0],0),expected
    server.denied = denied
    Thread(target=server.serve_forever,daemon=True).start()
    proc = None
    events = []
    try:
        wait(lambda:api("health")["database"]=="ok")
        api("datasources",dict(uid="ops-prom",name="Ops",type="prometheus",access="proxy",url="http://127.0.0.1:9090"))
        board = json.loads(Path("observability/sharing.json").read_bytes())
        uid = api("dashboards/db",{"dashboard":board,"overwrite":False})["uid"]
        panels = api("dashboards/uid/"+uid)["dashboard"]["panels"]
        exprs = [p["targets"][0]["expr"] for p in panels]
        require(exprs==[p["targets"][0]["expr"] for p in board["panels"]],"dashboard")
        path = "datasources/proxy/uid/ops-prom/api/v1/query?"+urlencode(
            {"query":'{job="sharing",__name__=~"up|ascend_ops_sharing_.*"}'})
        for index,case in enumerate(WITH_VETO):
            server.stage = (case,index)
            def ready():
                rows = api(path)["data"]["result"]
                values = decode(rows)
                if case=="down":
                    if values.get("up")!=0 or "frame" in values:
                        return False
                elif values.get("frame")!=index or values.get("up")!=1:
                    return False
                gauges = [sorted(query(q)) for q in exprs]
                buffer[:] = [rows,values,gauges]
                return True
            buffer = []
            wait(ready)
            rows,values,gauges = buffer
            now = millis()
            decision = gate.observe(values,now)
            receipt = None
            if decision["action"]=="open":
                require(proc is None,"overlapping readers")
                proc = subprocess.Popen([sys.executable,"-B",__file__,"worker",str(gate.epoch)],
                       stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env={"PATH":os.environ["PATH"]})
                receipt = json.loads(proc.stdout.readline())
                require(receipt["pid"]==proc.pid and receipt["table"]==fingerprint(expected),"wrong reader")
                if manager is not None:
                    manager.accept()
            elif decision["action"]=="drain":
                require(proc is not None,"no reader")
                if proc.poll() is None:
                    proc.stdin.write(str(gate.epoch)+"\n")
                    proc.stdin.flush()
                receipt = json.loads(proc.stdout.readline())
                require(proc.wait(timeout=5)==0,"reader exit")
                proc = None
                if manager is not None:
                    manager.retire(receipt)
            events.append(dict(case=case,rows=rows,now=now,gauges=gauges,decision=decision,receipt=receipt))
            print(case,decision,flush=True)
        require(proc is None,"orphan reader")
        require(server.failures==0,"exporter connection failure")
        out = dict(events=events,rev=os.environ["GITHUB_SHA"],key=os.environ["RUN_KEY"],exprs=exprs,release=False)
        if manager is not None:
            out["authority"] = manager.report()
        Path("/tmp/watch.json").write_text(json.dumps(out,separators=(",",":")))
    finally:
        if proc is not None:
            proc.stdin.close()
            proc.wait(timeout=8)
        server.shutdown()


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="worker":
        worker(int(sys.argv[2]))
    else:
        live()
