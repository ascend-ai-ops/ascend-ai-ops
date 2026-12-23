"""Drive fault-injected snapshots through real Prometheus rules and the Grafana proxy."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread
from urllib.parse import urlencode

from live import api,wait

ROOT = Path(__file__).parent
snapshot = json.loads(Path("/work/delivery-metrics.json").read_bytes())
sequence = ("normal","missing","extra","down","restored")
stage = 0


def export(index):
    mode = sequence[index]
    lines = [f"ascend_handoff_frame {index}"]
    for name,counts in snapshot.items():
        for kind,v in counts.items():
            if mode=="missing" and name=="standby" and kind=="recovered":
                continue
            value = v+int(mode=="extra" and name=="writer" and kind=="billed")
            lines.append(f'ascend_handoff_events{{mode="{name}",kind="{kind}"}} {value}')
    return ("\n".join(lines)+"\n").encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_GET(self):
        index = stage
        if sequence[index]=="down":
            self.send_error(503)
            return
        self.send_response(200)
        self.send_header("Content-Type","text/plain; version=0.0.4")
        self.end_headers()
        self.wfile.write(export(index))


def query(expr):
    data = api("datasources/proxy/uid/ops-prom/api/v1/query?"+urlencode({"query":expr}))
    return [(r["metric"],float(r["value"][1])) for r in data["data"]["result"]]


def panels(board):
    result = {}
    for panel in board["panels"]:
        readings = query(panel["targets"][0]["expr"])
        values = {m["mode"]:v for m,v in readings}
        if len(readings)!=len(values):
            raise ValueError("duplicate series")
        result[str(panel["id"])] = values
    return result


def alarms():
    return sorted([m["alertname"],m.get("mode","")] for m,v in query('ALERTS{alertstate="firing"}') if v==1)


def main():
    global stage
    server = ThreadingHTTPServer(("127.0.0.1",8102),Handler)
    Thread(target=server.serve_forever,daemon=True).start()
    wait(lambda: api("health")["database"]=="ok")
    api("datasources",dict(uid="ops-prom",name="Ops",type="prometheus",access="proxy",
                           url="http://127.0.0.1:9090"))
    dashboard = json.loads((ROOT/"handoff.json").read_bytes())
    uid = api("dashboards/db",dict(dashboard=dashboard,overwrite=False))["uid"]
    board = api("dashboards/uid/"+uid)["dashboard"]
    trace = []
    def ready():
        if [v for m,v in query('up{job="handoff"}')]!=[int(stage!=3)]:
            return False
        if [v for m,v in query('ascend_handoff_frame')]!=([stage] if stage!=3 else []):
            return False
        return alarms()==desired
    checks = [[],[["HandoffReceiptMissing",""]],[["HandoffBillingMismatch","writer"]],
              [["HandoffScrapeDown",""]],[]]
    for stage,desired in enumerate(checks):
        wait(ready)
        data = panels(board)
        trace.append(dict(name=sequence[stage],alerts=alarms(),panels=data,
                          up=[v for m,v in query('up{job="handoff"}')]))
        print(sequence[stage],sum(map(len,data.values())),trace[-1]["alerts"],flush=True)
    server.shutdown()
    Path("/tmp/handoff-trace.json").write_text(json.dumps(trace,sort_keys=True)+"\n")


if __name__=="__main__":
    main()
