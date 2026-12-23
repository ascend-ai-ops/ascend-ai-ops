"""Drive fault-injected snapshots through real Prometheus rules and the Grafana proxy."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from copy import deepcopy
import json
from pathlib import Path
from threading import Thread
from urllib.parse import urlencode

from live import api,wait

ROOT = Path(__file__).parent
snapshot = json.loads(Path("/work/delivery-metrics.json").read_bytes())
sequence = ("normal","missing","extra","down","restored")
confirmed = "quiet/shared" in snapshot
if confirmed:
    sequence = sequence[:3]+("unconfirmed",)+sequence[3:]
missing = "flush/adaptive" if confirmed else "standby"
extra = "writer/shared" if confirmed else "writer"
stage = 0


def export(index):
    mode = sequence[index]
    lines = [f"ascend_handoff_frame {index}",f"ascend_handoff_expected {144 if confirmed else 36}"]
    for name,counts in snapshot.items():
        for kind,v in counts.items():
            if mode=="missing" and name==missing and kind=="recovered":
                continue
            value = v+int(mode=="extra" and name==extra and kind=="billed")
            value -= int(mode=="unconfirmed" and name=="transport/dedicated" and kind=="confirmed")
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
    if confirmed:
        dashboard.update(uid="delivery-proof",title="回执分流与计量确认 · CPU 复测")
        for i,(kind,title) in enumerate([("diverted","独立线程处理批次"),("posted_timely","按时完成计量确认"),
                                         ("confirmed","源端已确认计量")],10):
            panel = deepcopy(dashboard["panels"][i-10])
            panel.update(id=i,title=title)
            panel["gridPos"].update(y=21,h=10)
            panel["targets"][0]["expr"] = f'ascend_handoff_events{{job="handoff",kind="{kind}"}}'
            dashboard["panels"].append(panel)
        for panel in dashboard["panels"]:
            panel["gridPos"].update(y=(panel["id"]-1)//3*11,h=11)
        Path("/tmp/delivery-proof.json").write_text(json.dumps(dashboard,indent=2,ensure_ascii=False)+"\n")
    uid = api("dashboards/db",dict(dashboard=dashboard,overwrite=False))["uid"]
    board = api("dashboards/uid/"+uid)["dashboard"]
    trace = []
    def ready():
        if [v for m,v in query('up{job="handoff"}')]!=[int(sequence[stage]!="down")]:
            return False
        if [v for m,v in query('ascend_handoff_frame')]!=([stage] if sequence[stage]!="down" else []):
            return False
        return alarms()==desired
    checks = [[],[["HandoffReceiptMissing",""]],[["HandoffBillingMismatch",extra]],
              [["HandoffScrapeDown",""]],[]]
    if confirmed:
        checks.insert(3,[["HandoffProofMismatch","transport/dedicated"]])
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
