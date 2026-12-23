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
pipeline = "before_commit" in snapshot
if pipeline:
    sequence = ("normal","before_commit","missing","reuse","mismatch","down","after_commit")
workorders = "blind" in snapshot
if workorders:
    sequence = ("open","blind","missing","repeat_attempt","known","review","recovered",
                "extra_charge","late","conflict","down","restored")
stage = 0


def export(index):
    mode = sequence[index]
    if workorders:
        source = {"missing":"blind","repeat_attempt":"blind","extra_charge":"recovered","restored":"conflict"}
        values = snapshot[source.get(mode,mode)]
        lines = [f"ascend_handoff_frame {index}","ascend_handoff_expected 12"]
        for field,value in values.items():
            if mode=="missing" and field=="w_unavailable":
                continue
            value += int(mode=="repeat_attempt" and field=="w_reissued")
            value += int(mode=="extra_charge" and field=="w_posted")
            lines.append(f'ascend_handoff_events{{mode="desk",kind="{field}"}} {value}')
        return ("\n".join(lines)+"\n").encode()
    if pipeline:
        dataset = snapshot[mode if mode in ("normal","after_commit") else "before_commit"]
        lines = [f"ascend_handoff_frame {index}","ascend_handoff_expected 72"]
        for policy,values in dataset.items():
            for field,value in values.items():
                if mode=="missing" and policy=="decoupled" and field=="cut_retry":
                    continue
                if mode=="reuse" and (policy,field) in (("pruned","cut_retry"),("capped","cut_bill")):
                    value += 1
                if mode=="mismatch" and policy=="serial" and field=="cut_total":
                    value += 1
                lines.append(f'ascend_handoff_events{{mode="{policy}",kind="{field}"}} {value}')
        return ("\n".join(lines)+"\n").encode()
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
    if pipeline:
        dashboard = json.loads((ROOT/"service-confirmation.json").read_bytes())
    if workorders:
        dashboard = json.loads((ROOT/"recipient.json").read_bytes())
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
    if pipeline:
        held = [["HandoffHeld",m] for m in sorted(snapshot["before_commit"])]
        checks = [[],held,sorted(held+[["HandoffReceiptMissing",""]]),
                  sorted(held+[["HandoffHeldReuse","capped"],["HandoffHeldReuse","pruned"]]),
                  sorted(held+[["HandoffCutMismatch","serial"]]),[["HandoffScrapeDown",""]],
                  [alert for alert in held if alert[1]!="serial"]]
    if workorders:
        pending = ["WorkOrderPending","desk"]
        dispute = ["WorkOrderDispute","desk"]
        checks = [[pending],[pending],[["HandoffReceiptMissing",""],pending],
                  [pending,["WorkOrderRetry","desk"]],[["WorkOrderReview","desk"]],[],[],
                  [["WorkOrderBilling","desk"]],[],[dispute],[["HandoffScrapeDown",""]],[dispute]]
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
