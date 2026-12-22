"""Run in the private network namespace shared with both monitoring servers."""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from threading import Thread
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).parent
REPORT = json.loads((ROOT.parent / "examples/load-candidate.json").read_text())["summary"]
FIELDS = ("charged_commands", "retry_commands", "reclaimed_leases", "interrupted_leases")
state = "full"


def metrics():
    lines = ["ascend_ops_quota_active_leases 0"]
    sums = [0, 0, 0, 0]
    for arm, tenants in REPORT["quota"]["totals"].items():
        for tenant, row in tenants.items():
            vals = row["calls"], row["retried"], row["calls"] // 4, row["expired"] // 4
            for i, (field, count) in enumerate(zip(FIELDS, vals)):
                sums[i] += count
                lines.append(f'ascend_ops_quota_{field}_total{{arm="{arm}",tenant="{tenant}"}} {count}')
    assert sums == REPORT["telemetry"]["final"], sums
    return lines


class Exporter(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if state == "down":
            self.send_error(503)
            return
        lines = metrics()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.end_headers()
        self.wfile.write(("\n".join(lines[:-1] if state == "missing" else lines) + "\n").encode())


def api(path, data=None):
    auth = base64.b64encode(("admin:" + os.environ["GF_SECURITY_ADMIN_PASSWORD"]).encode())
    request = Request("http://127.0.0.1:3000/api/" + path,
                      data=json.dumps(data).encode() if data else None,
                      headers={"Authorization": "Basic " + auth.decode(), "Content-Type": "application/json"})
    with urlopen(request, timeout=4) as res:
        return json.load(res)


def wait(check):
    deadline = time.monotonic() + 55
    while True:
        try:
            if check():
                return
        except OSError:
            if time.monotonic() >= deadline:
                raise
        if time.monotonic() >= deadline:
            raise TimeoutError(check)
        time.sleep(1)


def query(expr):
    path = "datasources/proxy/uid/ops-prom/api/v1/query?" + urlencode({"query": expr})
    return [float(item["value"][1]) for item in api(path)["data"]["result"]]


def main():
    global state
    assert len(metrics()) == 17
    server = ThreadingHTTPServer(("127.0.0.1", 8100), Exporter)
    Thread(target=server.serve_forever, daemon=True).start()
    wait(lambda: api("health")["database"] == "ok")
    api("datasources", dict(uid="ops-prom", name="Ops", type="prometheus",
                            access="proxy", url="http://127.0.0.1:9090"))
    board = json.loads((ROOT / "grafana.json").read_text().replace("${DS_PROMETHEUS}", "ops-prom"))
    board.pop("__inputs")
    uid = api("dashboards/db", {"dashboard": board, "overwrite": False})["uid"]
    panels = api("dashboards/uid/" + uid)["dashboard"]["panels"]
    exprs = [panel["targets"][0]["expr"] for panel in panels]
    count = 'job_instance:ascend_ops_quota_counters:count{job="ascend-ops-cpu"}'
    alert = 'ALERTS{alertname="AscendOpsCpuQuotaIncomplete",alertstate="firing"}'
    for state, up, expected, alarm in (("full", 1, [16], []), ("missing", 1, [15], [1]),
                                       ("down", 0, [], []), ("restored", 1, [16], [])):
        wait(lambda: query(exprs[0]) == [up] and query(count) == expected and query(alert) == alarm)
        values = [query(expr) for expr in exprs]
        if expected == [16]:
            assert [len(v) for v in values] == [1, 1, 4, 4, 4, 4]
            assert [sum(v) for v in values] == [1, 0] + REPORT["telemetry"]["final"]
        print(state, "up", up, "series", expected, "alert", alarm, "panel totals",
              [sum(v) if v else None for v in values], flush=True)
    server.shutdown()


if __name__ == "__main__":
    main()
