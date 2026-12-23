"""Expose one bounded, correlated observation to Prometheus and retrieve it via Grafana."""
from http.server import HTTPServer, BaseHTTPRequestHandler
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlencode

if __package__:
    from .live import api, wait
else:
    from live import api, wait

ACTIVE = Path("/tmp/scrape.json")


class Exporter(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_GET(self):
        text = json.loads(ACTIVE.read_bytes()) if ACTIVE.exists() else None
        if text is None:
            self.send_error(503)
            return
        self.send_response(200)
        self.send_header("Content-Type","text/plain; version=0.0.4")
        self.end_headers()
        self.wfile.write(text.encode())


def vector(expr,at):
    path = "datasources/proxy/uid/ops-prom/api/v1/query?"
    body = api(path+urlencode({"query":expr,"time":at}))
    return body["data"]["result"]


def collect(text):
    pending = ACTIVE.with_suffix(".tmp")
    pending.write_text(json.dumps(text))
    pending.replace(ACTIVE)
    issued = time.time()
    end = time.monotonic()+6
    while time.monotonic()<end:
        at = time.time()
        marks = vector('timestamp(up{job="ascend-ops-path"})',at)
        # Do not return a scrape newer than the query instant, even at a millisecond boundary.
        if len(marks)==1 and issued<float(marks[0]["value"][1])<=at:
            rows = vector('{job="ascend-ops-path",__name__=~"up|ascend_ops_path_.*|site_binding"}',at)
            return dict(issued=issued,scraped=float(marks[0]["value"][1]),at=at,rows=rows)
        time.sleep(.12)
    raise TimeoutError("no fresh scrape")


if __name__=="__main__":
    if sys.argv[1]=="setup":
        wait(lambda: api("health")["database"]=="ok")
        api("datasources",dict(uid="ops-prom",name="Ops",type="prometheus",
                               access="proxy",url="http://127.0.0.1:9090"))
        wait(lambda: bool(vector('up{job="ascend-ops-path"}',time.time())))
    elif sys.argv[1]=="serve":
        with HTTPServer(("127.0.0.1",8101),Exporter) as srv:
            srv.serve_forever()
    else:
        print(json.dumps(collect(json.load(sys.stdin))))
