"""Synthetic operator event sequence through two real monitoring services."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from time import monotonic_ns
from pathlib import Path
from threading import Thread
from urllib.parse import urlencode

if __package__:
    from .live import api, wait, query
    from .paths import CASES, History, decode, sample
else:
    from live import api, wait, query
    from paths import CASES, History, decode, sample

index = 0


class PathExporter(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_GET(self):
        current = index
        if CASES[current][0] == "offline":
            self.send_error(503)
            return
        lines = []
        for metric, labels, value in sample(current):
            names = ",".join(f'{k}="{v}"' for k,v in labels.items())
            lines.append(metric+("{"+names+"}" if names else "")+" "+str(value))
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.end_headers()
        self.wfile.write(("\n".join(lines)+"\n").encode())


def run(on_frame=None):
    global index
    index = 0
    server = ThreadingHTTPServer(("127.0.0.1",8101), PathExporter)
    Thread(target=server.serve_forever,daemon=True).start()
    try:
        raw = Path(__file__).with_name("paths.json").read_text()
        board = json.loads(raw.replace("${DS_PROMETHEUS}", "ops-prom"))
        board.pop("__inputs")
        uid = api("dashboards/db", {"dashboard":board, "overwrite":on_frame is not None})["uid"]
        panels = api("dashboards/uid/"+uid)["dashboard"]["panels"]
        exprs = [p["targets"][0]["expr"] for p in panels]
        expr = '{job="ascend-ops-path",__name__=~"up|ascend_ops_path_.*"}'
        path = "datasources/proxy/uid/ops-prom/api/v1/query?"+urlencode({"query":expr})
        records = []
        history = History(lambda: now[0]/1e9)
        now = [0]
        for index, (case, mode, route, count) in enumerate(CASES):
            def ready():
                rows = api(path)["data"]["result"]
                up = [float(r["value"][1]) for r in rows if r["metric"]["__name__"]=="up"]
                outage = case == "offline"
                frame, _ = decode(rows)
                if up != [int(not outage)] or frame != (None if outage else index):
                    return False
                lengths = [len(query(q)) for q in exprs]
                if lengths != ([1,0,0,0] if outage else [1,7,7,6 if case=="missing_mount" else 7]):
                    return False
                now[0] = monotonic_ns()
                result = history.observe(rows, authorized=True)
                if (result["mode"],result.get("path"),result.get("streams")) != (mode,route,count):
                    raise ValueError((case,result))
                records.append(dict(case=case, time_ns=now[0], rows=rows, series=lengths, decision=result))
                print("PATH",case,mode,route,count,"series",lengths,"write",result["apply"],flush=True)
                return True
            wait(ready)
            if on_frame is not None:
                on_frame(index, records[-1])
        data = dict(commit=os.environ.get("GITHUB_SHA","local"), events=records, release=False)
        if on_frame is None:
            Path("/tmp/pathtrace.json").write_text(json.dumps(data))
        return data
    finally:
        server.shutdown()


if __name__ == "__main__":
    run()
