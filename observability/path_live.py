"""Synthetic operator event sequence through two real monitoring services."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread
from urllib.parse import urlencode

from live import api, wait, query
from paths import CASES, decide, sample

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


def run():
    global index
    server = ThreadingHTTPServer(("127.0.0.1",8101), PathExporter)
    Thread(target=server.serve_forever,daemon=True).start()
    try:
        raw = Path(__file__).with_name("paths.json").read_text()
        board = json.loads(raw.replace("${DS_PROMETHEUS}", "ops-prom"))
        board.pop("__inputs")
        uid = api("dashboards/db", {"dashboard":board, "overwrite":False})["uid"]
        panels = api("dashboards/uid/"+uid)["dashboard"]["panels"]
        exprs = [p["targets"][0]["expr"] for p in panels]
        expr = '{job="ascend-ops-path",__name__=~"up|ascend_ops_path_.*"}'
        path = "datasources/proxy/uid/ops-prom/api/v1/query?"+urlencode({"query":expr})
        for index, (case, mode, route, count) in enumerate(CASES):
            def ready():
                rows = api(path)["data"]["result"]
                up = [float(r["value"][1]) for r in rows if r["metric"]["__name__"]=="up"]
                outage = case == "offline"
                frame, result = decide(rows,case in ("stable","stable_again"),True)
                if up != [int(not outage)] or frame != (None if outage else index):
                    return False
                if (result["mode"],result.get("path"),result.get("streams")) != (mode,route,count):
                    raise ValueError((case,result))
                lengths = [len(query(q)) for q in exprs]
                if lengths != ([1,0,0,0] if outage else [1,7,7,6 if case=="missing_mount" else 7]):
                    return False
                print("PATH",case,mode,route,count,"series",lengths,"write",result["apply"],flush=True)
                return True
            wait(ready)
    finally:
        server.shutdown()


if __name__ == "__main__":
    run()
