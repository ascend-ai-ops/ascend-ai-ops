"""One instant in a private network namespace. Route loaded panels through Grafana's proxy."""
import base64
from hashlib import sha256
import json
import math
import os
import sys
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen


GRAFANA = "http://127.0.0.1:3000/api/"
PROM = "http://127.0.0.1:9090"
PROXY = GRAFANA + "datasources/proxy/uid/ops-prom"
SOURCE = {"uid": "ops-prom", "type": "prometheus"}
TARGET = {"job": "order-history", "instance": "archive-52459599721-1"}
PREFIX = "ascend_ops_order_history_"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def api(url, body=None):
    request = Request(url, data=None if body is None else json.dumps(body).encode())
    if url.startswith(GRAFANA):
        user = "admin:" + os.environ["GF_SECURITY_ADMIN_PASSWORD"]
        request.add_header("Authorization", "Basic " + base64.b64encode(user.encode()).decode())
        request.add_header("Content-Type", "application/json")
    with urlopen(request, timeout=4) as response:
        return json.load(response)


def query(endpoint, expr, at):
    params = urlencode({"query": expr, "time": at})
    reply = api(endpoint + "/api/v1/query?" + params)
    require(reply["status"] == "success" and reply["data"]["resultType"] == "vector"
            and not reply.get("warnings"), "invalid instant query")
    values = {}
    for row in reply["data"]["result"]:
        labels = row["metric"].copy()
        name = labels.pop("__name__")
        stamp, raw = row["value"]
        require(type(raw) is str, "invalid Prometheus sample")
        value = float(raw)
        require(stamp == at and math.isfinite(value) and labels.pop("job") == TARGET["job"]
                and labels.pop("instance") == TARGET["instance"], "unexpected sample source or time")
        value = int(value) if value.is_integer() else value
        if name in ("up", "node_textfile_scrape_error", PREFIX + "verified_series"):
            require(not labels and name not in values, "ambiguous collector or snapshot")
            values[name] = value
        elif name == PREFIX + "review_action":
            require(set(labels) == {"action", "domain"} and name not in values, "ambiguous duty task")
            values[name] = dict(labels, read_only=value)
        else:
            require(name.startswith(PREFIX) and set(labels) == {"kind"}, "unexpected series")
            group = values.setdefault(name, {})
            require(labels["kind"] not in group, "duplicate reading")
            group[labels["kind"]] = value
    return values


def first_scrape():
    # Poll readiness only. A failed or incomplete scrape is not a reason to rerun the handoff.
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            ready = api(GRAFANA + "health")["database"] == "ok"
            with urlopen(PROM + "/-/ready", timeout=4) as response:
                ready = ready and response.status == 200
        except OSError:
            ready = False
        if ready:
            at = int(time.time())
            data = query(PROM, '{__name__=~"up|node_textfile_scrape_error|ascend_ops_order_history_.+"}', at)
            if data:
                return at, data
        time.sleep(1)
    raise TimeoutError("monitoring services did not become ready")


def main():
    original = json.load(sys.stdin)
    at, readings = first_scrape()
    health = {name: readings.pop(name) for name in ("up", "node_textfile_scrape_error", PREFIX + "verified_series")}
    require(health == {"up": 1, "node_textfile_scrape_error": 0, PREFIX + "verified_series": 66},
            "textfile scrape failed")
    raw = json.dumps(readings, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    health["readings_sha256"] = sha256(raw).hexdigest()
    settings = dict(SOURCE, name="Ops", access="proxy", url=PROM)
    api(GRAFANA + "datasources", settings)
    source = api(GRAFANA + "datasources/uid/ops-prom")
    require(all(source[key] == value for key, value in settings.items()), "wrong Grafana data source")
    saved = api(GRAFANA + "dashboards/db", dict(dashboard=original, overwrite=False))
    board = api(GRAFANA + "dashboards/uid/ascend-ops-order-history")["dashboard"]
    require(saved["uid"] == board["uid"] == original["uid"] and len(board["panels"]) == 16,
            "wrong dashboard")
    panels = []
    for panel, pinned in zip(board["panels"], original["panels"], strict=True):
        require(panel["id"] == pinned["id"] and panel["datasource"] == pinned["datasource"] == SOURCE
                and panel["targets"] == pinned["targets"], "changed panel query")
        target, = panel["targets"]
        require(target["instant"] is True and target["range"] is False, "expected instant panel")
        expr = target["expr"]
        result = query(PROXY, expr, at)
        metric, = result
        require(readings.pop(metric) == result[metric], "panel disagrees with scrape")
        panels.append(dict(id=panel["id"], expr_sha256=sha256(expr.encode()).hexdigest(),
                           metric=metric, values=result[metric]))
    require(not readings, "unclaimed Prometheus readings")
    print(json.dumps(dict(query_unix_s=at, target=TARGET, scrape=health, dashboard=board["uid"],
                          datasource=source["uid"], panels=panels), allow_nan=False))


if __name__ == "__main__":
    main()
