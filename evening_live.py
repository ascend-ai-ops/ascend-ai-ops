"""Single-host Ray actors with a dedicated idle tenant and live monitoring."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from pathlib import Path
import json
import os
import time
import numpy as np
import ray

from ray_ascend.actor_survey import ActorSurvey
from ray_ascend.capabilities import snapshot
from observability.live import api, query, wait
from uuid import uuid4
from alarm_reserve import Permit, CASES, observe, alarms, verify
from evening import ARMS, replay, trace, simulate

STATUS = dict(epoch=0, completed=0, available=True)
UP = 'up{job="evening"}'


class Probe(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        s = STATUS.copy()
        if not s["available"]:
            self.send_error(503)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.end_headers()
        self.wfile.write(("evening_epoch %d\nevening_completed %d\n" %
                          (s["epoch"], s["completed"])).encode())


@ray.remote(num_cpus=1, max_restarts=0)
class Slot:
    def __init__(self, role):
        self.role = role
        self.calls = 0
        self.permit = Permit(role)

    def standby(self, challenge):
        return dict(actor=self.identity(), role=self.role, calls=self.calls, challenge=challenge)

    def grant(self, case):
        return self.permit.grant(case, time.monotonic())

    def revoke(self):
        self.permit.revoke()

    def emergency(self, case, tick, group):
        if not self.permit.consume(case, tick, group, time.monotonic()):
            return []
        return self.work(group)

    def identity(self):
        return ray.get_runtime_context().get_actor_id()

    def probe(self, request):
        return dict(actor=self.identity(), role=self.role, request=request, probe=snapshot())

    def work(self, group):
        if self.role == "dedicated":
            raise PermissionError("dedicated tenant")
        self.calls += 1
        kind = group[0][1]
        if len(group) > 1:
            assert len(group) == 2 and kind == group[1][1] and kind in ("alarm", "api")
            assert kind == "api" or group[0][2] == group[1][2]
        x = np.concatenate([np.random.default_rng(j[0]).normal(size=(128, 64)) for j in group])
        target = x[:, 0] + x[:, 1]
        w = np.zeros(64)
        if kind == "train":
            for _ in range(4):
                w -= .1 * (x.T @ (x @ w - target)) / len(x)
            valid = np.mean((x @ w - target)**2) < np.mean(target**2)
            return [(group[0][0], bool(valid))]
        w[:2] = 1
        correct = ((x @ w > 0) == (target > 0)).reshape(len(group), 128)
        return [(job[0], bool(mask.all())) for job, mask in zip(group, correct)]

    def count(self):
        return self.calls


def monitor(tick, completed):
    # The injected outage consumes one logical window. Reopen after two fresh epochs.
    if tick == 9:
        STATUS["available"] = False
        wait(lambda: query(UP) == [0] and query("evening_completed") == [])
        return False
    for _ in range(2 if tick == 10 else 1):
        STATUS.update(available=True, epoch=STATUS["epoch"]+1, completed=completed)
        deadline = time.monotonic() + 20
        while query("evening_epoch") != [STATUS["epoch"]]:
            if time.monotonic() >= deadline:
                raise TimeoutError("no fresh scrape")
            time.sleep(.15)
        if query(UP) != [1] or query("evening_completed") != [completed]:
            raise ValueError("unconfirmed state")
    return True


def run():
    wait(lambda: api("health")["database"] == "ok")
    api("datasources", dict(uid="ops-prom", name="Ops", type="prometheus",
                            access="proxy", url="http://127.0.0.1:9090"))
    server = ThreadingHTTPServer(("127.0.0.1", 8100), Probe)
    Thread(target=server.serve_forever, daemon=True).start()
    ray.init(num_cpus=3, include_dashboard=False, object_store_memory=128*1024**2)
    actors = {role: Slot.remote(role) for role in ("a", "b", "dedicated")}
    ids = {k: ray.get(v.identity.remote()) for k, v in actors.items()}
    survey = ActorSurvey(ids, 20000)
    facts = survey.summarize(ray.get([v.probe.remote(survey.request(k)) for k, v in actors.items()]))
    assert facts["device_binding"] == "unverified"
    data = dict(commit=os.environ["REVISION"], actors=len(ids), results={}, auto_promote=False)

    def execute(batch):
        return ray.get([actors[k].work.remote(j) for k, j in zip(("a", "b"), batch)], timeout=15)

    for peak, arm in [(7, a) for a in ARMS] + [(20, a) for a in ("paired", "balanced", "closing")]:
        report = replay(arm, trace(peak), execute, monitor)
        monitor(24, len(report["receipts"]))
        assert report == simulate(arm, peak) and report["held"] == [9]
        data["results"][f"{arm}-{peak}"] = report
        print("RESULT", arm, report["scores"], "pending", report["unfinished"], flush=True)
    data["reserve"] = {}
    for case in CASES:
        workers = ("a", "b")
        initial = dict(zip(workers, ray.get([actors[k].count.remote() for k in workers])))
        evidence = {}
        def primary(tick, completed):
            ok = monitor(tick, completed)
            if tick == 8:
                evidence["granted"] = ray.get(actors["a"].grant.remote(case))
            if tick == 10:
                evidence["recovery_epochs"] = STATUS["epoch"] - evidence.pop("before_recovery")
            return ok

        def backup(tick, waiting, receipts):
            evidence["before_recovery"] = STATUS["epoch"]
            assert [j for j in waiting if j[1:3] == ("alarm", tick)] == alarms()
            challenge = uuid4().hex
            start = time.monotonic()
            rows = ray.get([actors[k].standby.remote(challenge) for k in workers], timeout=3)
            if case == "stale":
                rows[0]["challenge"] = "previous"
            expected = {k: initial[k] + sum(w == i for _, w, _ in receipts)
                        for i, k in enumerate(workers)}
            fresh = observe(rows, {k: ids[k] for k in workers}, challenge,
                            expected, time.monotonic() - start)
            evidence.update(fresh=fresh, revoked=case == "revoked")
            if case == "revoked" or not fresh:
                ray.get(actors["a"].revoke.remote())
            def attempt():
                return ray.get(actors["a"].emergency.remote(case, tick, alarms()), timeout=3)
            reply = attempt() if fresh else []
            evidence.update(accepted=bool(reply), replayed=bool(attempt()))
            return reply

        evidence["report"] = replay("closing", trace(7), execute, primary, backup)
        monitor(24, len(evidence["report"]["receipts"]))
        data["reserve"][case] = evidence
        print("RESERVE", case, evidence["report"]["scores"], flush=True)
    verify(data["reserve"], data["results"]["closing-7"])
    data["shared_calls"] = sum(ray.get([actors[k].count.remote() for k in ("a", "b")]))
    total = sum(len(r["receipts"]) for r in data["results"].values())
    assert data["shared_calls"] == total + sum(len(e["report"]["receipts"]) for e in data["reserve"].values())
    data["dedicated_calls"] = ray.get(actors["dedicated"].count.remote())
    assert data["dedicated_calls"] == 0
    data["confirmed_epochs"] = STATUS["epoch"]
    assert data["confirmed_epochs"] == 25 * (len(data["results"]) + len(CASES))
    for actor in actors.values():
        ray.kill(actor)
    wait(lambda: ray.available_resources().get("CPU", 0) == 3)
    data["returned"] = 3
    Path("/tmp/evening.json").write_text(json.dumps(data))
    print("EVENING", json.dumps(data), flush=True)
    ray.shutdown()
    server.shutdown()


if __name__ == "__main__":
    run()
