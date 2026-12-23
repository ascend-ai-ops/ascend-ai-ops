"""Insert two real monitoring process failures into the shared CPU order."""
import json
from pathlib import Path
from time import monotonic_ns, sleep
from alarm_watch import Watch
from blackout_live import Monitor
from observability.live import query, wait


def signal(name):
    Path("/signals",name).touch(exist_ok=False)


def receive(name):
    path = Path("/signals",name)
    deadline = monotonic_ns()+30_000_000_000
    while not path.exists():
        if monotonic_ns() > deadline:
            raise TimeoutError(name)
        sleep(.005)
    return json.loads(path.read_bytes())


def primary():
    return query('up{job="evening"}')


class Outage(Monitor):
    def __init__(self,server):
        super().__init__(server)
        self.watch = Watch()

    def attempt(self,d,service,phase):
        if phase in ("expired","revoked"):
            return super().attempt(d,service,phase)
        row = {}
        if phase in ("other_free","moving"):
            signal(phase+"-inject")
            row["fault"] = receive(phase+"-ready")
            signal(phase+"-begin")
        row.update(self.watch.sample(phase,primary))
        # Liveness alone never extends an alarm grant. All paths require a fresh
        # challenge, unconsumed scope and the original service identity.
        super().attempt(d,service,phase)
        row["primary"] = self.watch.pending.result(timeout=6)
        if "fault" in row:
            row["restart"] = receive(phase+"-restored")
            wait(lambda: primary()==[0])
            row["scrape_down_again"] = monotonic_ns()
        d.setdefault("primary_checks",[]).append(row)
        if phase=="resumed":
            self.watch.close()
