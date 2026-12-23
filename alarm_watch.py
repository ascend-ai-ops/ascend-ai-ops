"""Bound primary telemetry latency while retaining the eventual result for audit."""
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from time import monotonic_ns
from urllib.error import HTTPError

WAIT_NS = 40_000_000


def read_primary(read):
    start = monotonic_ns()
    try:
        status, values = 200, read()
    except HTTPError as exc:
        status, values = exc.code, None
        exc.close()
    except OSError:
        status, values = 0, None
    return dict(start=start, end=monotonic_ns(), status=status, values=values)


class Watch:
    """One outstanding query per station. No authorization is issued by this class."""
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = None

    def sample(self, phase, read):
        due = monotonic_ns()
        if self.pending is not None and not self.pending.done():
            return dict(phase=phase,due=due,decision="busy",at=monotonic_ns())
        self.pending = self.pool.submit(read_primary,read)
        try:
            result = self.pending.result(timeout=max(0,(due+WAIT_NS-monotonic_ns())/1e9))
        except TimeoutError:
            result = None
        at = monotonic_ns()
        if result is None or at-due >= WAIT_NS:
            decision = "timeout"
        elif result["status"] != 200:
            decision = "unavailable"
        elif result["values"] != [1]:
            decision = "missing"
        else:
            decision = "responding"
        return dict(phase=phase,due=due,decision=decision,at=at)

    def close(self):
        self.pool.shutdown()
