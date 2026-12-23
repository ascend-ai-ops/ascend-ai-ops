"""Scoped service changes around the existing shared-pool handover."""
from dataclasses import asdict, replace
from time import monotonic_ns
from lease_ledger import SCOPE
from lease_bill import Line, match_epochs
from tenant_drill import JOB

NEIGHBOUR = (JOB.tenant,"west")


def refusal(fn, *args):
    try:
        fn(*args)
    except PermissionError:
        return "denied"
    raise RuntimeError("unguarded action")


class OrderFlow:
    duty = "security-duty"

    def __init__(self, run):
        self.run = run
        self.events = []

    def mark(self, desk, name, *results):
        self.events.append(dict(at=monotonic_ns(), name=name, scope=SCOPE,
                                snapshot=desk.snapshot(SCOPE), results=results))

    def open(self, desk):
        desk.configure(NEIGHBOUR,"v1")
        desk.open_request(NEIGHBOUR,"repair","pump")
        desk.open_request(SCOPE,"repair","pump")
        desk.open_request(SCOPE,"prior","valve")
        try:
            desk.submit(SCOPE,"prior",True)
        except TimeoutError:
            self.mark(desk,"open",desk.intent(SCOPE,"prior")[2])
        else:
            raise RuntimeError("reply should be missing")

    def freeze(self, desk):
        self.mark(desk,"frozen",refusal(desk.submit,SCOPE,"repair"),
                  refusal(desk.reconcile,SCOPE,"prior"),desk.submit(NEIGHBOUR,"repair"))
        desk.change(SCOPE,"v2",mode="manual")
        self.mark(desk,"takeover",refusal(desk.open_request,SCOPE,"denied","pump"))

    def healthy(self, desk, ledger):
        self.mark(desk,"telemetry_restored",refusal(ledger.issue,"early",1000),
                  refusal(desk.submit,SCOPE,"repair"),
                  refusal(desk.incident,SCOPE,"alert",self.duty,True))

    def manual(self, desk, ledger):
        self.mark(desk,"reviewed",refusal(ledger.issue,"early",1000),
                  refusal(desk.open_request,SCOPE,"denied","pump"))
        desk.change(SCOPE,"v1",mode="auto")
        self.mark(desk,"rollback",desk.submit(SCOPE,"repair"),
                  desk.reconcile(SCOPE,"prior"),desk.reconcile(SCOPE,"prior"))

    def resumed(self, desk):
        desk.open_request(SCOPE,"fresh","pump")
        self.mark(desk,"resumed",desk.submit(SCOPE,"fresh"))

    def finish(self, desk, d):
        # Synthetic billing receives the interrupted attempt first. Preserve both
        # the late replacement charge and its predecessor's explicit reversal.
        a,b = d["owners"][2:]
        lines = [Line(f"step-{n}",*SCOPE,self.run,n,a if n<=3 else b,1) for n in range(1,5)]
        lines.append(replace(lines[2],event="replacement",owner=b))
        lines.append(replace(lines[2],event="cancel",units=-1,reverses="step-3"))
        lines.append(lines[-1])
        epochs = [1,1,1,5,5,1,1]
        meter = [dict(line=asdict(line),epoch=e) for line,e in zip(lines,epochs)]
        outcomes = [match_epochs(d["steps"],d["leases"],self.run,meter[:n])
                    for n in range(4,8)]
        d["order"] = dict(run=self.run, contract=asdict(JOB), events=self.events,
                          tickets=desk.tool.execute("""SELECT id,tenant,project,request,version,asset
                              FROM tickets ORDER BY id""").fetchall(),
                          intents=desk.control.execute("""SELECT tenant,project,request,version,epoch,
                              status,receipt FROM intents ORDER BY project,request""").fetchall(),
                          incidents=desk.control.execute("SELECT * FROM incidents").fetchall(),
                          meter=meter,outcomes=outcomes)
