"""One isolated lease per Ray actor. Never mount a customer's checkpoint for the lab."""
from time import monotonic_ns

from alarm_review import require
from lease_ledger import SCOPE
from order_planning import stable

POLICY = ("v1",1,"auto",5,0)
SLICE = 16
LIMIT = 6*SLICE


def qualified(order,desk,now):
    record = order.track[-1]
    slot = desk.control.execute("SELECT count(*) FROM leases WHERE closed IS NULL").fetchone()
    return (desk.snapshot(SCOPE)==POLICY and slot==(0,) and not order.returning
            and record["name"]=="frame-6" and record["steady"] is True
            and isinstance(record["plans"]["deploy"],dict) and record["plans"]["deploy"]["auto_apply"] is False
            and stable(order.readings,now) and order.free()==[2,1,0])


class Gate:
    def __init__(self,scope,clock=monotonic_ns):
        self.scope = scope
        self.clock = clock
        self.next = 0
        self.revoked = False
        self.until = clock()+15_000_000_000

    def claim(self,scope,index):
        if scope!=self.scope or self.revoked or self.clock()>=self.until:
            return "denied"
        if type(index)!=int or index!=self.next or index*SLICE>=LIMIT:
            return "denied"
        self.next += 1
        return "claimed"

    def cancel(self,scope):
        require(scope==self.scope,"different trial")
        self.revoked = True
