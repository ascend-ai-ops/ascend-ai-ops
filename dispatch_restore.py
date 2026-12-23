"""Withdraw the proposer and the active queue independently during a live isolated drill."""
from dispatch_policy import Ready,stream


def simultaneous(seed):
    rows = stream(seed,"retry")
    # Hold a cohort until the same arrival timestamp to keep work queued on fast engines.
    ids = [rid for _,rid,_,retry in rows if retry]
    first = min(t for t,rid,_,ret in rows if rid in ids and not ret)
    shifted = []
    for t,rid,chunk,retry in rows:
        if rid in ids:
            t = first+(1_000_000 if retry else 0)
        shifted.append([t,rid,chunk,retry])
    return sorted(shifted)


class Revert(Ready):
    def __init__(self,items,decision,first,log):
        if (decision["policy"]!="restore-fifo" or decision["method"]!="retain-P0"
                or decision["release"] is not False or decision["from"]!="protected"
                or decision["goal"]!="G1-protected-wait" or decision["choices"]!={"P0":"retry","P1":"protected"}
                or first not in ("method","policy")):
            raise PermissionError("no rollback order")
        super().__init__(items,decision["from"])
        self.goal = decision["goal"]
        self.method = "P1"
        self.choices = decision["choices"].copy()
        self.epoch = dict(method=1,policy=1)
        self.log = log
        self.change = [first,"policy" if first=="method" else "method"]

    def ticket(self,kind):
        return [kind,self.epoch[kind],self.goal,getattr(self,kind)]

    def allowed(self,ticket):
        return ticket==self.ticket(ticket[0])

    def recommend(self,ticket):
        if ticket[0]!="method" or not self.allowed(ticket):
            return "withdrawn"
        return self.choices[ticket[-1]]

    def revoke(self,kind,prior):
        if prior!=self.ticket(kind) or self.epoch[kind]!=1:
            raise PermissionError("stale rollback")
        self.epoch[kind] += 1
        setattr(self,kind,"P0" if kind=="method" else "fifo")

    def choose(self,tick):
        if self.change:
            planned = self.peek(tick)
            if len(self.pending)>=20 and (not self.log or len(self.trace)>=self.log[-1]["index"]+5):
                kind = self.change.pop(0)
                tickets = {k:self.ticket(k) for k in ("method","policy")}
                self.revoke(kind,tickets[kind])
                try:
                    self.revoke(kind,tickets[kind])
                except PermissionError:
                    pass
                else:
                    raise RuntimeError("replayed withdrawal")
                valid = {k:self.allowed(v) for k,v in tickets.items()}
                if valid[kind]:
                    raise RuntimeError("retired authority reused")
                # A method withdrawal leaves the dispatch ticket usable. An obsolete
                # dispatch ticket must be discarded and the same queue reconsidered.
                selected = planned if valid["policy"] else self.peek(tick)
                self.log.append(dict(kind=kind,index=len(self.trace),tick=tick,backlog=len(self.pending),
                    previous_offer=self.recommend(tickets["method"]),offer=self.recommend(self.ticket("method")),
                    before=tickets,valid=valid,replay="refused",planned=planned,selected=selected,
                    after={k:self.ticket(k) for k in tickets}))
                self.pending.remove(selected)
                self.sent.add(self.items[selected][1])
                self.trace.append([tick,selected])
                return selected
        return super().choose(tick)
