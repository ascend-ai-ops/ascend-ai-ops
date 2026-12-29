"""Feed actual pool occupancy and business transitions into a pinned, plan-only compiler."""
import os
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic_ns

from lease_ledger import SCOPE
from order_flow import OrderFlow
from site_probe import dispatch_boundary, dispatch_inputs


def stable(points,now,*,start_epoch=5):
    if len(points)!=2:
        return False
    first,last = points
    return (0<last["at"]-first["at"]<=2_000_000_000 and 0<=now-last["at"]<1_000_000_000
            and first["failed"]==last["failed"] and first["epoch"]==[start_epoch] and last["epoch"]==[start_epoch+1]
            and all(s["up"]==[1] and s["training"]==[1] and s["online"]==[0] and s["free"]==[2,1,0]
                    for s in points))


def confirmed_after_return(points, now, confirmed_at, free, *, start_epoch=5):
    """A new occupation invalidates even recent samples of the same free vector."""
    if confirmed_at is None or now <= confirmed_at:
        return False
    visible = [p for p in points if confirmed_at < p["at"] <= now]
    return stable(visible, now, start_epoch=start_epoch) and all(p["free"] == free for p in visible)


def plans(compiler,site,requests,snapshot,free,returning,steady):
    _,enabled,mode,epoch,frozen = snapshot
    available = free[0]
    def apply(req,reserve,volatile):
        current = dict(site,epoch=epoch,mode=mode,security="clear" if enabled and not frozen else "hold",
                       free=available,reserve=reserve,volatile=volatile)
        try:
            plan = compiler(current,dict(req,epoch=epoch))
        except PermissionError:
            return "hold"
        except ValueError as error:
            if str(error)!="cannot fit while retaining active and protected capacity":
                raise
            return "capacity"
        if plan["auto_apply"] is not False or plan["epoch"]!=epoch:
            raise ValueError("unexpected plan")
        return plan
    deploy,adopt = requests
    protected = site["reserve"]
    return dict(snapshot_only=apply(deploy,protected,False),
                deploy=apply(deploy,protected+returning,not steady),
                adopt=apply(adopt,protected+returning,not steady))


class LiveOrder(OrderFlow):
    def __init__(self,run):
        super().__init__(run)
        from serving import compile_plan
        self.compiler = compile_plan
        folder = Path("/lab/placement")
        self.site,self.deploy,self.adopt = [json.loads((folder/f"{name}.json").read_bytes())
                                           for name in ("site","deploy","adopt")]
        self.track = []
        self.readings = []
        self.returning = 0
        self.compiler_hash = sha256(Path("/lab/serving.py").read_bytes()).hexdigest()

    @staticmethod
    def free():
        import ray
        rays = ray.available_resources()
        return [rays.get(k,0) for k in ("CPU","training","online")]

    def sample(self,name,snapshot):
        start = monotonic_ns()
        free = self.free()
        steady = stable(self.readings,monotonic_ns())
        decisions = plans(self.compiler,self.site,[self.deploy,self.adopt],snapshot,free,self.returning,steady)
        self.track.append(dict(name=name,policy=snapshot,free=free,returning=self.returning,
                               steady=steady,start=start,end=monotonic_ns(),plans=decisions))

    def mark(self,desk,name,*results):
        super().mark(desk,name,*results)
        self.sample(name,self.events[-1]["snapshot"])

    def healthy(self,desk,ledger):
        # One training lease is scheduled to return after project approval.
        self.returning = 1
        super().healthy(desk,ledger)

    def resumed(self,desk):
        self.returning = 0
        super().resumed(desk)

    def drained(self,desk,monitor):
        self.sample("released",desk.snapshot(SCOPE))
        for epoch in (5,6):
            monitor.observe(dict(readings=self.readings),epoch)
            self.readings[-1]["free"] = self.free()
            self.sample("frame-"+str(epoch),desk.snapshot(SCOPE))

        if os.environ.get("SLOT_TRIAL")=="1":
            from returned_slot_live import exercise
            self.slot_trial = exercise(self,desk,monitor)
        elif os.environ.get("SLOT_TRIAL")=="reentry":
            from reentry_live import exercise
            self.reentry = exercise(self,desk,monitor)

    def retain_service(self, desk, ledger, data):
        """Decide while the client is still sending, using only the returned lease and current policy."""
        from planning_review import identity

        released, _, frame = self.track[-3:]
        plan = frame["plans"]["deploy"]
        version, mode, epoch = desk.current(SCOPE)
        state = data["states"][-1]
        step, owner, generation, closed, checkpoint = ledger.db.execute("""
            SELECT step,owner,epoch,closed,digest FROM progress JOIN leases USING(token)
            ORDER BY step DESC LIMIT 1""").fetchone()
        reserve = self.site["reserve"]
        free = int(frame["free"][0])
        if not (released["name"] == "released" and state["owner"] == owner and not state["alive"]
                and state["service_alive"] and state["free"] == frame["free"]
                and (step, generation, closed) == (4, epoch, "released")
                and mode == "auto" and frame["policy"] == (version, 1, mode, epoch, 0)
                and frame["steady"] and frame["returning"] == 0 and free >= reserve > 0
                and confirmed_after_return(self.readings, monotonic_ns(), released["end"], frame["free"])
                and isinstance(plan, dict) and plan["tenant"] == SCOPE[0]
                and plan["epoch"] == epoch and plan["auto_apply"] is False):
            raise PermissionError("unconfirmed plan, policy or training return")
        host, digest, limits = dispatch_inputs(self.run, data["commit"])
        data["container_limits"] = dict(at=monotonic_ns(), **limits)
        boundary = dispatch_boundary(host, digest, limits, int(data["capacity"][0]), free,
                                     reserve, frame["returning"])
        action, = boundary["allowed_actions"]
        return dict(scope=[*SCOPE, self.run], revision=data["commit"], epoch=epoch,
                    site=boundary, observed_ns=data["container_limits"]["at"],
                    action=action, actor=data["owners"][0], additional_slots=0,
                    frame=frame["name"], planned_ns=frame["end"], plan_sha256=identity(plan),
                    protected_cpu_slots=reserve, free=free, returning=frame["returning"],
                    reviewable_slots=free-reserve, deployment="hold",
                    returned=dict(step=step, owner=owner, epoch=generation, lease=closed,
                                  checkpoint_sha256=checkpoint, exit_and_free_observed_ns=state["at"]),
                    issued_ns=monotonic_ns())

    def finish(self,desk,d):
        super().finish(desk,d)
        if hasattr(self,"reentry"):
            d["reentry"] = self.reentry
        if hasattr(self,"slot_trial"):
            d["slot_trial"] = self.slot_trial
        if getattr(self,"inspect_states",False):
            from order_state import inspect_order
            d["state_audit"] = inspect_order(desk)
        d["planning"] = dict(compiler=self.compiler_hash,readings=self.readings,track=self.track,
                             apply=False)
