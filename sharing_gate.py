"""Join verified per-host evidence with the current lab authorization and resource history."""
from dataclasses import replace

from alarm_review import require,same
from campaign import Pool,Trial,admit

CASES = ("start","confirm","missing","recover","confirm","stale","recover","confirm",
         "duplicate","recover","confirm","changed","recover","confirm","down","recover","confirm",
         "manual","return","confirm","revoked","recover","confirm","close")
WITH_VETO = CASES+("reopen","confirm","review","old_result","old_result","review")
MAX_MS = 5000
PREFIX = "ascend_ops_sharing_"


def readings(case,frame,at,expected):
    if case=="down":
        return {}
    values = {k:v.copy() for k,v in expected.items()}
    if case=="missing":
        del values["B/both"]["steps"]
    return dict(frame=frame,sequence=frame-int(case=="duplicate"),stamp=at-60000*int(case=="stale"),
                authorized=int(case not in ("revoked","close")),manual=int(case=="manual"),
                bandwidth=50 if case=="changed" else 100,values=values)


def lines(d):
    for k,v in d.items():
        if k!="values":
            yield PREFIX+k+" "+str(v)
    for key,values in d["values"].items():
        host,mode = key.split("/")
        for field,n in values.items():
            yield PREFIX+field+f'{{host="{host}",mode="{mode}"}} {n}'


def decode(rows):
    result = {"values":{}}
    for row in rows:
        labels = row["metric"].copy()
        name = labels.pop("__name__")
        require(labels.pop("job")=="sharing" and labels.pop("instance")=="127.0.0.1:8102","source")
        value = float(row["value"][1])
        require(value.is_integer() and value>=0,"invalid measurement")
        field = name.removeprefix(PREFIX)
        require(name=="up" or name.startswith(PREFIX),"foreign metric")
        dest = result
        if labels:
            require(set(labels)=={"host","mode"},"extra labels")
            dest = result["values"].setdefault(labels["host"]+"/"+labels["mode"],{})
        require(field not in dest,"duplicate metric")
        dest[field] = int(value)
    return result


def resource(bandwidth,authorized,active):
    # The 30-minute inventory is a simulated site fixture. Only the last link sample changes.
    history = [Pool(i*300,"pilot","cpu","local","last/ort","protected",4,2,100,3000) for i in range(7)]
    history[-1] = replace(history[-1],link_gbps=bandwidth,authorized=authorized)
    return admit(history,1800,Trial(),active=active)


class Gate:
    def __init__(self,expected,denied=None):
        self.denied = denied
        self.blocked = False
        self.expected = expected
        self.previous = -1
        self.streak = self.epoch = 0
        self.active = False
        self.stamp = -1

    def observe(self,d,now):
        reason = "eligible"
        if self.blocked:
            reason = "repeat_veto"
        elif d.get("up")!=1:
            reason = "down"
        elif set(d)!={"up","values","frame","stamp","sequence","authorized","manual","bandwidth"}:
            reason = "incomplete"
        elif d["sequence"]<=self.previous or d["stamp"]<=self.stamp:
            reason = "duplicate" if d["sequence"]<=self.previous else "stale"
        elif not 0<=now-d["stamp"]<=MAX_MS:
            reason = "stale"
        elif d["manual"]!=0:
            reason = "manual"
        elif self.denied is not None and same(d["values"],self.denied):
            self.blocked = True
            reason = "repeat_veto"
        elif not same(d["values"],self.expected):
            reason = "incomplete"
        else:
            pool = resource(d["bandwidth"],d["authorized"]==1,self.active)
            if pool["mode"]!="experiment":
                reason = pool["reason"]
        if d.get("up")==1:
            self.previous = max(self.previous,d.get("sequence",-1))
            if 0<=now-d.get("stamp",-1)<=MAX_MS:
                self.stamp = max(self.stamp,d.get("stamp",-1))
        self.streak = self.streak+1 if reason=="eligible" else 0
        start = self.streak>=2
        action = ("keep" if self.active else "open") if start else ("drain" if self.active else "hold")
        self.epoch += int(action=="open")
        self.active = start
        return dict(action=action,reason=reason,epoch=self.epoch,release=False)
