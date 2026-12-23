"""Generate a bounded investigation queue from verified matched ordinary service losses."""
import json
from delivery_pressure import pressure_schedule
from slot_protocol import MS,SLO


def losses(source):
    pairs = {}
    for n,(case,row) in enumerate(zip(pressure_schedule(source["seed"]),source["records"]),1):
        pairs.setdefault(case["block"],{})[case["mode"]] = (n,case,row)
    for block,modes in pairs.items():
        _,_,control = modes["shared"]
        gen,case,row = modes["adaptive"]
        def late(r,e):
            return e["state"]!="accept" or e["finished"]-r["begin"]>MS*(10*e["index"]+SLO["batch_ms"])
        for old,e in zip(control["events"],row["events"]):
            i = e["index"]
            if i%16==0 or late(control,old) or not late(row,e):
                continue
            due = row["begin"]+i*10*MS
            stamps = {k:e[k]-due for k in ("returned","enqueued","started","writing","finished","accounted") if k in e}
            deadline = SLO["batch_ms"]*MS
            stage = next((k for k,t in stamps.items() if t>deadline),e["state"])
            # A missed batch that precedes the injected wait cannot be its consequence.
            injection = row["events"][case["at"]]
            barrier = {"writer":injection.get("started"),
                       "flush":injection.get("flush",[None,None])[1],
                       "transport":injection.get("transport",[None,None])[1]}.get(case["site"])
            prior = barrier is not None and e.get("finished",row["finish"])<barrier
            yield dict(window=gen,block=block,index=i,site=case["site"],approval=case["approval"],
                       old=case["old"],first_late=stage,elapsed_ns=stamps,before_intervention=prior,
                       probe="repeat_without_hold" if prior else "reverse_arm_order",
                       approval_required=True,release=False)


if __name__=="__main__":
    from pressure_archive import capture,TEST
    print(json.dumps(list(losses(capture(TEST,"confirmed")[1])),indent=2))
