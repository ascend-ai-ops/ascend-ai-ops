"""Rebuild the reservation and spending curve solely from observed operation boundaries."""
from hashlib import sha256
import json

from restart_review import require, same


def digest(data):
    return sha256(json.dumps(data,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def inspect(flow):
    log = flow["failover"]
    require(len(log["windows"])==8,"durable window count")
    operations = iter(log["operations"])
    balance = flow["budget"]["cap"]
    state = dict(count=0,step_count=0,completed=0,held=0,available=balance,
                 phase="idle",floor=0,restore_left=1)
    previous = flow["start"]
    pids = set()
    crashes = denied = races = 0

    def operation(op,n,cut="",race=False,reason=None):
        nonlocal previous,crashes,denied,races
        entry = next(operations,None)
        require(entry and (entry["op"],entry["n"],entry["cut"])==(op,n,cut)
                and previous<entry["at"]<flow["end"] and same(entry["status"],state),"budget boundary")
        previous = entry["at"]
        expected = [(42,reason)] if reason else [(-9 if cut else 0,"")]
        if race:
            races += 1
            expected.append((42,"restore consumed" if op=="restore" else "already dispatched"))
        require(sorted((code,note) for _,code,note in entry["exits"])==sorted(expected),"worker exit")
        owner = None
        for pid,code,note in entry["exits"]:
            require(type(pid)==int and pid>0 and pid not in pids,"repeated worker identity")
            pids.add(pid)
            crashes += int(code==-9)
            denied += int(code==42)
            if code!=42:
                owner = pid
        return owner

    for n,(event,decision,slot) in enumerate(zip(flow["attempts"],flow["budget"]["decisions"],
                                               log["windows"]),1):
        first,last = event["first"],event["last"]
        step = event["step"]
        line = flow["lines"][step-1]
        item = slot["intent"]
        require(same(item,dict(n=n,event=line["event"],allowed=first["allowed"],
                               epoch=decision["epoch"],tick=item["tick"])),"intent subject")
        if n==1:
            operation("reserve",n,"during")
        require(previous<item["tick"]<first["start"],"reservation clock")
        held = line["size"] if first["allowed"] else 0
        state.update(count=n,step_count=state["step_count"]+1,phase="reserved",
                     held=held,available=balance-held)
        operation("reserve",n,"after" if n==2 else "")
        require(item["tick"]<=previous<first["start"],"dispatch before hold")
        state["phase"] = "observed"
        owner = operation("dispatch",n,"after" if n in (3,7,8) else "",True)
        require(owner==slot["owner"] and last["end"]<previous,"concurrent sender")
        require(slot["preview"]==digest(dict(event,reply=None)),"observation digest")
        side = first["decision"]["route"]
        ledger = dict(grants=[],trace=[])
        if side:
            rows = flow["endpoints"][step-1]["logs"][side]
            ledger = {k:[r for r in rows[k] if r[0]<=first["seq"]] for k in ledger}
            require(ledger["trace"][-1][2]<previous,"endpoint after return")
        receipt = dict(intent=item,reply=event["reply"]) if event["armed"] else None
        require(slot["evidence"]==digest(dict(receipt=receipt,ledger=ledger)),"evidence digest")
        if n==3:
            operation("settle",n,reason="missing or unrelated customer receipt")
            operation("dispatch",n,reason="already dispatched")
        if n==4:
            operation("settle",n,"during")
        balance -= decision["debit"]
        state.update(phase="idle",available=balance,held=0)
        if decision["action"]=="advance":
            state.update(completed=step,step_count=0)
        if decision["action"]=="await_authority":
            state.update(floor=decision["epoch"])
        operation("settle",n,"after" if n==5 else "")
        if n==5:
            operation("settle",n,reason="no unsettled observation")
    require(previous<flow["stages"][3]["at"],"restore before delivery")
    previous = flow["stages"][3]["at"]
    operation("restore",0,"during")
    state["restore_left"] = 0
    owner = operation("restore",0,"after",True)
    operation("restore",0,reason="restore consumed")
    require(next(operations,None) is None and owner==log["recovery_owner"]
            and previous<flow["stages"][4]["at"],"recovery identity")
    return dict(controller_crashes=crashes,denied_workers=denied,contests=races)
