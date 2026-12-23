"""Reconstruct the monitoring wait, fallback and receipt clocks from independent sources."""
from pathlib import Path
import json
import sys
from alarm_review import require
from order_review import audit as audit_order

NS = 1_000_000


def check_stall(data):
    event = data["interruption"]
    before,after,remote = (event[k] for k in ("fault","restart","primary"))
    a,b = data["primary_checks"][1:3]
    start = data["states"][1]["at"]
    require(before["component"]==after["component"]=="grafana" and
            before["status"]=="paused" and after["status"]=="running" and
            before["pid"]==after["pid"]>0 and before["exit"]==after["exit"]==0 and
            (before["action"],after["action"])==("pause","unpause"),"wrong stalled process")
    require(start<before["start"]<before["end"]<a["due"]<=remote["start"]<a["at"]
            ==data["readings"][1]["at"] and a["at"]-a["due"]>=40*NS and
            a["decision"]=="timeout" and b["decision"]=="busy" and
            all(set(r)=={"phase","due","at","decision"} for r in (a,b)),
            "unexpected query or warning before arrival")
    require(data["alarms"][2][5]<after["start"]<=remote["end"]<event["checked"]
            and after["start"]-before["end"]>=2500*NS and after["start"]<after["end"]
            <event["checked"]<data["readings"][2]["at"] and
            remote["status"]==200 and remote["values"]==[1] and
            event["admitted_after_late"] is False,"late positive unlocked training")
    require(data["alarms"][1][5]<data["probes"][2]["due"],"alarm delivery order")
    return remote["end"],after["start"]


def checks(data,stalled=False):
    rows = data["primary_checks"]
    require([r["phase"] for r in rows]==["busy","other_free","moving","resumed"],"check coverage")
    if stalled:
        late,restoring = check_stall(data)
    else:
        require("interruption" not in data,"wrong fault protocol")
    durations,blocked,normal = [],[],[]
    for i,row in enumerate(rows):
        phase,_,probe,_,_,receipt,_,_ = data["alarms"][i]
        start,end = data["states"][i]["at"],data["states"][i+1]["at"]
        due,at = row["due"],row["at"]
        require(all(type(n) is int for n in (start,due,at,probe,receipt,end))
                and phase==row["phase"] and start<due<at<=probe<receipt<end,"alarm clock")
        if stalled and i in (1,2):
            # Both head-of-line delays are derived from the one outstanding call.
            blocked.append(late-due)
            require(blocked[-1]>250*NS,"serial wait would not miss deadline")
            until = rows[2]["due"] if i==1 else restoring
            normal.append(sum(due<=a[2] and a[6]<=until for a in data["api"]))
            require(normal[-1]>0,"missing inference during stall")
            durations.append(receipt-due)
            continue
        remote = row["primary"]
        call,reply,status,values = (remote[k] for k in ("start","end","status","values"))
        require(due<=call<reply<end,"watch clock")
        require(status==200 and values in ([0],[1]) or
                (status==0 or 500<=status<=599) and values is None,"unclassified response")
        if at-due>=40*NS:
            expected = "timeout"
        else:
            require(reply<=at,"premature decision")
            expected = "unavailable" if status!=200 else "responding" if values==[1] else "missing"
        require(row["decision"]==expected,"incorrect fallback")
        if i in (0,3):
            require("fault" not in row and status==200 and values==[1],"unhealthy reference")
        else:
            before,after = row["fault"],row["restart"]
            require(start<before["start"]<before["end"]<due<=call<after["start"]<after["end"]
                    <row["scrape_down_again"]<end and after["start"]-before["end"]>=500*NS,
                    "fault duration")
            require(after["status"]=="running" and after["pid"]>0 and after["exit"]==0,
                    "sidecar did not restart")
            if i==1:
                require(before["component"]==after["component"]=="grafana" and
                        before["status"]=="paused" and before["pid"]==after["pid"]
                        and (before["action"],after["action"])==("pause","unpause")
                        and reply>=after["start"] and reply-due>250*NS and status==200
                        and values==[0] and expected=="timeout","no late response from paused proxy")
            else:
                require(before["component"]==after["component"]=="prom" and
                        before["status"]=="exited" and before["pid"]==0 and before["exit"]==137
                        and (before["action"],after["action"])==("kill","start")
                        and 500<=status<=599 and reply<after["start"],"missing query failure")
            blocked.append(reply-due)
            normal.append(sum(due<=a[2] and a[6]<=after["start"] for a in data["api"]))
            require(normal[-1]>0,"inference lost during interruption")
        durations.append(receipt-due)
    return dict(including_monitor_ns=durations,primary_wait_ns=blocked,concurrent_batches=normal,
                missed_including_monitor=2*sum(v>250*NS for v in durations))


def canary(data):
    steps = data["steps"]
    trials = data["canary"]
    require(len(trials)==2,"missing comparison or rollback")
    previous = data["order"]["events"][-1]["at"]
    for step,row in enumerate(trials,3):
        digest = steps[step-1][3]
        require(row["owner"]==data["owners"][-1] and row["step"]==step
                and row["source"]==steps[step-2][3] and row["baseline"]==row["chosen"]==digest
                and row["program"]=="2792ed2bc7dbadc0dcf8dc6bd6d3b0be1a34ec6de26b375841d66468005527ba",
                "wrong checkpoint selection")
        require(previous<row["begin"]<row["compared_at"]<row["ready"]<row["committed_at"]
                <data["primary_checks"][-1]["due"],"canary timeline")
        previous = row["committed_at"]
        if step==3:
            require(row["method"]=="direct" and row["candidate"]==digest
                    and row["candidate_cpu_ns"]>0,"direct restore did not match")
        else:
            require(row["method"]=="full" and row["candidate"] is None
                    and row["candidate_cpu_ns"]==0,"rollback incomplete")
    return dict(verified_direct_step=3,rollback_step=4,duplicate_training_charged=False)


def audit(data,sha,run,*,stalled=False):
    summary = audit_order(data,sha,run,stalled=stalled)
    result = checks(data,stalled)
    if "state_audit" in data or run not in ("51406401589-1","51407173711-1"):
        from order_compat import source
        source(data)
        if (sha,run)!=("2cc1aafc2c6408c7a5960b7e0d615b43cb56b067","51408484254-1"):
            result.update(canary(data))
    intervals = result["including_monitor_ns"]
    missed = result["missed_including_monitor"]
    # Consumers of the original fields must see the same verdict as the CLI.
    return dict(summary,**result,dispatch_only_ns=summary["alarm_ns"],
                alarm_ns=intervals,restarted_pair_ns=intervals[1],late=missed,
                alarm_budget_met=missed==0,all_within_budget=missed==0)


if __name__=="__main__":
    result = audit(json.loads(Path(sys.argv[1]).read_bytes()),sys.argv[2],sys.argv[3],stalled="--stalled" in sys.argv[4:])
    print(json.dumps(result,sort_keys=True))
    if "--deadline" in sys.argv[4:] and not result["all_within_budget"]:
        raise SystemExit("alarm deadline including telemetry missed")
