"""Reconstruct the monitoring wait, fallback and receipt clocks from independent sources."""
from pathlib import Path
import json
import sys
from alarm_review import require
from order_review import audit as audit_order

NS = 1_000_000


def checks(data):
    rows = data["primary_checks"]
    require([r["phase"] for r in rows]==["busy","other_free","moving","resumed"],"check coverage")
    durations,blocked,normal = [],[],[]
    for i,row in enumerate(rows):
        phase,_,probe,_,_,receipt,_,_ = data["alarms"][i]
        start,end = data["states"][i]["at"],data["states"][i+1]["at"]
        due,at = row["due"],row["at"]
        remote = row["primary"]
        call,reply,status,values = (remote[k] for k in ("start","end","status","values"))
        require(phase==row["phase"] and start<due<at<=probe<receipt<end
                and due<=call<reply<end,"watch clock")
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


def audit(data,sha,run):
    summary = audit_order(data,sha,run)
    result = checks(data)
    return dict(summary,**result,all_within_budget=result["missed_including_monitor"]==0)


if __name__=="__main__":
    result = audit(json.loads(Path(sys.argv[1]).read_bytes()),sys.argv[2],sys.argv[3])
    print(json.dumps(result,sort_keys=True))
    if "--deadline" in sys.argv[4:] and not result["all_within_budget"]:
        raise SystemExit("alarm deadline including telemetry missed")
