"""Host supervisor. No Docker socket or host credentials inside the experiment."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

clock = time.monotonic_ns


def docker(*args):
    return subprocess.check_output(["docker",*args],text=True,timeout=25).strip()


def control(name,folder,burst):
    proc = subprocess.Popen(["docker","exec",name,"python","-u","order_live.py"])

    def await_marker(marker):
        until = clock()+180_000_000_000
        while not (folder/marker).exists():
            if proc.poll() is not None or clock()>until:
                raise RuntimeError("unreached "+marker)
            time.sleep(.005)

    def change(target,verb,destination):
        start = clock()
        docker(verb,target)
        state = json.loads(docker("inspect","--format","{{json .State}}",target))
        row = dict(action=verb,component=target[len(name)+1:],start=start,end=clock(),
                   status=state["Status"],pid=state["Pid"],exit=state["ExitCode"])
        tmp = folder/"host.tmp"
        tmp.write_text(json.dumps(row))
        tmp.replace(folder/destination)

    try:
        events = [
                ("other_free","grafana","pause","unpause"),
                ("moving","prom","kill","start")]
        if burst:
            events = [("burst","grafana","pause","unpause")]
        for phase,sidecar,action,restore in events:
            await_marker(phase+"-inject")
            target = name+"-"+sidecar
            change(target,action,phase+"-ready")
            await_marker(phase+"-begin")
            # The outage duration does not depend on the alarm completing.
            delay = 2.5 if burst else .50
            if burst and os.environ.get("METER_PROTOCOL")=="slices":
                delay = 3.25
            time.sleep(delay)
            change(target,restore,phase+"-restored")
        if proc.wait(timeout=150):
            raise RuntimeError("order failed")
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)


if __name__=="__main__":
    control(sys.argv[1],Path(sys.argv[2]),sys.argv[3]=="2")
