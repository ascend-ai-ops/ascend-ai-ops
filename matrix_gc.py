"""Find overlap between Python collections and the worst wait per window."""
import json
import os
from pathlib import Path
from matrix_guard import inspect
from clock_review import END


def analyze(data,sha,mode):
    verdict=inspect(data,sha)
    if data["gc_mode"]!=mode:
        raise ValueError("mode")
    events=data["gc_events"]
    intervals=[]
    for a,b in zip(events,events[1:]):
        if a[0]>b[0] or a[1]==b[1]:
            raise ValueError("collection order")
        if a[1]=="start":
            if b[1]!="stop" or a[2]!=b[2]:
                raise ValueError("collection phase")
            intervals.append((a[0],b[0],a[2]))
    if not intervals and mode!="buffer":
        raise ValueError("missing collection probe")
    stalls=[]
    for i,r in enumerate(data["runs"],1):
        start=r["start"]
        due,begin,end,_=max(r["records"],key=lambda x:x[1]-x[0])
        if mode=="defer" and any(a<start+END and b>start for a,b,_ in intervals):
            raise ValueError("collection during deferred trial")
        if begin-due>=20_000_000:
            overlap=sum(max(0,min(b,start+begin)-max(a,start+due)) for a,b,_ in intervals)
            stalls.append(dict(window=i,model=r["model"],engine=r["engine"],wait=begin-due,
                               gc_overlap=overlap,execution=end-begin))
    return dict(mode=mode,collections=len(intervals),stalls=stalls,
                decisions={m:d["guarded"] for m,d in verdict["results"].items()})


if __name__=="__main__":
    for mode in ("normal","defer","buffer"):
        d=json.loads(Path(f"matrix-{mode}.json").read_bytes())
        print("GC_AUDIT",analyze(d,os.environ["GITHUB_SHA"],mode))
