"""Pair GC experiments and account for time between windows."""
from matrix_gc import analyze
from clock_review import END,DEADLINE


def summarize(data,sha,mode):
    result=analyze(data,sha,mode)
    events=data["gc_events"]
    if len(events)%2 or any(not (a[1]=="start" and b[1]=="stop" and a[2]==b[2]
                                 and type(a[0]) is int and type(b[0]) is int and a[0]<=b[0])
                           for a,b in zip(events[::2],events[1::2])):
        raise ValueError("incomplete collection")
    runs=data["runs"]
    starts=[r["start"] for r in runs]
    if any(b-a<END for a,b in zip(starts,starts[1:])):
        raise ValueError("window overlap")
    if mode=="defer":
        for start,end in zip(starts,starts[1:]+[events[-1][0]+1]):
            if not any(a[2]==2 and start+END<=a[0] and b[0]<end
                       for a,b in zip(events[::2],events[1::2])):
                raise ValueError("no post-window collection")
    steps=sum(b<=END for r in runs for a,b in r["training"]["updates"])
    good=sum(16 for r in runs for due,_,end,_ in r["records"] if end<=END and end-due<=DEADLINE)
    result.update(steps=steps,timely=good,first_to_last_start_ns=starts[-1]-starts[0],
                  gc_ns=sum(b[0]-a[0] for a,b in zip(events[::2],events[1::2])))
    return result


def compare(normal,defer,sha,mode="defer"):
    if (normal["cpus"]!=defer["cpus"] or
            any((x["checkpoint"],x["initial"])!=(y["checkpoint"],y["initial"])
                for x,y in zip(normal["runs"],defer["runs"]))):
        raise ValueError("different conditions")
    return [summarize(d,sha,mode) for d,mode in [(normal,"normal"),(defer,mode)]]
