"""Experiment on deterministic predictions only. No execution or retries of an external tool."""
from collections import OrderedDict
import time

TTL = 20_000_000
CAPACITY = 8


def key(x,revision,native):
    return (revision,x.dtype if native else str(x.dtype),x.shape,x.tobytes())


class Window:
    """Single model, checkpoint, runtime and batch schema for the entire window."""
    def __init__(self,model,items,start,enabled,native=False):
        self.native = native
        self.model,self.items,self.start,self.enabled = model,items,start,enabled
        self.memo = OrderedDict()
        self.events = []

    def __call__(self,x):
        index = len(self.events)
        due,rid,_,retry = self.items[index]
        return self.predict(x,index,due,rid,retry,rid%2,int(retry and rid%5==0))

    def predict(self,x,index,due,rid,retry,tenant,revision):
        cpu = time.thread_time_ns()
        source = -1
        if self.enabled:
            # A changed authorization revision invalidates this request's previous entry.
            ident = tenant,rid
            payload = key(x,revision,self.native)
            saved = self.memo.pop(ident,None)
            checked = time.monotonic_ns()-self.start
            if retry and saved and saved[0]==payload and checked<saved[1]:
                source = saved[2]
                result = saved[3].copy()
            else:
                result = self.model(x)
                if not retry and checked<due+TTL:
                    self.memo[ident] = payload,due+TTL,index,result.copy()
                    if len(self.memo)>CAPACITY:
                        self.memo.popitem(last=False)
        else:
            checked = time.monotonic_ns()-self.start
            result = self.model(x)
        self.events.append([checked,source,len(self.memo),time.thread_time_ns()-cpu])
        return result


class Adapter:
    def __init__(self,enabled,native=False):
        self.native = native
        self.enabled = enabled
        self.windows = []

    def __call__(self,fn,items,start):
        cache = Window(fn,items,start,self.enabled,self.native)
        self.windows.append(cache.events)
        return cache
