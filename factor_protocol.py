"""Match the same offered work and training returns across dispatch treatments."""
from slot_protocol import MS, REGIMES, contract, design, sha

ARMS = ("reserve","yield")
SHAPES = ("paced","burst")
CELLS = ("bounded","priority","merge","both")
MODES = ("raw",)+CELLS
BURST = 36*MS


def flags(mode):
    if mode not in MODES:
        raise ValueError("unknown cell")
    return dict(bounded=mode!="raw",prioritize=mode in ("priority","both"),
                merge=mode in ("merge","both"))


def seal(commit,run):
    parent = contract(commit,run)
    return dict(commit=commit,run=run,order=parent["source"],slo=parent["service"],
                duration=parent["duration_ns"],notices=parent["params"],arms=list(ARMS),
                shapes=list(SHAPES),modes={m:flags(m) for m in MODES},
                queue_limit=4,burst_ns=BURST,max_batches=2,priority_stride=16,
                guards=["priority","training","ordinary","all"],control="raw",
                require_observed_on_both=True,release=False)


def blocks(seed,sample):
    # One Latin rotation over the four bounded cells per shape and lease strategy.
    # The legacy unbounded reference alternates between first and last.
    b = int(sample=="b")
    for i,origin in enumerate(design(seed,sample)[:len(REGIMES)]):
        for j in range(2):
            shape = SHAPES[(j+i+b)%2]
            due = origin["due"]
            if shape=="burst":
                due = [(t//BURST)*BURST for t in due]
            for k in range(2):
                arm = ARMS[(k+i+j+b)%2]
                shift = (i+2*b+SHAPES.index(shape)+ARMS.index(arm))%4
                order = list(CELLS[shift:]+CELLS[:shift])
                if b:
                    order.reverse()
                order.insert(0 if (i+ARMS.index(arm)+SHAPES.index(shape)+b)%2 else len(order),"raw")
                yield dict(scenario=origin["scenario"],notice=origin["notice"],
                           arrival=origin["arrival"],due=due,arm=arm,shape=shape,order=order)


if __name__=="__main__":
    from pathlib import Path
    import json
    import sys
    declaration = seal(*sys.argv[1:])
    Path("slot-seal.json").write_text(json.dumps(declaration,sort_keys=True)+"\n")
    print(sha(declaration))
