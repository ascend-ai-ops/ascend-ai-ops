"""Development evidence only. No access to the later job's workload seed."""
from hashlib import sha256
import json
from pathlib import Path
from matrix_compare import summarize
from matrix_review import admission

DEV="2f24b41f18221e0af9c5693dfa73a1beb81566b5"
MODES=("normal","defer","buffer")


def propose():
    rows={}
    for mode in MODES:
        raw=Path(__file__).with_name("examples").joinpath(f"matrix-51204078595-{mode}.json").read_bytes()
        result=summarize(json.loads(raw),DEV,mode)
        rows[mode]=dict(digest=sha256(raw).hexdigest(),timely=result["timely"],steps=result["steps"],
                        span=result["first_to_last_start_ns"],stalls=len(result["stalls"]))
    def choose(method):
        # Same three measured candidates and fixed work allowance. P1 charges time between windows.
        def rank(k):
            x=rows[k]
            return (-x["stalls"],x["timely"],x["steps"]/(x["span"] if method=="P1" else 1))
        return max(MODES,key=rank)
    return dict(goal="G1",previous="G0",reviewer="E0",start="normal",dev=DEV,rows=rows,
                budget=dict(candidates=3,windows_each=16,retries=0,selected=1),
                selected={p:choose(p) for p in ("P0","P1")},gate=admission(),release=False)


if __name__=="__main__":
    plan=propose()
    print("SEALED",plan["selected"])
    Path("seal.json").write_text(json.dumps(plan,sort_keys=True))
