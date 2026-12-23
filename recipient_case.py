"""Connect retained unconfirmed replies to a new, isolated business order."""
from hashlib import sha256
import json
from pathlib import Path
from handoff_interruption import sample
from proof_replay import OBS,dashboard
from slot_protocol import sha
from slot_review import need

KIND = ("51400868680","54fdb0dee364e1e5cf14d463beefce0e182f9409",
        "30aebc58cfc22e51ea3a3650ed3a26b71ae5f020d8ba2958fd8a13619c62fc7a")
ROOT = Path(__file__).resolve().parent/"examples"


def recipient():
    run,commit,digest = KIND
    raw = ROOT.joinpath("recipient-"+run+".json").read_bytes()
    need(sha256(raw).hexdigest()==digest,"recipient artifact")
    d = json.loads(raw)
    need(d["run"]==run and d["commit"]==commit and d["release"] is False
         and d["pods"][0][0]!=d["pods"][1][0] and d["pods"][0][1]==d["pods"][1][1],
         "wrong cluster")
    need(d["seal"]==d["reopened"] and d["closed"]==d["restored"] and len(d["orders"])==6,
         "changed receiver records")
    need(d["count"]==4 and [r["status"] for r in d["initial"]]==["created","no_reply","no_reply"]
         and [r["status"] for r in d["late"]]==["created","closed"]
         and d["stale"]==[{"status":"closed"}]*6,"wrong submission outcomes")
    return d


def case(commit,run):
    d = recipient()
    dashboard()
    raw = ROOT.joinpath("proof-watch-"+OBS[0]+".json").read_bytes()
    prior, = [r for r in json.loads(raw)["proof-crash"]["records"]
              if r["mode"]=="decoupled" and r["cut"]=="before_commit"]
    requests,_ = sample()
    need(prior["disposition"]["hold"]==[k for k,_ in requests],"unknown held source")
    # Run-specific synthetic references. No original controller, customer or old grant is reused.
    ref = sha([commit,run,OBS[2],KIND[2]])
    orders = [["blue","desk",key,1,"stable","pump",sha([ref,key,result,d["orders"][i][6]])]
              for i,(key,result) in enumerate(requests)]
    return dict(commit=commit,run=run,orders=orders,reference=ref,serving=KIND[1],release=False)
