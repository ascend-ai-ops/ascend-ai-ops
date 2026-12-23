"""Read back the Ray site decisions, learning leases and rollout timings."""
import json
from pathlib import Path
import sys

from alarm_review import require,same
from cut_review import fingerprint
from forecast_review import RAY

RUN = "51465019876"
PIN = "ae54b885cbdc192e61d6020071e399e35215a7b23cabd3e9f2cabc9c1035e3cf"


def load():
    return json.loads((Path(__file__).with_name("examples")/f"site-fit-{RUN}.json").read_bytes())


def check(data):
    a,b = data["workers"]
    site,model,h = data["site"],data["final"],data["harness"]
    require(a["role"]=="learner" and b["role"]=="rollout" and a["node"]!=b["node"]==h["node"]
            and site["execution_authorized"] is False and h["logical_slot_returned"] is True,"site assignment")
    live = dict(learner=a["node"],rollout=b["node"],harness=h["node"])
    expected = dict(ok="joint_fit",late="service_shortfall",low="training_shortfall",
                    missing="missing_or_invalid",changed="different_scope",revoked="unauthorized")
    for name,placement in (("ray",live),("scheduler-fixture",dict(learner="a",rollout="b",harness="b"))):
        r = site["checks"][name]
        cases = {k:dict(reason=v,execution_authorized=False,placement=placement if k=="ok" else {})
                 for k,v in expected.items()}
        require(same(r["placement"],placement) and same(r["workload_fixture"],cases),"unexpected site advice")
    leases = h["leases"]
    require(len(leases)==18,"missing lease")
    for i,r in enumerate(leases):
        timed_out = r["elapsed_ns"]>=r["timeout_ns"] or r["wait_expired"]
        require(0<r["elapsed_ns"] and r["task"]==("held" if i==17 else f"train-{max(i-1,0)}")
                and r["calls"]==(32 if i==17 else 384) and r["attempt"]==(2 if i==1 else 1)
                and timed_out==(i==0) and r["status"]==("expired" if timed_out else "returned"),"lease order")
    manifest,behavior = data["manifest"],data["behavior"]
    require(model["version"]==manifest["version"]==17 and model["digest"]==manifest["checkpoint"]
            and model["exact_matches"]==h["held_successes"]==32 and behavior["updated_batches"]==16
            and behavior["checked_tokens"]==2*data["sequences"]==12288 and data["stale"] is True
            and behavior["changed_logp_rejected"] is True and data["runtime"]["release"] is False,"training")
    require(data["run"]==RUN+"-1" and data["rev"]==RAY and fingerprint(data)==PIN,"different cluster report")


def replay(root):
    data = load()
    check(data)
    sys.path.insert(0,str(Path(root)/"ci"))
    import cpu_runtime
    r = cpu_runtime.verify(data["runtime"]["trace"],*data["workers"],data["manifest"])
    require(same(data["runtime"],r),"runtime mismatch")
    return dict(sequences=data["sequences"],requests=r["requests"],release=False)


if __name__=="__main__":
    print(json.dumps(replay(sys.argv[1])))
