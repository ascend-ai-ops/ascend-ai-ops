"""Verify the separate two-node Ray run against its exact runtime auditor."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from alarm_review import require,same
from cut_review import fingerprint
from query_pair import RAY


def read():
    data = json.loads((Path(__file__).with_name("examples")/"ray-query-51451963594.json").read_bytes())
    require(fingerprint(data)=="ffb23ff622e2a8f4df6a874ab386036814baa1afdd6bae25a9ca9922d7db574f"
            and data["run"]=="51451963594-1" and data["ray"]==RAY,"different cluster receipt")
    a,b = data["workers"]
    model = data["reinforced"]
    require(a["role"]=="learner" and b["role"]=="rollout" and a["node"]!=b["node"]
            and data["manifest"]["checkpoint"]==model["digest"] and data["manifest"]["version"]==model["version"]
            and data["test"]==model["exact_matches"]==32 and data["sequences"]==6144 and data["train"]==96
            and data["rejected"] is True and data["runtime"]["release"] is False,"different training run")
    return data


def audit(root):
    data = read()
    source = Path(root)/"ci"/"cpu_runtime.py"
    raw = source.read_bytes()
    require(sha256(raw).hexdigest()==data["source"],"changed Ray verifier")
    namespace = {"__name__":"cpu_runtime"}
    exec(compile(raw,str(source),"exec"),namespace)
    result = namespace["verify"](data["runtime"]["trace"],*data["workers"],data["manifest"])
    require(same(result,data["runtime"]),"changed runtime verdict")
    return dict(run=data["run"],requests=result["requests"],release=False)


if __name__=="__main__":
    print(json.dumps(audit(sys.argv[1])))
