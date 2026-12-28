"""Pinned handoff evidence. Recheck both the control record and GitHub's actual job steps."""
from hashlib import sha256
import json
from pathlib import Path
from exhausted_review import build, render
from site_cost import audit as audit_cost
from restart_review import require, same

RUN = "51328687005"
COMMIT = "c2c3ca8e5c0ad067241d4ab08c3b8bdda9e0a835"
FILES = [
    ("journey-51328687005.json","4e3dc04a7815c0cf033fdc8e9d20a539a0cae2e97f283a85a1572d553c071ba1"),
    ("manual-case-51328687005.json","ee41f54843d882f42c9df6b6710179a25b1ff8598ef4dd6dcb78c75822831f84"),
    ("cost-51328687005.json","f91f648374562bbcdfe25101c935e1c5a413b6647afa68f2696f94843a5124de"),
    ("candidate-1-51328687005.json","31e90ce4816163e6c42fe6933140404c14b0ed7405e8a1e69efc903e6c49a2ea"),
    ("candidate-2-51328687005.json","5b69c75d6dc76a5defb1289d3736600353a4eda61b0642f3db8d49614ea86b48"),
    ("candidate-3-51328687005.json","ec58a1352690df37c07fa53b5612f42894fec4f2c100c3e44915f2ef79f2ca18"),
]


def read(item):
    filename,digest = item
    raw = Path(__file__).with_name("examples").joinpath(filename).read_bytes()
    require(sha256(raw).hexdigest()==digest,"modified case archive")
    return raw


def verified_case():
    """Keep the observed candidate job steps with the independently rebuilt hold."""
    raw = read(FILES[0])
    ticket,clock,*sites = [json.loads(read(x)) for x in FILES[1:]]
    jobs = audit_cost(clock,COMMIT,RUN,sites,exhausted=True)
    require(not any(site["downloaded"] for site in jobs["sites"]),"unexpected transfer")
    effects = []
    for site in jobs["sites"]:
        job, = [j for j in clock["jobs"] if j["id"]==site["job"]]
        steps = {s["number"]:s["conclusion"] for s in job["steps"]}
        effects.append("/".join(steps[n] for n in (8,9,10)))
    expected = build(raw,sites,COMMIT,RUN,sha256(raw).hexdigest(),ticket["origin"],
                     ticket["source"]["replica_id"],effects,"rng-drill")
    require(same(ticket,expected),"case does not match source")
    return ticket,json.loads(raw)["replay_cpu"],jobs["sites"]


def evidence():
    case,source,_ = verified_case()
    return case,source


if __name__=="__main__":
    print(render(evidence()[0]))
