"""Check observed routes independently of the deployment repository."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).parent
RUN = "51107488603"


def check(data, revision):
    if (data["commit"] != revision or data["release"] is not False
            or data["baseline"] != {"revision":"stable","label":"repair"}):
        raise ValueError("run identity")
    expected = {"preflight":[],"regression":[10,20],"takeover":[10]}
    if [item["case"] for item in data["runs"]] != list(expected):
        raise ValueError("scenarios")
    totals = {}
    for item in data["runs"]:
        case = item["case"]
        preview = "candidate" if case=="preflight" else "next"
        actual = []
        failed = []
        if (len(item["events"]) != 30 or item["check"] != data["baseline"]
                or item["primary"] != {"app":"assistant","revision":"stable"}
                or [p["revision"] for p in item["preview"]] != [preview]*2
                or [p["label"] for p in item["preview"]] != (
                    ["bill","repair"] if case=="preflight" else ["repair","bill"])):
            raise ValueError("preflight or primary changed")
        for n,event in enumerate(item["events"],1):
            idx,protected,epoch,mode,requested,observed,label,status,elapsed = event
            manual = case=="takeover" and n>=20
            if (idx!=n or protected is not (n in (4,14,24))
                    or (epoch,mode)!=((6,"manual") if manual else (5,"auto"))
                    or requested!=observed or observed not in ("stable",preview)
                    or type(elapsed) is not int or elapsed<=0):
                raise ValueError("request metadata")
            if observed!= "stable":
                if protected or failed or manual or n%10 or len(actual)>=3:
                    raise ValueError("traffic outside grant")
                actual.append(n)
            if label != ("bill" if n%2 else "repair"):
                failed.append(n)
            if status != ("policy" if manual else "quality" if failed or case=="preflight" else "active"):
                raise ValueError("incorrect disposition")
        if actual!=expected[case] or failed!=([20] if case=="regression" else []):
            raise ValueError("unexpected exposure")
        totals[case] = dict(candidate=actual,errors=failed)
    return totals


def read():
    raw = (ROOT/"examples"/f"canary-{RUN}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "fe229987656494e694f9d3cd68e2d6d0b2ba95e586b6e9d4d2b78cd48a1b65d6":
        raise ValueError("archive digest")
    return json.loads(raw)


if __name__ == "__main__":
    print(check(read(),"349d140d1894c4ff477515cdd6d1ddc31b299b21"))
