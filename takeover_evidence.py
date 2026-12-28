"""Replay frozen handovers and isolate new questions without changing the original gates."""
from hashlib import sha256
import json
from pathlib import Path

from alarm_review import require
from meter_review import inspect_order
from rewind_review import check
from takeover_review import compare,SEQUENCES

ROOT = Path(__file__).with_name("examples")
REWIND = ("51436870704","56b03a49a531de17ca62cc1b3cb982c7e7ee8c03",
          "a8bdcbfa02ae747321cb3e8222b6ffa022b2d7da1a3cf46890de337b7a87e50a")
TRIALS = {'51435203201': ('fa81ad7295fccafcc4bd4d039ad736a17ac24a1a', False, {'A-cold': 'fdc5a30167ae5c2c19414a2abd48eef4774f4e8ac8f0287e8c43d7f9f4ffe143',
        'A-warm': 'b40fa85174e92305834905d85d105e247d5feda623986f60cc81a3f2f0b5c599',
        'B-warm': '14011d039f977da30135ef6a22e983713ab7577e9b7eb7117c622936dd1835e3',
        'B-cold': 'e14045ff6cd2213e27b10f380ff6fa39fdb9f63b9fc0da8d2c14e9830137770c'}),
    '51436333113': ('bb8fb3e50de367fb151c07e9cf409872beb2818a', True, {'A-cold': '685246be3941595b3d950ffa4dd9725143e5298caff0925a96476919045e9516',
        'A-warm': '444630580174143b1336c5f7b3108a823d74c8d74a524aae8f3cdfbdd5e9ffee',
        'B-warm': 'f09f309f17d34bbc54e8b71d3676870ba198ce1be8171d96f04f4ba5152ccd09',
        'B-cold': 'c32f352bc5d9ea286af0658e8f55b8f243692d85afc475161b77fdf95a11d586'}),
    '51436994742': ('56b03a49a531de17ca62cc1b3cb982c7e7ee8c03', True, {'A-cold': '283c45322e3e359e99f538104718669d75cb452964682c98c38de63ca85d43d3',
        'A-warm': 'c507c70cccad8d5f03e161dd16a9ceee779f381482b66a14b38e495dad2f0564',
        'B-warm': '80507f8aceae75faece235439df42d389130e75351b6f81424e292ca41a6cfb8',
        'B-cold': '7b0f9dfff0ba58d1e4d4eca6557cf279ce34bf9ea88b2a955c5c4adff60dce4a'})}

def read(name,digest):
    raw = (ROOT/name).read_bytes()
    require(sha256(raw).hexdigest()==digest,"changed evidence")
    return json.loads(raw)


def load(number):
    revision,bounded,digests = TRIALS[number]
    orders = {group:{mode:read("recovery-"+number+"-"+group+"-"+mode+".json",
                               digests[group+"-"+mode]) for mode in sequence}
              for group,sequence in SEQUENCES.items()}
    return orders,revision,number+"-1",bounded


def verified_rewind():
    number,revision,digest = REWIND
    data = read("rewind-"+number+".json",digest)
    return data["results"],check(data,revision,number+"-1")


def rewind():
    return verified_rewind()[1]


def questions(number,orders,report):
    """Post-hoc hypotheses, not approval rules. Never extrapolate a coincidence to causality."""
    for group,pair in report["results"].items():
        cold,warm = pair["cold"],pair["warm"]
        change = warm["ordinary_max_ns"]-cold["ordinary_max_ns"]
        if change>0 and warm["meter_ns"]<cold["meter_ns"]:
            yield dict(run=number,host=group,kind="ordinary_regression",delta_ns=change)
        for mode,metrics in pair.items():
            if metrics["alarm_ns"][1]<=250_000_000:
                continue
            order = orders[group][mode]
            parts = inspect_order(order,order["commit"],order["order"]["run"],"sliced")["parts_ns"]
            stage = max(parts,key=parts.get)
            left = order["inflight"]["arrival"]
            for label,duration in parts.items():
                if label==stage:
                    break
                left += duration
            right = left+parts[stage]
            io = order["meter_overlap"]["writer"]["handoff"]["io"]
            overlap = sum(max(0,min(end,right)-max(begin,left)) for begin,end in io["marks"])
            yield dict(run=number,host=group,mode=mode,kind="late_pair",stage=stage,
                       interval_ns=parts[stage],write_overlap_ns=overlap)


def study():
    reports = {}
    pending = []
    for number in TRIALS:
        orders,revision,key,bounded = load(number)
        report = compare(orders,revision,key,bounded=bounded)
        reports[number] = report
        pending.extend(questions(number,orders,report))
    return dict(reports=reports,hypotheses=pending,rewind=rewind(),release=False)


if __name__=="__main__":
    print(json.dumps(study(),sort_keys=True,indent=2))
