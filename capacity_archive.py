"""Byte-exact replay of both timed jobs and their independently computed totals."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import zlib

from alarm_review import require,same
from capacity_review import compare


def unpack(run,digest):
    raw = Path(__file__).with_name("examples").joinpath("capacity-"+run+".json").read_bytes()
    require(sha256(raw).hexdigest()==digest,"archive changed")
    items = json.loads(raw)
    require(set(items)=={"a","b","review"},"missing artifacts")
    results = {}
    for k,item in items.items():
        blob = zlib.decompress(base64.b64decode(item["compressed"],validate=True))
        require(sha256(blob).hexdigest()==item["digest"],"receipt changed")
        results[k] = json.loads(blob)
    return results


def replay(run,commit,digest):
    data = unpack(run,digest)
    report = compare(data,commit,run+"-1")
    require(same(report,data["review"]),"different independent review")
    return data
