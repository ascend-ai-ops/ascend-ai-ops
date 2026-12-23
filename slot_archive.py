"""Preserve exact JSON bytes from the three run artifacts, including the two arrival seeds."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import zlib

from slot_review import compare, need


def archived(run,commit,checksum,review=compare):
    raw = Path(__file__).with_name("examples").joinpath("slots-"+run+".json").read_bytes()
    need(sha256(raw).hexdigest()==checksum,"different run evidence")
    items = json.loads(raw)
    def decode(tag):
        entry = items[tag]
        data = zlib.decompress(base64.b64decode(entry["compressed"],validate=True))
        need(sha256(data).hexdigest()==entry["digest"],"changed sample")
        return json.loads(data)
    seal,a,b = map(decode,("seal","a","b"))
    summary = review(a,b,seal,commit,run)
    return seal,a,b,summary


def development():
    return archived("51361668507","715f4a47044013e8799dfaf96bccd0f0043dd5a4",
                    "daeef5041343de22413ce5608e74475f23132dc6e2f638181b38c3f8569e7a18")


def paired():
    from slot_pair import compare as review
    return archived("51363384778","6ba9f01d1a50bc50b0a9e45b82ac2e1340f3a26c",
                    "25d7b7643ecbd763eccd6b074f42fab0e1110fba1b0700679e7a45c143cc13c0",review)


def combined():
    from slot_pair import merged
    return archived("51364699722","2ebfe6faaed1fdfdc2f24864d32aeb8ea2d68255",
                    "d312203cc01ed66200d0e5b9bd4b4876fcaed592a3b8cd3cfa86d830b03fb061",merged)


if __name__=="__main__":
    from slot_diagnostics import diagnose, ordinary_review
    for replay in (development,paired,combined):
        seal,a,b,summary = replay()
        if "sites" in summary:
            summary["ordinary"] = ordinary_review(a,b,summary)
        print(json.dumps(dict(run=seal["run"],summary=summary,
                latency={k:[diagnose(raw,k)["all"] for raw in (a,b)]
                         for k in ("rows","priority_rows") if k in a}),indent=2))
