"""Preserve exact JSON bytes from the three run artifacts, including the two arrival seeds."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import zlib

from slot_review import compare, need


def archived(run,commit,checksum):
    raw = Path(__file__).with_name("examples").joinpath("slots-"+run+".json").read_bytes()
    need(sha256(raw).hexdigest()==checksum,"different run evidence")
    items = json.loads(raw)
    def decode(tag):
        entry = items[tag]
        data = zlib.decompress(base64.b64decode(entry["compressed"],validate=True))
        need(sha256(data).hexdigest()==entry["digest"],"changed sample")
        return json.loads(data)
    seal,a,b = map(decode,("seal","a","b"))
    summary = compare(a,b,seal,commit,run)
    return seal,a,b,summary


def development():
    return archived("51361668507","715f4a47044013e8799dfaf96bccd0f0043dd5a4",
                    "daeef5041343de22413ce5608e74475f23132dc6e2f638181b38c3f8569e7a18")
