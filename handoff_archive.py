"""Verify the exact four job artifacts before reconstructing the transfer."""
import base64
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import zlib

from handoff_review import compare,source_review,need

FIRST = ("51376508705","df27cc2b8a396f6dca32b8a608d55c4b36335b4a","c173de6487b43ebf1287dc7dba5260137599d3880a6605c9bca2e7895b0050ad")


def replay(run,commit,digest,grant_fn=source_review,review=compare):
    raw = Path(__file__).with_name("examples").joinpath("slots-"+run+".json").read_bytes()
    need(sha256(raw).hexdigest()==digest,"handoff archive changed")
    items = json.loads(raw)
    need(set(items)=={"a","b","seal","grant"},"missing handoff stage")
    def decode(tag):
        item = items[tag]
        data = zlib.decompress(base64.b64decode(item["compressed"],validate=True))
        need(sha256(data).hexdigest()==item["digest"],"artifact mismatch")
        return json.loads(data)
    seal,a,grant,b = map(decode,("seal","a","grant","b"))
    need(grant==grant_fn(seal,a,commit,run)[0],"wrong recovery order")
    return seal,a,grant,b,review(a,b,seal,commit,run)


SECOND = ("51377952831","559a73a795d4e925f2105feb2267764769717cac","3867036eee7d071aca47e92c640d0146d76b28eb77a9cc158e654fc058f61bae")


def paired():
    return replay(*SECOND,grant_fn=partial(source_review,paired=True),review=partial(compare,paired=True))


THIRD = ("51379356612","722e2e3e855d319a2e2dc47a748fb41514483fb0","e10ddca7c4fbde8bddcfdc283bd857173c3598a4b9aff07758584c4f3a615296")


def lanes():
    return replay(*THIRD,grant_fn=partial(source_review,paired="lanes"),review=partial(compare,paired="lanes"))


if __name__=="__main__":
    print(json.dumps(dict(first=replay(*FIRST)[-1],paired=paired()[-1],lanes=lanes()[-1]),indent=2))
