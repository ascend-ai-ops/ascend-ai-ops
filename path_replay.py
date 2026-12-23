"""Recompute proposed routes from an immutable CPU lab trace. No device access."""
from hashlib import sha256
import json
from pathlib import Path
from observability.paths import History
from path_review import review

REVISION = "d4ef00da3e7ae21fb32bc5917c6df7f31d3718bc"
ARCHIVE = "pathtrace-51275937813.json"
DIGEST = "f08bf68319a5b5aa550169481d0cd37b7e61ae95733bb55f3d51f42b1261410b"


def recorded():
    raw = Path(__file__).with_name("examples").joinpath(ARCHIVE).read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("path archive changed")
    data = json.loads(raw)
    review(data,REVISION)
    history = History(lambda: event["time_ns"]/1e9)
    for event in data["events"]:
        actual = history.observe(event["rows"],authorized=True)
        if actual != event["decision"]:
            raise ValueError("path replay drift")
        yield event["case"], actual.get("path")
