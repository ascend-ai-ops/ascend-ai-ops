"""Offline equality checks and SQLite fault replay for the archived CPU workflow."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from alarm_review import require,same
from cut_review import audit,fingerprint
from cut_trial import capture,recover
from meter_service import canonical

KEY = "51440248384-1"
REV = "4a3fbbdbc0c86786a2db2e8b5a78722418c362d2"
PIN = "9338c85e52a200e0ba8d5dc6057a9a28a9e7ca3ede048c6f56e6548bac127256"
ARCHIVE = Path(__file__).with_name("examples")/("cut-"+KEY.split("-")[0]+".json")


def verified_archive():
    """Independently audit the retained receipts without creating any local stores."""
    bundle = json.loads(ARCHIVE.read_bytes())
    require(fingerprint(bundle)==PIN and (bundle["rev"],bundle["key"])==(REV,KEY),
            "different archived run")
    packet,doc,result,review = (bundle[k] for k in ("packet","cut","result","audit"))
    pin = review["pin"]
    report = audit(packet,doc,result,REV,KEY,review["reviewer"],pin)
    require(same(report,review["report"]),"changed review")
    return bundle,report


def replay():
    bundle,report = verified_archive()
    packet,doc,result = (bundle[k] for k in ("packet","cut","result"))
    pin = bundle["audit"]["pin"]
    # Recreate the two snapshots locally. Preserve the recorded runner ID only for comparison.
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        require(same(capture(packet["order"],root),packet),"stale acceptance not reproduced")
        (root/"cut.json").write_text(canonical(doc))
        require(same(recover(root,pin,REV,KEY,result["host"]),result),"recovery drift")
    return report


if __name__=="__main__":
    print(json.dumps(replay(),sort_keys=True))
