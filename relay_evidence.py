"""Replay isolated Ray transfers. Each run has its own evidence and coverage."""
from hashlib import sha256
import json
from pathlib import Path

from alarm_review import require
from relay_contract import UNVERSIONED
from relay_review import audit

TRIALS = (
    ("cold","51415660789","e59657cc2c7fce7ef5449ca625a02c70581c455e","541256bba59ef9c6fbac3f0b887808b046e9c616a7911fbe66b4abaef62c7437"),
    ("warm","51416484726","355c3cc1c8f488d26b2fcfa1e1aebf0267371460","9d09e6fd3148cd902241cee126f179133ed373568369f247853809cedd888806"),
    ("standby","51416979445","643dc3791fa07366b41d24588ffc3d37c5bbd53b","2feb25641f1253f39bbc00d86514009674d4dc0b4ae5e1322d17881b3c364ac6"),
    ("guarded","51418010358","c60ec2933570da3c2825be99e33d25d8f4308347","3b31deb73d5ae0c3a58328b3c207ae6b0a9c652c6f7716d23afac359b8439925"),
)


def read(run,digest):
    raw = Path(__file__).with_name("examples").joinpath("relay-"+run+".json").read_bytes()
    require(sha256(raw).hexdigest()==digest,"changed evidence "+run)
    return json.loads(raw)


def study():
    results = {}
    for mode,number,sha,digest in TRIALS:
        data = read(number,digest)
        run = number+"-1"
        versioned = (sha,run) not in UNVERSIONED
        require(versioned==(mode=="guarded"),"policy coverage")
        info = audit(data,sha,run,warm=mode!="cold",standby=mode in ("standby","guarded"))
        results[mode] = dict(info,run=number,versioned=versioned)
    return results


if __name__=="__main__":
    print(json.dumps(study(),indent=2,sort_keys=True))
