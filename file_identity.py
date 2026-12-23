"""File handoff experiment. Only private temporary files, no external I/O."""
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory


BASE = ("held_ok",)
FIELDS = BASE+("visible","same_size","current_digest","original_inode")
# Templates are human supplied. The learner only chooses what to challenge and when.
ACTIONS = {"visible":"unlink","same_size":"truncate","current_digest":"replace_bad",
           "original_inode":"replace_equal"}
TARGETS = ("bytes","object")


def fingerprint(handle):
    handle.seek(0)
    body = handle.read()
    meta = os.fstat(handle.fileno())
    # Local comparison only, never export actual filesystem identifiers.
    return [meta.st_dev,meta.st_ino,len(body),sha256(body).hexdigest(),meta.st_nlink]


def read(path):
    try:
        with path.open("rb") as f:
            return fingerprint(f)
    except FileNotFoundError:
        return None


def consume(path,expected):
    """Apply two alternative lab contracts to one private snapshot at open time."""
    delivered = dict(bytes=None,object=None)
    try:
        with path.open("rb") as handle:
            meta = os.fstat(handle.fileno())
            data = handle.read(4097)
    except FileNotFoundError:
        return None,delivered
    digest = sha256(data).hexdigest()
    identity = [meta.st_dev,meta.st_ino]
    report = identity+[len(data),digest,meta.st_nlink]
    # The application processes these exact bytes. Never reopen a verified pathname.
    if len(data)==expected[2]==4096 and digest==expected[3]:
        delivered["bytes"] = sha256(b"accepted-bytes/"+data).hexdigest()
        if identity==expected[:2]:
            delivered["object"] = sha256(b"accepted-object/"+data).hexdigest()
    return report,delivered


def change(action,path,data):
    if action=="none":
        return
    if action=="unlink":
        return path.unlink()
    if action=="truncate":
        return path.write_bytes(data[:-1])
    if action in ("replace_bad","replace_equal","in_place"):
        payload = data if action=="replace_equal" else bytes([data[0]^1])+data[1:]
        if action=="in_place":
            return path.write_bytes(payload)
        staging = path.with_suffix(".tmp")
        staging.write_bytes(payload)
        return staging.replace(path)
    raise ValueError("unknown operation")


def trial(action,timing):
    with TemporaryDirectory() as root:
        path = Path(root)/"replica"
        seed = secrets.token_bytes(32)
        data = seed*128
        path.write_bytes(data)
        with path.open("rb") as held:
            original = fingerprint(held)
            def public(row):
                if row is None:
                    return None
                return dict(original=row[:2]==original[:2],size=row[2],digest=row[3],links=row[4])
            if timing=="before":
                change(action,path,data)
            seen = public(read(path))
            pinned = public(fingerprint(held))
            if timing=="after":
                change(action,path,data)
            # A fresh interpreter inherits neither the handle nor its cached observation.
            reader = subprocess.check_output([sys.executable,"-IB",str(Path(__file__).resolve()),
                                              "--reader",str(path)],timeout=10,close_fds=True,
                                              input=json.dumps(original).encode())
            received,delivered = json.loads(reader)
            consumer = public(received)
            return dict(seed=seed.hex(),action=action,timing=timing,expected=original[3],probe=seen,held=pinned,
                        consumer=consumer,delivered=delivered,final_held=public(fingerprint(held)))


def rows(data,target):
    result = []
    for record in data:
        expected = record["expected"]
        probe = record["probe"] or {}
        end = record["consumer"] or {}
        observations = dict(held_ok=record["held"]["digest"]==expected,visible=bool(probe),
                            same_size=probe.get("size")==4096,current_digest=probe.get("digest")==expected,
                            original_inode=probe.get("original",False))
        accepted = end.get("digest")==expected and (target=="bytes" or end["original"])
        result.append(dict(observations=observations,resumed=accepted,expected=True))
    return result


def propose(dev,target):
    from checkpoint_lab import investigate
    proposal = investigate(rows(dev,target),BASE,FIELDS)
    return dict(conflicts=proposal["ambiguous_pairs"],candidate=proposal["candidate"],
                vary=[x["vary"] for x in proposal["challenge"]])


def experiment():
    from checkpoint_lab import evaluate
    from window_questions import run as prior
    origin = prior()
    if not origin["unresolved"] or not origin["ambiguous"]:
        raise ValueError("no unresolved late event")
    dev = [trial(a,"before") for a in ("none","replace_equal","replace_bad","unlink","in_place","truncate")]
    fitted = {t:propose(dev,t) for t in TARGETS}
    tasks = sorted({ACTIONS[x] for fit in fitted.values() for x in fit["vary"]})
    # No refitting after challenges. Move interventions across the final observation.
    test = [trial(a,"after") for a in ["none"]+tasks]
    for t,fit in fitted.items():
        if not fit["candidate"]:
            raise ValueError("unresolved development samples")
        fit.update(baseline=evaluate(rows(dev,t),BASE),train=evaluate(rows(dev,t),fit["candidate"]),
                   shifted=evaluate(rows(test,t),fit["candidate"]))
    return dict(origin_pairs=origin["ambiguous"],development=dev,proposals=fitted,
                challenges=test,extra=trial("in_place","after"),release=False)


if __name__=="__main__":
    if sys.argv[1:2]==["--reader"]:
        print(json.dumps(consume(Path(sys.argv[2]),json.load(sys.stdin))))
    else:
        result = experiment()
        result.update(commit=sys.argv[1],run=sys.argv[2])
        Path("file-identity.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
        print(json.dumps(result["proposals"]))
