"""Loopback transport and disposable files. Faults are injected in this process only."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import time
from random import Random

# Candidate observations are restricted to the storage and transfer contract.
FIELDS=("path_ack","volume_match","mount_match","length_match","content_match")
FAULTS=("short","other_volume","other_mount","stale","damaged")


def encode(step,weight):
    return json.dumps(dict(step=step,weight=weight),sort_keys=True).encode()


def observe(base,step,weight,faults):
    expected=encode(step,weight)
    destination=base/"v0"/"m0"
    destination.mkdir(parents=True)
    # A previous valid model exists. Reading any valid file is insufficient.
    (destination/"state").write_bytes(encode(step-1,weight-1))
    volume="v1" if "other_volume" in faults else "v0"
    mount="m1" if "other_mount" in faults else "m0"
    target=base/volume/mount
    target.mkdir(parents=True,exist_ok=True)
    data=expected[:-4] if "short" in faults else expected
    start=time.monotonic_ns()

    def receive(listener):
        conn,_=listener.accept()
        with conn:
            conn.settimeout(5)
            with conn.makefile("rb") as stream:
                payload=stream.read(4096)
            if "stale" in faults:
                payload=encode(step-1,weight-1)
            if "damaged" in faults:
                payload=encode(step,weight+1)
            tmp=target/"candidate"
            with tmp.open("wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp,target/"state")
            conn.sendall(b"A")
            return len(payload)

    with socket.socket() as server, ThreadPoolExecutor(max_workers=1) as workers:
        server.bind(("127.0.0.1",0))
        server.listen(1)
        server.settimeout(5)
        written=workers.submit(receive,server)
        with socket.create_connection(server.getsockname(),timeout=5) as client:
            client.sendall(data)
            client.shutdown(socket.SHUT_WR)
            ack=client.recv(1)==b"A"
        n=written.result()
    actual=(destination/"state").read_bytes()
    obs=dict(path_ack=ack,volume_match=volume=="v0",mount_match=mount=="m0",
             length_match=n==len(expected),content_match=actual==expected)
    # Calibration oracle executes one deterministic update using the consumer's read.
    try:
        state=json.loads(actual)
        resumed=[state["step"]+1,state["weight"]*2+state["step"]]
    except (ValueError,KeyError):
        resumed=None
    return dict(observations=obs,expected=[step+1,weight*2+step],resumed=resumed,
                elapsed_ns=time.monotonic_ns()-start,bytes=[len(expected),len(data),n,len(actual)],
                faults=list(faults),payload=actual.decode(),step=step,weight=weight)


def label(row):
    return row["resumed"]==row["expected"]


def accepts(row,fields):
    return all(row["observations"].get(k) is True for k in fields)


def investigate(rows,fields,available):
    """Find successful and failed recoveries indistinguishable to the current judge."""
    pairs=[(a,b) for a,b in combinations(rows,2) if label(a)!=label(b)
           and all(a["observations"][k]==b["observations"][k] for k in fields)]
    separating={k:sum(a["observations"][k]!=b["observations"][k] for a,b in pairs)
                for k in available if k not in fields}
    useful=[k for k,count in separating.items() if count]
    candidate=None
    for size in range(len(useful)+1):
        for extra in combinations(useful,size):
            proposed=list(fields)+list(extra)
            if all(accepts(row,proposed)==label(row) for row in rows):
                candidate=proposed
                break
        if candidate:
            break
    return dict(ambiguous_pairs=len(pairs),distinguishes=separating,
                challenge=[dict(vary=k,hold=list(fields),anchor="resume_one_step") for k in useful],
                candidate=candidate,release=False)


def evaluate(rows,fields):
    return dict(false_accept=sum(accepts(r,fields) and not label(r) for r in rows),
                false_reject=sum(not accepts(r,fields) and label(r) for r in rows))


def experiment(seed):
    rng=Random(seed)
    with TemporaryDirectory() as folder:
        root=Path(folder)
        def collect(name,cases):
            return [observe(root/name/str(i),rng.randrange(110,900),rng.randrange(1100,9800),c)
                    for i,c in enumerate(cases)]
        first=collect("initial",[(),("short",),("other_mount",),("other_volume",)])
        e0=["path_ack"]
        question=investigate(first,e0,FIELDS[:-1])
        e1=question["candidate"]
        # The fixed simulator maps candidate checks to available fault interventions.
        mutations={"length_match":"short","mount_match":"other_mount","volume_match":"other_volume"}
        generated=[(mutations[q["vary"]],) for q in question["challenge"]]
        probe=collect("challenge",[()]+generated+[("stale",),("damaged",)])
        unresolved=investigate(first+probe,e1,FIELDS[:-1])
        # A human-supplied new probe. Never offer the downstream oracle as a candidate feature.
        second=investigate(first+probe,e1,FIELDS)
        e2=second["candidate"]
        cases=[()]*4+list(combinations(FAULTS,2))
        rng.shuffle(cases)
        held=collect("held",cases)
        return dict(seed=seed,first=first,probe=probe,held=held,first_proposal=question,
                    gap=unresolved,second_proposal=second,
                    calibration=[evaluate(held,fields) for fields in (e0,e1,e2)],release=False)


if __name__=="__main__":
    import secrets
    data=experiment(secrets.randbits(48))
    data["commit"]=os.getenv("GITHUB_SHA","local")
    Path("checkpoint.json").write_text(json.dumps(data))
    print("CHECKPOINT",data["first_proposal"],data["gap"],data["second_proposal"],data["calibration"])
