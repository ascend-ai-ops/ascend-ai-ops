"""One trusted sender and one disposable receiver, connected only inside the lab."""
from base64 import b64decode
from contextlib import closing
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import torch
from assistant_drill import Desk
from lease_ledger import Ledger, SCOPE
from lease_worker import Worker, initial, restore, train, validate_loaded
from shards import LIMIT, Staging, describe, digest, encode


def send(stream, record):
    stream.write(json.dumps(record).encode()+b"\n")
    stream.flush()


def receive(stream):
    line = stream.readline(2*LIMIT)
    if not line.endswith(b"\n"):
        raise ValueError("incomplete message")
    return json.loads(line)


def load(data):
    return torch.load(BytesIO(data), map_location="cpu", weights_only=True)


def advance(data, step):
    policy = initial()
    restore(policy, load(data), step)
    validate_loaded(policy, load(data))
    train(policy)
    buf = BytesIO()
    torch.save(dict(version=policy.version, model=policy.model.state_dict(),
                    adam=policy.optimizer.state_dict(), rng=torch.get_rng_state()), buf)
    return dict(status="computed", payload=encode(buf.getvalue()), source=digest(data))


def serve(stream, directory):
    stage = Staging(directory, SCOPE)
    calls = 0
    while True:
        op, args = receive(stream)
        if op == "stop":
            return
        if op == "begin":
            reply = stage.begin(*args)
        elif op == "put":
            reply = stage.put(*args)
        elif op == "damage":
            path = Path(directory)/"chunk-0"
            raw = path.read_bytes()
            path.write_bytes(bytes([raw[0]^1])+raw[1:])
            reply = "damaged"
        elif op == "run":
            try:
                data = stage.assemble()
            except ValueError as exc:
                reply = str(exc)
            else:
                calls += 1
                reply = advance(data, stage.manifest["step"])
        elif op == "probe":
            reply = [socket.gethostname(), Path("/tmp/shard-origin-marker").exists()]
        else:
            raise ValueError("unknown operation")
        send(stream, [reply, calls])


def exercise(stream, directory):
    trace = []
    def rpc(op, *args):
        send(stream, [op, args])
        result, calls = receive(stream)
        if op != "probe":
            trace.append([op, result["status"] if isinstance(result, dict) else result, calls])
        return result

    peer = rpc("probe")
    manifests, attempts = [], []
    with closing(Desk(directory)) as desk:
        desk.configure(SCOPE, "v1", reviewers=("ops-duty","ops-reviewer"))
        ledger = Ledger(desk)
        worker = Worker(directory)
        worker.owner = "origin"
        ttl = 120_000_000_000
        token = ledger.issue(worker.owner, ttl)
        for step in range(1, 4):
            if worker.prepare(token) != step or worker.publish() != "committed":
                raise RuntimeError("origin update")
            if step == 2:
                previous = ledger.read(token, worker.owner)[1]
        ledger.close(token, worker.owner)
        token = ledger.issue("restore", ttl)

        def transfer(inject=False):
            step, data = ledger.read(token, "restore")
            epoch = desk.current(SCOPE)[2]
            m, parts = describe(SCOPE, epoch, step, data)
            manifests.append(m)
            rpc("begin", m)

            def put(i, raw=None, scope=list(SCOPE), generation=epoch, version=step):
                return rpc("put", scope, generation, version, i,
                           encode(parts[i] if raw is None else raw))

            if inject:
                old, old_parts = describe(SCOPE, epoch, 2, previous)
                rpc("begin", old)
                put(0, scope=["red", SCOPE[1]])
                put(0, old_parts[0], version=2)
                changed = next(i for i, p in enumerate(old_parts) if p != parts[i])
                put(changed, old_parts[changed])
            elif step == 3:
                rpc("begin", manifests[0])
                put(0, generation=1)
                rpc("run")
            for i in reversed(range(1, len(parts))):
                put(i)
            if inject:
                put(1)
                rpc("run")
            put(0)
            if inject:
                rpc("damage")
                rpc("run")
                put(0)
            result = rpc("run")
            payload = b64decode(result["payload"], validate=True)
            if result["source"] != m["root"] or load(payload)["version"] != step+2:
                raise RuntimeError("wrong checkpoint")
            return payload

        def publish(step, payload):
            try:
                outcome = ledger.commit(token, "restore", step, payload)
            except PermissionError:
                outcome = "denied"
            generation, = ledger.db.execute("SELECT epoch FROM leases WHERE token=?", (token,)).fetchone()
            attempts.append([step, digest(payload), generation, *desk.snapshot(SCOPE)[3:],
                             outcome, len(ledger.receipts())])

        stale = transfer(True)
        desk.incident(SCOPE, "freeze", "ops-duty")
        publish(4, stale)
        desk.incident(SCOPE, "freeze", "ops-reviewer", True)
        publish(4, stale)
        ledger.close(token, "restore")
        token = ledger.issue("restore", ttl)
        for step in (4,5,6):
            payload = transfer()
            publish(step, payload)
            publish(step, payload)
        restored = ledger.read(token, "restore")[1]
        ledger.close(token, "restore")
        leases = ledger.db.execute("SELECT owner,epoch,closed FROM leases ORDER BY rowid").fetchall()
        rows = ledger.receipts()
    send(stream, ["stop", []])
    policy = initial()
    restore(policy, load(restored), 6)
    validate_loaded(policy, load(restored))
    end = policy.evaluate()
    control = initial()
    for _ in range(6):
        train(control)
    state = load(restored)
    validate_loaded(control, state)
    return dict(commit=os.environ.get("GITHUB_SHA","local"), origin=socket.gethostname(),
                peer=peer, leases=leases, steps=rows, manifests=manifests, trace=trace,
                attempts=attempts, restored=end, continuous=control.evaluate(), auto_promote=False)


if __name__ == "__main__":
    mode, host, port = sys.argv[1:]
    with TemporaryDirectory() as directory:
        if mode == "receive":
            with socket.create_server((host, int(port))) as listener:
                listener.settimeout(90)
                client, _ = listener.accept()
                client.settimeout(90)
                with client, client.makefile("rwb") as stream:
                    serve(stream, directory)
        elif mode == "send":
            marker = Path("/tmp/shard-origin-marker")
            with marker.open("x"):
                pass
            try:
                deadline = monotonic()+30
                while True:
                    try:
                        client = socket.create_connection((host, int(port)), timeout=90)
                        break
                    except OSError:
                        if monotonic() >= deadline:
                            raise
                        sleep(.2)
                with client, client.makefile("rwb") as stream:
                    result = exercise(stream, directory)
                Path("shards.json").write_text(json.dumps(result))
                print(result["attempts"], result["restored"])
            finally:
                marker.unlink()
