"""One bounded transfer between two private order endpoints. No model loader or retry."""
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import sys
from time import monotonic_ns

from alarm_review import require
from inference_receipt import digest
from inference_store import location, namespace
from site_path import MAX_OBJECT, mount_info, probe

ROOT = Path("/copy")
FILE = ROOT / "receipt"


def read_file(path, boot, expected):
    require(location(path, boot) == expected and list(path.parent.iterdir()) == [path], "wrong object")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
        before = os.fstat(f.fileno())
        require(os.path.samestat(before, path.lstat()) and before.st_size <= MAX_OBJECT, "unbound object")
        data = f.read(MAX_OBJECT + 1)
        require(len(data) == before.st_size and before.st_ctime_ns == os.fstat(f.fileno()).st_ctime_ns,
                "object changed")
    return data


def persist(data, boot, expected):
    require(0 < len(data) <= MAX_OBJECT and not read_file(FILE, boot, expected), "occupied or oversized")
    with os.fdopen(os.open(FILE, os.O_WRONLY | os.O_NOFOLLOW), "wb") as f:
        require(os.path.samestat(os.fstat(f.fileno()), FILE.lstat()), "file replaced")
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    received = read_file(FILE, boot, expected)
    require(received == data, "checkpoint readback differs")
    return dict(bytes=len(received), sha256=sha256(received).hexdigest(), location=expected,
                stored_ns=monotonic_ns())


def observe(cfg):
    boot = sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest()
    require(boot == cfg["boot"] and os.getuid() != 0, "different host or privileged endpoint")
    port = probe(dict(ports={"order": cfg["mac"]}, server=False))["ports"]["order"]
    data = read_file(FILE, boot, cfg["location"])
    return dict(port=port, endpoint=digest([cfg["scope"], cfg["ip"], cfg["mac"]]),
                namespace=namespace(boot), mount=mount_info(ROOT, cfg["scope"], strict=True),
                location=cfg["location"], bytes=len(data), sha256=sha256(data).hexdigest(),
                observed_ns=monotonic_ns())


def serve(sock, cfg, key, plan):
    sock.listen(1)
    print("ready", flush=True)
    conn, (peer, _) = sock.accept()
    with conn:
        conn.settimeout(5)
        require(peer == cfg["peer"] and conn.recv(64, socket.MSG_WAITALL) == key, "unbound reader")
        data = read_file(FILE, cfg["boot"], cfg["location"])
        checksum = sha256(data).hexdigest()
        require(len(data) == plan["bytes"] and checksum == plan["sha256"], "source changed")
        origin = digest(plan["origin"])
        start = monotonic_ns()
        require(start <= plan["expires_ns"], "expired decision")
        conn.sendall(bytes.fromhex(origin))
        conn.sendall(data)
        end = monotonic_ns()
        conn.shutdown(socket.SHUT_WR)
    return dict(origin_sha256=origin, bytes=len(data), sha256=checksum, sending_ns=start, sent_ns=end)


def fetch(sock, cfg, key, plan):
    sock.connect((cfg["peer"], 8081))
    start = monotonic_ns()
    require(start <= plan["expires_ns"], "expired decision")
    sock.sendall(key)
    with sock.makefile("rb") as stream:
        origin = stream.read(32).hex()
        require(origin == digest(plan["origin"]), "unexpected checkpoint origin")
        data = stream.read(plan["bytes"] + 1)
    end = monotonic_ns()
    require(end <= plan["expires_ns"] and len(data) == plan["bytes"]
            and sha256(data).hexdigest() == plan["sha256"], "late or wrong payload")
    return dict(origin_sha256=origin, request_ns=start, received_ns=end,
                **persist(data, cfg["boot"], cfg["location"]))


def transfer(cfg, sender):
    plan = cfg["decision"]
    key = digest(plan).encode("ascii")
    current = observe(cfg)
    role = "source" if sender else "recipient"
    charge = plan["origin"]["charge"]
    require(plan["action"] == "fetch_once" and 0 < plan["bytes"] <= MAX_OBJECT
            and charge["step"] == 4 and charge["units"] == 1 and charge["checkpoint_sha256"] == plan["sha256"]
            and plan["decided_ns"] <= current["observed_ns"] <= plan["expires_ns"]
            and plan[role] == binding(current) and current["mount"]["readonly"] is sender
            and (sender or current["mount"]["available"] >= plan["bytes"]), "stale or unbound path")
    with socket.socket() as sock:
        sock.settimeout(5)
        sock.bind((cfg["ip"], 8081 if sender else 0))
        row = (serve if sender else fetch)(sock, cfg, key, plan)
    return dict(row, decision_sha256=key.decode(), endpoint=current["endpoint"])


def binding(row):
    return digest({k: row[k] for k in ("endpoint", "namespace", "location", "port", "bytes", "sha256")})


if __name__ == "__main__":
    config = json.load(sys.stdin)
    mode = sys.argv[1]
    print(json.dumps(observe(config) if mode == "observe" else transfer(config, mode == "serve")))
