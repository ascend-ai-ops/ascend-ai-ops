"""Bounded checkpoint transfer for a trusted, single-job CPU lab."""
from base64 import b64encode, b64decode
from hashlib import sha256
from pathlib import Path

SIZE = 16384
LIMIT = 2**22


def digest(data):
    return sha256(data).hexdigest()


def describe(scope, epoch, step, data):
    if not 0 < len(data) <= LIMIT:
        raise ValueError("size")
    parts = [data[i:i+SIZE] for i in range(0, len(data), SIZE)]
    manifest = dict(scope=list(scope), epoch=epoch, step=step, size=len(data),
                    root=digest(data), hashes=[digest(p) for p in parts])
    return manifest, parts


class Staging:
    def __init__(self, directory, scope):
        self.directory = Path(directory)
        self.scope = list(scope)
        self.manifest = None

    def begin(self, manifest):
        if manifest["scope"] != self.scope:
            return "scope"
        epoch, step = manifest["epoch"], manifest["step"]
        if any(type(x) is not int or x <= 0 for x in (epoch, step, manifest["size"])):
            return "invalid"
        if manifest["size"] > LIMIT or len(manifest["hashes"]) != (manifest["size"]+SIZE-1)//SIZE:
            return "invalid"
        prior = self.manifest
        if prior:
            if epoch < prior["epoch"]:
                return "epoch"
            if step < prior["step"] or step > prior["step"]+1:
                return "step"
            if step == prior["step"]:
                if dict(prior, epoch=epoch) != manifest:
                    return "conflict"
                if epoch == prior["epoch"]:
                    return "duplicate"
        for path in self.directory.glob("chunk-*"):
            path.unlink()
        self.manifest = manifest
        return "ready"

    def put(self, scope, epoch, step, index, encoded):
        m = self.manifest
        if not m or m["scope"] != scope:
            return "scope"
        if type(epoch) is not int or m["epoch"] != epoch:
            return "epoch"
        if type(step) is not int or m["step"] != step:
            return "step"
        if type(index) is not int or not 0 <= index < len(m["hashes"]):
            return "index"
        raw = b64decode(encoded, validate=True)
        if len(raw) > SIZE or digest(raw) != m["hashes"][index]:
            return "digest"
        path = self.directory / f"chunk-{index}"
        if path.exists() and path.read_bytes() == raw:
            return "duplicate"
        temp = self.directory / "pending"
        temp.write_bytes(raw)
        temp.replace(path)
        return "stored"

    def assemble(self):
        m = self.manifest
        if not m:
            raise ValueError("empty")
        parts = []
        for i, expected in enumerate(m["hashes"]):
            path = self.directory / f"chunk-{i}"
            if not path.exists():
                raise ValueError("missing")
            raw = path.read_bytes()
            if digest(raw) != expected:
                raise ValueError("disk")
            parts.append(raw)
        payload = b"".join(parts)
        if len(payload) != m["size"] or digest(payload) != m["root"]:
            raise ValueError("root")
        return payload


def encode(data):
    return b64encode(data).decode("ascii")
