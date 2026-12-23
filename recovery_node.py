"""Read the mounted batch once, then consume only checked bytes in a private sandbox."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def consume(source,request):
    from file_live import verify
    files = request["files"]
    if len(files)!=3 or set(p.name for p in source.iterdir())!={"1.pt","2.pt","3.pt"}:
        raise ValueError("checkpoint set")
    with TemporaryDirectory() as name:
        dest = Path(name)
        steps = []
        for step,(size,obj) in enumerate(files,1):
            path = source/f"{step}.pt"
            if path.is_symlink() or not path.is_file() or not 0<size<=8*1024*1024:
                raise ValueError("file type or size")
            with path.open("rb") as stream:
                data = stream.read(size+1)
            if len(data)!=size or sha256(data).hexdigest()!=obj:
                raise ValueError("wrong checkpoint")
            (dest/path.name).write_bytes(data)
            steps.append([step,None,None,obj])
        (dest/"trace.json").write_text(json.dumps(dict(steps=steps)))
        proofs = verify(dest)["proofs"]
        return dict(proofs=proofs,challenge=request["challenge"],anchor=request["anchor"])


if __name__=="__main__":
    print(json.dumps(consume(Path("/replica"),json.load(sys.stdin))))
