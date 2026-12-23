"""Competing checkpoint and replica orders on an archived lab snapshot."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier

from observability.paths import decode
from path_replay import recorded, ARCHIVE, DIGEST
from storage_grants import Pool, capacity


def attempt_pair(pool, path, index):
    names = ["trainer","replica"][::1 if index%2 else -1]
    orders = {"trainer":("blue",2,1), "replica":("red",1,2)}
    claims = {}
    for name,(owner,streams,copies) in orders.items():
        order = f"{name}-{index}"
        pool.register(order,owner,streams,copies)
        claims[name] = owner,order,1,1
    barrier = Barrier(2)

    def compete(name):
        peer = Pool(path, lambda: 100)
        try:
            barrier.wait(timeout=5)
            return peer.reserve(*claims[name])
        except BufferError:
            return None
        finally:
            peer.db.close()

    with ThreadPoolExecutor(2) as group:
        replies = dict(zip(names,group.map(compete,names)))
    winner, = [name for name in names if replies[name]]
    loser, = [name for name in names if not replies[name]]
    token = replies[winner]
    a,b = claims[winner],claims[loser]
    trace = []

    def event(label):
        entries = pool.db.execute("""SELECT id,epoch,version,iops,mib,inodes,meta
                FROM holds WHERE drained=0 ORDER BY id""").fetchall()
        commits = pool.db.execute("""SELECT id,seq,hex(payload) FROM commits JOIN holds USING(token)
                WHERE id IN (?,?) ORDER BY id""", (a[1],b[1])).fetchall()
        trace.append(dict(event=label,live=entries,writes=commits))

    event("race")
    pool.commit(*a,token,1,b"A")
    pool.commit(*a,token,1,b"A")
    pool.change(a[1],1,False)
    try:
        pool.commit(*a,token,2,b"X")
    except PermissionError:
        event("write-denied")
    try:
        pool.reserve(*b)
    except BufferError:
        event("reuse-denied")
    pool.confirm_drain(a[1],token)
    event("drain")
    second = pool.reserve(*b)
    pool.commit(*b,second,1,b"B")
    event("handoff")
    pool.confirm_drain(b[1],second)
    event("closed")
    return dict(winner=winner,trace=trace)


def run(commit):
    list(recorded())
    data = json.loads(Path(__file__).with_name("examples").joinpath(ARCHIVE).read_bytes())
    version, items = decode(data["events"][1]["rows"])
    with TemporaryDirectory() as home:
        path = Path(home)/"pool.sqlite"
        pool = Pool(path,lambda: 100)
        try:
            pool.init()
            pool.publish(version,items)
            return dict(commit=commit,archive=DIGEST,version=version,capacity=capacity(items),
                        release=False,rounds=[attempt_pair(pool,path,i) for i in range(32)])
        finally:
            pool.db.close()


if __name__ == "__main__":
    Path("storage.json").write_text(json.dumps(run(sys.argv[1]),indent=2))
