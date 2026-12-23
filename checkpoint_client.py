"""Isolated receiver. Only the HTTP response carries the serialized model."""
import json
from pathlib import Path
import sys

from delivery_book import expect, existing, initialize, recover, save
from site_path import digest, receive
from contextlib import closing

DB = "/tmp/client.db"


def acquire(seq,expected,size,key,tracking):
    if seq==1:
        initialize(DB,"/tmp/unused-invoice.db")
    expect(DB,seq,tracking,expected,size)
    status,body = receive(None,"vault"+str(seq),key)
    if status!=200:
        raise ValueError("no checkpoint")
    save(DB,seq,tracking,body)
    again,extra = receive(None,"vault"+str(seq),key)
    if (again,extra)!=(409,b""):
        raise ValueError("permit replay")
    return dict(status=status,bytes=len(body),object=digest(body),duplicate=again)


def verified_copy(db,row):
    """Verify and return the same immutable bytes the consumer will use."""
    found = db.execute("SELECT body FROM copies WHERE seq=? AND tracking=?",
                       (row["seq"],row["tracking"])).fetchone()
    if found is None or not isinstance(found[0],bytes):
        raise ValueError("missing local copy")
    data = found[0]
    if len(data)!=row["size"] or digest(data)!=row["expected"]:
        raise ValueError("local copy changed")
    return data


def export():
    orders = recover(DB)
    if [r["seq"] for r in orders]!=[1,2,3]:
        raise ValueError("missing steps")
    out = Path("/tmp/received")
    out.mkdir()
    with closing(existing(DB)) as db, db:
        db.execute("BEGIN")
        for row in orders:
            seq = row["seq"]
            (out/f"{seq}.pt").write_bytes(verified_copy(db,row))
    return orders


if __name__=="__main__":
    print(json.dumps(export() if sys.argv[1]=="export" else acquire(**json.load(sys.stdin))))
