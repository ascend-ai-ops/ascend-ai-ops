"""Bounded versioned checkpoint store for one synthetic order. Only loopback reads and commits."""
from contextlib import closing
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import sys
from uuid import uuid4

from recovery_fence import boot, fingerprint, packed, tick, transaction, witness
from time import monotonic_ns

BOARD = Path("/tmp/catalog.db")
TTL = 120_000_000_000
PORT = 8139


def source(board):
    return board.with_name("objects.db")


def install(board,config,blob):
    if len(blob)!=config["size"] or sha256(blob).hexdigest()!=config["digest"]:
        raise ValueError("source manifest")
    witness(board).parent.mkdir(exist_ok=True)
    for path in (board,witness(board),source(board)):
        path.touch(exist_ok=False)
    with transaction(board,create=True) as db:
        attach(db,board)
        db.execute("CREATE TABLE objects.versions(id INTEGER PRIMARY KEY, body BLOB NOT NULL)")
        db.execute("INSERT INTO objects.versions VALUES(1,?)",(blob,))
        db.execute("CREATE TABLE clock(host TEXT,last_tick INTEGER)")
        db.execute("INSERT INTO clock VALUES(?,?)",(boot(),monotonic_ns()))
        db.execute("CREATE TABLE trail(body TEXT)")
        db.execute("CREATE TABLE state(body TEXT)")
        state = dict(config=config,head=1,epoch=0,left=3,held=False,ticket=None,used=False,accepted=None)
        db.execute("INSERT INTO state VALUES(?)",(packed(state),))


def attach(db,board):
    db.execute("ATTACH DATABASE ? AS objects",(source(board).resolve().as_uri()+"?mode=rw",))
    if db.execute("PRAGMA objects.journal_mode").fetchone()!=("delete",):
        raise ValueError("object journal")


def snapshot(board,name,restore=False):
    # The test driver quiesces the data plane and replaces ONLY the object store.
    if name not in ("old","current"):
        raise ValueError("unknown fixture")
    src,dst = source(board),board.with_name(name+".db")
    if restore:
        src,dst = dst,src
    if not src.is_file():
        raise ValueError("missing snapshot")
    with closing(sqlite3.connect(src)) as reader,closing(sqlite3.connect(dst)) as writer:
        reader.backup(writer)


def compare_copy(files,recheck):
    """Compare the ordered checkpoint manifest with the storage read at submission."""
    expected = [digest for _,digest in files]
    observed = recheck["digests"]
    changed = [i for i,(want,got) in enumerate(zip(expected,observed),1) if want!=got]
    complete = len(files)==len(observed) and sum(size for size,_ in files)==recheck["size"]
    return complete and not changed,changed


def request_denial(state,op,request,now,current,valid):
    """Return the first blocking condition before fetching or rechecking any bytes."""
    ticket = state["ticket"]
    if not ticket:
        return 403,"revoked"
    if packed(request.get("ticket"))!=packed(ticket):
        return 403,"unbound_permit"
    if now>=ticket["expires"]:
        return 403,"expired"
    if state["accepted"]:
        return 409,"already_accepted"
    if not valid:
        return 503,"catalog_mismatch"
    if state["held"]:
        return 503,"generation_held"
    if ticket["head"]!=current:
        return 412,"obsolete_generation"
    if op=="fetch":
        if state["used"] or not state["left"]:
            return 409,"read_unavailable"
    else:
        if not state["used"]:
            return 409,"not_fetched"
        cfg = state["config"]
        expected = dict(proofs=cfg["proofs"],anchor=cfg["scope"],challenge=ticket["challenge"])
        if fingerprint(request.get("answer"))!=fingerprint(expected):
            return 422,"unbound_result"
    return None


def operate(board,op,request=None):
    request = request or {}
    data = b""
    with transaction(board) as db:
        attach(db,board)
        now = tick(db)
        state = json.loads(db.execute("SELECT body FROM state").fetchone()[0])
        cfg = state["config"]
        current,length = db.execute("SELECT id,length(body) FROM objects.versions ORDER BY id DESC LIMIT 1").fetchone()
        ticket = state["ticket"]
        valid = current==state["head"] and length==cfg["size"]
        status = 204
        response = {}
        publication = None
        recheck = None
        if op=="media_fault":
            # Simulate a failed medium at a fixed generation. No change to the catalog.
            blob, = db.execute("SELECT body FROM objects.versions WHERE id=?",(current,)).fetchone()
            db.execute("UPDATE objects.versions SET body=? WHERE id=?",
                       (bytes([blob[0]^1])+blob[1:],current))
        elif op in ("same","different","restore"):
            if not valid or state["accepted"] or (state["held"] and op!="restore"):
                raise ValueError("unsafe publication")
            # Restoring an old payload creates a new generation. IDs never rewind.
            parent = 1 if op=="restore" else current
            blob, = db.execute("SELECT body FROM objects.versions WHERE id=?",(parent,)).fetchone()
            if op=="restore":
                if sha256(blob).hexdigest()!=cfg["digest"]:
                    raise ValueError("unavailable recovery source")
                state["held"] = False
            if op=="different":
                blob = bytes([blob[0]^1])+blob[1:]
            cursor = 0
            publication = []
            for size,_ in cfg["files"]:
                publication.append(sha256(blob[cursor:cursor+size]).hexdigest())
                cursor += size
            state["head"] += 1
            db.execute("INSERT INTO objects.versions VALUES(?,?)",(state["head"],blob))
        elif op=="issue":
            if not valid or state["accepted"] or state["held"]:
                raise ValueError("no new reader")
            state["epoch"] += 1
            ticket = dict(scope=cfg["scope"],epoch=state["epoch"],head=current,
                          challenge=uuid4().hex,expires=now+TTL)
            state.update(ticket=ticket,used=False)
            response = ticket
        elif op=="revoke":
            state["epoch"] += 1
            state["ticket"] = None
        elif op in ("fetch","finish"):
            denied = request_denial(state,op,request,now,current,valid)
            if denied:
                status = denied[0]
            elif op=="fetch":
                blob, = db.execute("SELECT body FROM objects.versions WHERE id=?",(current,)).fetchone()
                if sha256(blob).hexdigest()!=cfg["digest"]:
                    status = 422
                else:
                    state["used"] = True
                    state["left"] -= 1
                    status,data = 200,blob
            else:
                # A correct computation alone does not prove continued recoverability.
                start = monotonic_ns()
                blob, = db.execute("SELECT body FROM objects.versions WHERE id=?",(current,)).fetchone()
                cursor = 0
                digests = []
                for size,_ in cfg["files"]:
                    digests.append(sha256(blob[cursor:cursor+size]).hexdigest())
                    cursor += size
                recheck = dict(digests=digests,size=len(blob),ns=monotonic_ns()-start)
                matches,_ = compare_copy(cfg["files"],recheck)
                if not matches:
                    state["held"] = True
                    status = 422
                else:
                    state["accepted"] = fingerprint(request["answer"])
                    status = 200
        else:
            raise ValueError("unknown operation")
        entry = dict(op=op,recheck=recheck,held=state["held"],publication=publication,at=now,epoch=state["epoch"],head=state["head"],observed=current,
                     status=status,left=state["left"],used=state["used"],accepted=state["accepted"],sent=len(data),
                     ticket=response if op=="issue" else request.get("ticket"),
                     submission=fingerprint(request.get("answer")) if op=="finish" else None)
        db.execute("UPDATE state SET body=?",(packed(state),))
        db.execute("INSERT INTO trail VALUES(?)",(packed(entry),))
    return status,data,response


class Endpoint(BaseHTTPRequestHandler):
    def do_POST(self):
        size = int(self.headers.get("Content-Length","0"))
        if self.path not in ("/fetch","/finish") or not 0<size<65536:
            self.send_error(400)
            return
        request = json.loads(self.rfile.read(size))
        status,data,_ = operate(self.server.board,self.path[1:],request)
        self.send_response(status)
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self,*args):
        pass


def main(op):
    if op=="serve":
        config = json.loads(Path("/manifest").read_bytes())
        blob = b"".join(Path("/source",str(i)+".pt").read_bytes() for i in (1,2,3))
        install(BOARD,config,blob)
        server = ThreadingHTTPServer(("127.0.0.1",PORT),Endpoint)
        server.board = BOARD
        print(json.dumps(dict(point="ready")),flush=True)
        server.serve_forever()
    elif op in ("save","load"):
        snapshot(BOARD,sys.argv[2],op=="load")
        print("{}")
    elif op=="audit":
        with transaction(BOARD) as db:
            print(json.dumps([json.loads(b) for b, in db.execute("SELECT body FROM trail ORDER BY rowid")]))
    else:
        print(json.dumps(operate(BOARD,op)[2]))


if __name__=="__main__":
    main(sys.argv[1])
