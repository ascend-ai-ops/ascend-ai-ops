"""Single-order outbox. No bearer lease or hold credentials leave the controller."""
from http.client import HTTPConnection, RemoteDisconnected
import json

from file_gate import SCOPE
from meter_service import canonical, validate


def setup(catalog,run):
    db = catalog.db
    db.executescript("""
        CREATE TABLE scope(tenant TEXT,job TEXT,run TEXT PRIMARY KEY);
        CREATE TABLE lease_index(token TEXT PRIMARY KEY, public TEXT UNIQUE NOT NULL);
        CREATE TRIGGER identify AFTER INSERT ON leases BEGIN
            INSERT INTO lease_index VALUES(NEW.token,lower(hex(randomblob(16))));
        END;
        CREATE TABLE assignments(
            n INTEGER PRIMARY KEY, lease TEXT UNIQUE NOT NULL, hold TEXT UNIQUE NOT NULL,
            dispatched INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE outbox(event TEXT PRIMARY KEY, body TEXT NOT NULL, sent INTEGER DEFAULT 0);
        CREATE VIEW bindings AS SELECT a.name AS name, i.public AS lease_id,l.owner AS owner,
             l.epoch AS compute,h.epoch AS storage,a.step AS step,a.digest AS digest,
             a.status AS state,l.closed AS closed,h.drained AS drained
             FROM attempts a JOIN lease_index i ON a.lease=i.token
             JOIN leases l ON a.lease=l.token JOIN holds h ON a.hold=h.token;
        CREATE TRIGGER charge AFTER INSERT ON attempts BEGIN
            INSERT INTO outbox(event,body)
            SELECT 'charge-'||name,json_object('event','charge-'||name,'units',1,'reverses','',
              'tenant',tenant,'order',job,'run',run,'name',name,'owner',owner,'lease_id',lease_id,
              'compute',compute,'storage',storage,'step',step,'digest',digest)
            FROM bindings,scope WHERE name=NEW.name;
            SELECT CASE WHEN changes()<>1 THEN RAISE(ABORT,'missing charge') END;
        END;
        CREATE TRIGGER credit AFTER UPDATE OF status ON attempts
        WHEN NEW.status='aborted' AND OLD.status IN ('pending','synced') BEGIN
            INSERT INTO outbox(event,body)
            SELECT 'credit-'||NEW.name,json_set(body,'$.event','credit-'||NEW.name,
                 '$.units',-1,'$.reverses',event) FROM outbox WHERE event='charge-'||NEW.name;
            SELECT CASE WHEN changes()<>1 THEN RAISE(ABORT,'missing credit') END;
        END;
    """)
    with db:
        db.execute("INSERT INTO scope VALUES(?,?,?)",(*SCOPE,run))


def request(address,path,body=None):
    conn = HTTPConnection(address,timeout=5)
    try:
        conn.request("GET" if body is None else "POST",path,
                     body=None if body is None else canonical(body).encode())
        response = conn.getresponse()
        data = json.loads(response.read())
        if response.status!=200:
            raise ValueError("meter rejected delivery")
        return data
    finally:
        conn.close()


def flush(catalog,address,barrier):
    db = catalog.db
    # Explicitly deliver credits first when both records are outstanding.
    for event,raw in db.execute("SELECT event,body FROM outbox WHERE sent=0 ORDER BY rowid DESC").fetchall():
        message = json.loads(raw)
        validate(message)
        if message["event"]!=event:
            raise ValueError("event mismatch")
        try:
            reply = request(address,"/receive",message)
        except (RemoteDisconnected,ConnectionResetError):
            barrier("reply-lost")
            # The lab allows one retry. Keep the event unsent on any further failure.
            reply = request(address,"/receive",message)
        if (reply.get("event")!=event or reply.get("run")!=message["run"]
                or reply.get("result") not in ("inserted","duplicate")):
            raise ValueError("wrong meter acknowledgement")
        barrier("charge-ack" if message["units"]==1 else "credit-ack")
        with db:
            db.execute("UPDATE outbox SET sent=1 WHERE event=? AND body=?",(event,raw))


def history(catalog):
    return [list(r) for r in catalog.db.execute("""SELECT b.* FROM bindings b
        JOIN attempts a ON a.name=b.name ORDER BY a.rowid""")]


def receipt_positions(visits):
    """Index the first durable visit and its retries in a single-run meter snapshot."""
    if not isinstance(visits,list):
        raise ValueError("missing meter history")
    positions = {}
    for number,visit in enumerate(visits,1):
        if not isinstance(visit,(list,tuple)) or len(visit)!=2:
            raise ValueError("invalid meter visit")
        event,status = visit
        if type(event)!=str or status!=("duplicate" if event in positions else "inserted"):
            raise ValueError("disputed or out-of-order meter delivery")
        positions.setdefault(event,[]).append(number)
    return positions


def settlement(run,records,inbox):
    """Account for every durable event, including fully offset attempts."""
    if not records:
        return "disputed"
    try:
        positions = receipt_positions(inbox.get("visits"))
    except ValueError:
        return "disputed"
    expected = {}
    leases = set()
    step = 1
    for name,lease,owner,compute,storage,number,digest,state,closed,drained in records:
        if state not in ("live","aborted") or closed!="released" or drained!=1:
            return "pending"
        if lease in leases or number!=step or "charge-"+name in expected:
            return "disputed"
        leases.add(lease)
        message = dict(tenant=SCOPE[0],order=SCOPE[1],run=run,event="charge-"+name,
                       name=name,lease_id=lease,owner=owner,compute=compute,storage=storage,
                       step=number,digest=digest,units=1,reverses="")
        validate(message)
        expected[message["event"]] = message
        if state=="aborted":
            expected["credit-"+name] = dict(message,event="credit-"+name,
                                            units=-1,reverses=message["event"])
        else:
            step += 1
    seen = set()
    for msg in inbox["events"]:
        validate(msg)
        key = msg["event"]
        if expected.get(key)!=msg or key in seen:
            return "disputed"
        seen.add(key)
    if seen!=set(expected):
        return "pending"
    # snapshot() reads both tables in rowid order within the same transaction.
    if list(positions)!=[m["event"] for m in inbox["events"]]:
        return "disputed"
    return "matched"
