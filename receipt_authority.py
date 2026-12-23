"""One non-rewound recipient for an open order. Files beside a writer are projections only."""
from contextlib import closing,contextmanager
import json
import sqlite3

from alarm_review import same
from closed_book import digest,files
from fork_journal import attach,classify,create,head,prefix,provision,read,valid_id
from meter_service import canonical,validate
from meter_volume import Fenced,open_existing


def initialize(path,book,writer,events):
    """Start a new lab order with a pre-approved list of unique changes."""
    valid_id(writer)
    if not events or len({m["event"] for m in events})!=len(events):
        raise ValueError("expected distinct events")
    for event in events:
        validate(event)
        if event["run"]!=events[0]["run"]:
            raise ValueError("mixed orders")
    create(path,book,primary=True)
    with closing(open_existing(path)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE recipient_only(plan TEXT, phase TEXT)")
        db.execute("INSERT INTO recipient_only VALUES(?,'active')",(canonical(events),))
        db.execute("UPDATE grant_state SET epoch=1,writer=?",(writer,))


def projection(ref,book):
    provision(*files(ref),book)
    with closing(open_existing(ref.journal)) as db,db:
        db.execute("CREATE TABLE projection_only(book TEXT)")
        db.execute("INSERT INTO projection_only VALUES(?)",(book,))


@contextmanager
def session(path,book):
    try:
        with closing(open_existing(path)) as db,db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            rows = read(db,book)
            (epoch,writer), = db.execute("SELECT epoch,writer FROM grant_state").fetchall()
            (plan,phase), = db.execute("SELECT plan,phase FROM recipient_only").fetchall()
            events = json.loads(plan)
            if len(rows)>len(events) or any(r[3]!="inserted" or not same(r[2],events[i])
                                            for i,r in enumerate(rows)):
                raise Fenced("recipient history mismatch")
            yield db,rows,events,dict(book=book,epoch=epoch,writer=writer,phase=phase,
                                     head=head(rows),plan=digest(events))
    except sqlite3.Error as exc:
        raise Fenced("recipient unavailable") from exc


def current(path,book):
    with session(path,book) as (_,rows,_,state):
        return state,rows


def freeze(path,expected):
    with session(path,expected["book"]) as (db,_,_,state):
        if not same(expected,state) or state["phase"]!="active":
            raise Fenced("changed before freeze")
        db.execute("UPDATE recipient_only SET phase='held'")
        return dict(state,phase="held")


def transfer(path,expected,next_writer,approval):
    """Lab controller provides a scoped decision after waiting for the former worker."""
    valid_id(next_writer)
    with session(path,expected["book"]) as (db,rows,events,state):
        if state["phase"]!="held" or not same(expected,state) or len(rows)==len(events):
            raise Fenced("not held at reviewed position")
        if state["writer"]==next_writer or not same(approval,dict(scope=digest([state,next_writer]),
                exit_observed=True,operations=True,billing=True,reconciled=head(rows))):
            raise Fenced("incomplete approval")
        db.execute("UPDATE grant_state SET epoch=epoch+1,writer=?",(next_writer,))
        db.execute("UPDATE recipient_only SET phase='active'")
        return dict(state,writer=next_writer,epoch=state["epoch"]+1,phase="active")


def post(path,grant,anchor,message=None,*,before_commit=None):
    """Commit and verify the current writer inside the same transaction. No auto-provisioning."""
    with session(path,grant["book"]) as (db,rows,plan,state):
        if state["phase"]!="active" or not same(grant,state):
            raise Fenced("inactive or stale grant")
        prefix(rows,anchor)
        receipt = None
        if message is not None:
            validate(message)
            disposition = classify(rows,message)
            if disposition=="conflict":
                raise Fenced("conflicting body")
            if disposition=="inserted":
                if not same(state["head"],anchor):
                    raise Fenced("reconcile first")
                if len(rows)>=len(plan) or not same(message,plan[len(rows)]):
                    raise Fenced("outside approved sequence")
                item = [grant["epoch"],grant["writer"],message,disposition]
                rows.append(item)
                db.execute("INSERT INTO records VALUES(?,?)",(len(rows),canonical(item)))
                if before_commit:
                    before_commit()
            index = next(i for i,row in enumerate(rows,1) if same(row[2],message))
            receipt = dict(result=disposition,position=index,origin=rows[index-1][:2],
                           delta=message["units"] if disposition=="inserted" else 0)
        return dict(state=dict(state,head=head(rows)),tail=rows[anchor[0]:],receipt=receipt)


def sync(ref,path,grant,message=None,*,before_commit=None,after=None):
    """Lost responses leave the local projection untouched. Always recheck with the recipient."""
    book = grant["book"]
    with closing(open_existing(ref.journal)) as db,db:
        attach(db,ref)
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT book FROM projection_only").fetchall()!=[(book,)]:
            raise Fenced("not an open projection")
        rows = read(db,book)
        (epoch,writer), = db.execute("SELECT * FROM grant_state").fetchall()
        if epoch>grant["epoch"] or (epoch==grant["epoch"] and writer!=grant["writer"]):
            raise Fenced("projection already transferred")
        old = [(book,epoch,writer,*head(rows))]
        if any(db.execute("SELECT * FROM "+table).fetchall()!=old
               for table in ("proof.confirmed","origin.ack")):
            raise Fenced("inconsistent local projection")
        response = post(path,grant,head(rows),message,before_commit=before_commit)
        if after:
            after(response)
        for row in response["tail"]:
            rows.append(row)
            db.execute("INSERT INTO records VALUES(?,?)",(len(rows),canonical(row)))
        if not same(head(rows),response["state"]["head"]):
            raise Fenced("incomplete receipt")
        db.execute("UPDATE grant_state SET epoch=?,writer=?",(grant["epoch"],grant["writer"]))
        for table in ("proof.confirmed","origin.ack"):
            db.execute("UPDATE "+table+" SET epoch=?,writer=?,n=?,digest=? WHERE book=?",
                       (grant["epoch"],grant["writer"],*head(rows),book))
        return response
