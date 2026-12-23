"""One lab experiment. A controller can change, but review has no reverse transition."""
from contextlib import contextmanager
from functools import lru_cache
import json
from pathlib import Path

from alarm_review import require,same
from cut_review import fingerprint
from durable_budget import boot
from recovery_fence import transaction,witness,tick,packed
from sharing_evidence import PIN as FIRST,load
from sharing_repeat import PIN as SECOND,audit,holdout


def scope(run):
    return dict(run=run,site="pilot",engine="last/ort",workload="protected",candidate="both",
                first=FIRST,second=SECOND)


@lru_cache(maxsize=1)
def verdict_digest():
    outcome = audit(load(),holdout())
    require(outcome["selected"]=="both" and outcome["action"]=="keep-reference"
            and outcome["release"] is False,"no independently verified veto")
    return fingerprint(outcome)


def receipt(run):
    return dict(scope=scope(run),outcome=verdict_digest(),verdict="veto",release=False)


def create(path,run,*,imported=None):
    """Explicit provisioning only. Never create a missing database on a reader request."""
    if imported is not None:
        require(same(imported,receipt(run)),"unverified handoff")
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    witness(path).parent.mkdir(exist_ok=True)
    path.touch(exist_ok=False)
    witness(path).touch(exist_ok=False)
    with transaction(path,create=True) as db:
        db.execute("CREATE TABLE state(id INTEGER PRIMARY KEY CHECK(id=1),body TEXT)")
        db.execute("CREATE TABLE clock(host TEXT,last_tick INTEGER)")
        db.execute("INSERT INTO clock VALUES(?,0)",(boot(),))
        db.execute("CREATE TABLE trail(body TEXT)")
        state = dict(scope=scope(run),generation=0,owner=None,sequence=0,ticket=None,reader=None,
                     phase="veto" if imported else "screening",decision=imported)
        save(db,state,"restore" if imported else "provision")


def save(db,state,action):
    at = tick(db)
    db.execute("INSERT OR REPLACE INTO state VALUES(1,?)",(packed(state),))
    db.execute("INSERT INTO trail VALUES(?)",(packed(dict(action=action,at=at,state=state)),))


@contextmanager
def change(path,run,action=None):
    with transaction(path) as db:
        raw, = db.execute("SELECT body FROM state WHERE id=1").fetchone()
        s = json.loads(raw)
        require(same(s["scope"],scope(run)) and s["phase"] in ("screening","pending","veto"),
                "wrong scope or phase")
        if s["phase"]=="veto":
            require(same(s["decision"],receipt(run)),"bad veto")
        else:
            require(s["decision"] is None,"inconsistent review")
        if action is None:
            tick(db)
        yield s
        if action:
            save(db,s,action)


def inspect(path,run):
    with change(path,run) as s:
        return s


def claim(path,run,owner,previous):
    with change(path,run,"claim") as s:
        require(type(previous)==int and previous==s["generation"] and type(owner)==str and owner,
                "lost takeover race")
        s.update(owner=owner,generation=previous+1,ticket=None)
        return dict(owner=owner,generation=previous+1)


def check(s,lease):
    require(s["owner"] and same(lease,dict(owner=s["owner"],generation=s["generation"])),"retired controller")


def issue(path,run,lease):
    with change(path,run,"issue") as s:
        check(s,lease)
        require(s["phase"]=="screening" and s["ticket"] is None and s["reader"] is None,"reader not admitted")
        s["sequence"] += 1
        s["reader"] = s["sequence"]
        s["ticket"] = dict(lease=lease,scope=fingerprint(s["scope"]),sequence=s["sequence"])
        return s["ticket"]


def accept(path,run,ticket):
    """Commit one diagnostic result only if its owner and review are still current."""
    with change(path,run,"accept") as s:
        require(s["phase"]=="screening" and ticket and same(ticket,s["ticket"]),"discard stale result")
        check(s,ticket["lease"])
        s["ticket"] = None


def retire(path,run,lease,reader):
    with change(path,run,"retire") as s:
        check(s,lease)
        require(type(reader)==int and s["reader"]==reader,"old reader exit")
        s.update(reader=None,ticket=None)


def begin(path,run):
    # The reviewer can withdraw a reader regardless of which controller currently owns it.
    with transaction(path) as db:
        s = json.loads(db.execute("SELECT body FROM state WHERE id=1").fetchone()[0])
        require(same(s["scope"],scope(run)),"foreign review")
        if s["phase"]=="screening":
            s.update(phase="pending",ticket=None)
            save(db,s,"begin")
        else:
            require(s["phase"] in ("pending","veto"),"invalid phase")


def finish(path,run,review,*,before_commit=None):
    require(same(review,receipt(run)),"review mismatch")
    with transaction(path) as db:
        s = json.loads(db.execute("SELECT body FROM state WHERE id=1").fetchone()[0])
        require(same(s["scope"],scope(run)) and s["phase"] in ("pending","veto"),"no review reservation")
        if s["phase"]=="veto":
            require(same(s["decision"],review),"different review")
            return "already-recorded"
        s.update(phase="veto",decision=review,ticket=None)
        save(db,s,"finish")
        if before_commit:
            before_commit()
    return "recorded"


def restore_gate(path,run,lease,expected,denied):
    from sharing_gate import Gate
    state = inspect(path,run)
    check(state,lease)
    gate = Gate(expected,denied)
    gate.blocked = state["phase"]!="screening"
    gate.epoch = state["sequence"]
    gate.active = state["reader"] is not None
    return gate
