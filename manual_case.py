"""Isolated copy of a verified operator case. Actors are fixtures, never customer credentials."""
import json
from pathlib import Path
import re
from time import monotonic_ns

from durable_budget import boot
from recovery_fence import fingerprint, packed, tick, transaction, witness
from restart_review import require

# The action table has no transfer, deploy, charge, policy change or automatic restart.
ROLES = {"operator":"dispatch","reviewer":"control","worker-a":"probe","worker-b":"probe"}
TTL = 120_000_000_000


def initial_state(case,trial):
    # Caller binds the case to the independently checked order archive.
    payload = {k:v for k,v in case.items() if k!="case_id"}
    require(fingerprint(payload)==case["case_id"] and case["status"]=="manual_review"
            and case["release"] is False and case["accepted_batches"]==0
            and re.fullmatch("[0-9a-f]{32}",trial),"invalid held case")
    scope = fingerprint(dict(case=case["case_id"],sandbox=trial,subject="calibration-only"))
    return dict(scope=scope,phase="hold",revision=0,permit=None,owner=None,remaining=1,
                excluded=[case["origin"]]+[r["site"] for r in case["reasons"]])


def initialize(path,case,trial):
    state = initial_state(case,trial)
    witness(path).parent.mkdir(exist_ok=True)
    witness(path).touch(exist_ok=False)
    Path(path).touch(exist_ok=False)
    with transaction(path,create=True) as db:
        db.execute("CREATE TABLE clock(host TEXT,last_tick INTEGER)")
        db.execute("INSERT INTO clock VALUES(?,?)",(boot(),monotonic_ns()))
        db.execute("CREATE TABLE trail(body TEXT)")
        db.execute("CREATE TABLE state(body TEXT)")
        db.execute("INSERT INTO state VALUES(?)",(packed(state),))
    return state["scope"]


def inspect(path):
    with transaction(path) as db:
        return json.loads(db.execute("SELECT body FROM state").fetchone()[0])


def transition(state,now,scope,revision,actor,action,subject="",*,receipt=None):
    """Evaluate one command at its observation time without changing the supplied snapshot."""
    state = state.copy()
    before = state["revision"]
    phase = state["phase"]
    role = ROLES.get(actor)
    permit = state["permit"]
    outcome = "forbidden"
    if scope!=state["scope"] or type(revision)!=int or revision!=before:
        outcome = "stale"
    elif phase=="closed":
        outcome = "closed"
    elif action=="request_one_probe" and phase=="hold" and role=="dispatch" and state["remaining"]:
        if (isinstance(subject,str) and re.fullmatch("[0-9a-f]{64}",subject)
                and subject not in state["excluded"]):
            plan = dict(scope=scope,revision=before,site=subject,updates=4,download=False,
                        bill=False,restore=False,expires=now+TTL)
            state.update(phase="pending",permit=plan)
            outcome = "proposed"
        else:
            outcome = "invalid-site"
    elif action in ("keep_hold","close_migration") and role in ("dispatch","control") and subject=="":
        state.update(phase="closed" if action=="close_migration" else "hold",permit=None,owner=None)
        outcome = "closed-by-operator" if action=="close_migration" else "held"
    elif not permit or subject!=fingerprint(permit):
        outcome = "unbound"
    elif now>=permit["expires"]:
        outcome = "expired"
    elif phase=="pending" and action=="approve" and role=="control":
        state["phase"]="ready"
        outcome = "approved"
    elif phase=="ready" and action=="claim" and role=="probe" and state["remaining"]==1:
        state.update(phase="running",owner=actor,remaining=0)
        outcome = "claimed"
    elif phase=="running" and action=="finish" and role=="probe" and actor==state["owner"]:
        if (isinstance(receipt,dict) and receipt.get("permit")==subject and
                receipt.get("site")==permit["site"] and receipt.get("worker")==actor
                and receipt.get("scope")==scope and type(receipt.get("updates"))==int
                and 1<=receipt["updates"]<=permit["updates"] and
                re.fullmatch("[0-9a-f]{64}",str(receipt.get("result")))):
            state.update(phase="review_after_probe",permit=None,owner=None,receipt=fingerprint(receipt))
            outcome = "reported"
        else:
            outcome = "invalid-receipt"
    if outcome in ("proposed","approved","claimed","held","closed-by-operator","reported"):
        state["revision"] += 1
    entry = dict(at=now,scope=scope,revision=revision,actor=actor,action=action,subject=subject,
                 receipt=fingerprint(receipt) if receipt is not None else None,
                 outcome=outcome,phase=state["phase"],current=state["revision"],remaining=state["remaining"])
    return state,entry


def command(path,scope,revision,actor,action,subject="",*,receipt=None):
    """Serialize the operator, independent reviewer and contenders, including denied attempts."""
    with transaction(path) as db:
        now = tick(db)
        state = json.loads(db.execute("SELECT body FROM state").fetchone()[0])
        updated,entry = transition(state,now,scope,revision,actor,action,subject,receipt=receipt)
        if updated["revision"]!=state["revision"]:
            db.execute("UPDATE state SET body=?",(packed(updated),))
        db.execute("INSERT INTO trail VALUES(?)",(packed(entry),))
        return entry["outcome"]
