"""Issue and independently audit a single post-receipt development task. No torch or Docker here."""
from hashlib import sha256
from pathlib import Path
import re

from alarm_review import require, same
from inference_receipt import digest
from order_compat import PINNED, valid

GRANT = "isolated-table-tcg-once"
SECONDS = 240
NS = 10**9
PROMPT = [0, 4, 9, 16]  # First prompts(False) row in the pinned cpu_sequence.py.
HARNESS = "table-harness/v1"
MEMORY = {"model": 1536 * 2**20, "guest": 768 * 2**20}
LIMIT = {"model": 45, "guest": 75}
SOURCE = {p: PINNED[p] for p in ("cpu_sequence.py", "cpu_harness.py")}
ISOLATION = dict(network="none", readonly=True, privileged=False, nonroot=True, no_caps=True,
                 no_escalation=True, swap=0, published=False, devices=False)


def program(name):
    return Path(__file__).with_name(name).read_bytes()


def permit(site, checkpoint, log, now):
    require(checkpoint["status"] == "received" and type(now) is int and now > log["disk"]["checked_ns"]
            and checkpoint["origin"]["model_version"] == 5, "no verified receipt")
    return dict(purpose=GRANT, issued_ns=now, expires_ns=now+SECONDS*NS, boot=site["boot"],
                origin=checkpoint["origin"], transfer_sha256=digest(log), recipient=log["disk"]["location"],
                bytes=checkpoint["received_bytes"], prompt=PROMPT, harness=HARNESS, dataset=0,
                predictions=1, calls=1, external=False, release=False)


def check_packages(packages):
    names = (r"linux-image-[0-9][0-9a-z.+-]*-amd64", "qemu-system-x86", "busybox-static")
    require(len(packages) == 3 and all(
        re.fullmatch(pattern, row["name"]) and re.fullmatch(r"[0-9][a-zA-Z0-9.+~:-]*", row["version"])
        and valid(row["binary"]) and valid(row["copyright"])
        for pattern, row in zip(names, packages)), "missing guest provenance")


def issue(grant, role, frame, log, now):
    start = grant["issued_ns"]
    source = "table_infer.py"
    request = digest(grant)
    if role == "guest":
        previous = log["model"]
        start = log["ready_ns"]
        source = "table_guest.py"
        request = digest([grant, previous, log["build_ns"], start])
        check_packages(frame["packages"])
        require(previous["removed"]["ns"] < log["build_ns"] < start
                and frame["image"] == log["guest_image"]
                and frame["recipe"] == sha256(program("table_guest.Dockerfile")).hexdigest()
                and frame["container"] != previous["frame"]["container"], "foreign guest")
    require(type(now) is int and start < now < grant["expires_ns"]
            and frame["program"] == sha256(program(source)).hexdigest()
            and valid(frame["container"]) and frame["container"] == log[role]["worker"] and valid(frame["image"])
            and same(frame["isolation"], ISOLATION) and frame["recipient_ro"] is (role == "model")
            and frame["memory"] == MEMORY[role] and frame["nano_cpus"] == NS
            and frame["pids"] == 64 and frame["available"] >= frame["memory"]
            and frame["cpus"] >= 1, "ineligible task lease")
    return dict(role=role, request=request, frame_sha256=digest(frame), issued_ns=now,
                expires_ns=min(now+LIMIT[role]*NS, grant["expires_ns"]), uses=1)


def removal(row):
    receipt = row["removed"]
    return (receipt["absent"] is True and receipt["container"] == row["worker"] and valid(row["worker"])
            and type(receipt["ns"]) is int and receipt["ns"] > row.get("exited_ns", row.get("started_ns", 0)))


def inputs(model):
    event = model["events"][1]
    return [*event["command"], event["prompt"][2]-8]


def verify_role(grant, role, log, out):
    """Check each boundary before consuming the next. Keep confirmed stages on a later veto."""
    out["failed_stage"] = role + "_lease"
    row = log[role]
    if "frame" in row and (row["frame"]["available"] < MEMORY[role] or row["frame"]["cpus"] < 1):
        out["failed_stage"] = role + "_capacity"
        raise ValueError("insufficient capacity")
    lease = issue(grant, role, row["frame"], log, row["lease"]["issued_ns"])
    require(same(row["lease"], lease) and type(row["started_ns"]) is int
            and lease["issued_ns"] < row["started_ns"] < lease["expires_ns"], "stale lease")
    out[role+"_lease"] = digest(lease)
    events = row["events"]
    stamp = row["started_ns"]

    def event(i, kind):
        nonlocal stamp
        out["failed_stage"] = role + "_" + kind
        e = events[i]
        require(e["kind"] == kind and e["lease"] == digest(lease) and type(e["ns"]) is int
                and stamp < e["ns"] <= lease["expires_ns"], "unrelated or late event")
        stamp = e["ns"]
        return e

    origin = grant["origin"]
    if role == "model":
        loaded = event(0, "loaded")
        require(loaded["source"] == SOURCE and loaded["torch"] == "2.7.1+cpu"
                and loaded["version"] == origin["model_version"] and loaded["model"] == origin["model_sha256"]
                and loaded["checkpoint"] == origin["charge"]["checkpoint_sha256"]
                and loaded["bytes"] == grant["bytes"] and loaded["readonly"] is True
                and loaded["mount"] == grant["recipient"], "unverified load")
        out["loaded"] = True
        prediction = event(1, "prediction")
        out["command"] = prediction["command"]
        require(len(events) == 2 and same(prediction["prompt"], PROMPT)
                and prediction["model"] == loaded["model"]
                and same(prediction["command"], [PROMPT[0], PROMPT[1]-4]), "wrong development command")
        out["prediction"] = True
    else:
        op, col, ctx = inputs(log["model"])
        start = event(0, "started")
        payload = ("%s %d %d %d\n" % (digest(lease), op, col, ctx)).encode()
        require(valid(start["initrd"]) and start["input_sha256"] == sha256(payload).hexdigest(),
                "wrong guest task")
        event(1, "boot")
        out["boot"] = True
        serial = event(2, "serial")
        value = serial["result"]
        out["result"] = value
        base = 100*ctx + 10*col
        require(same(serial["fields"], [op, col, ctx]) and type(value) is int
                and value == (3*base+11, base+1, base+7, 6)[op], "unexpected tool result")
        out["serial_verified"] = True
        stop = event(3, "shutdown")
        require(stop["reason"] == "guest-shutdown", "missing guest shutdown")
        out["shutdown"] = True
        exit_event = event(4, "emulator_exit")
        require(len(events) == 5 and same(exit_event["exit_code"], 0), "emulator failed")
        out["emulator_exit"] = True
    out["failed_stage"] = role + "_exit"
    require(same(row["exit_code"], 0) and row["oom"] is False and type(row["exited_ns"]) is int
            and stamp < row["exited_ns"] <= lease["expires_ns"], "container exit")
    out[role+"_exit"] = True
    out["failed_stage"] = role + "_release"
    require(removal(row) and row["removed"]["ns"] <= lease["expires_ns"], "unconfirmed or late removal")
    require(set(row) == {"worker", "frame", "lease", "started_ns", "events", "exit_code", "oom",
                         "exited_ns", "removed"}, "ambiguous execution")


def review(site, checkpoint, transfer, log):
    out = dict(status="hold", failed_stage="task_permission", loaded=False, prediction=False, boot=False,
               serial_verified=False, shutdown=False, emulator_exit=False, model_exit=False, guest_exit=False,
               harness_verified=False, resources={}, automatic_retry=False, blind=False, release=False)
    # Cleanup is independently observable even on a failed task. Absence of a receipt is not release.
    if not isinstance(log, dict):
        return out
    for role in MEMORY:
        try:
            if role in log:
                out["resources"][role] = "released" if removal(log[role]) else "unconfirmed"
            else:
                out["resources"][role] = "not_observed"
        except (TypeError, ValueError, KeyError):
            out["resources"][role] = "unconfirmed"
    image = "not_observed"
    if "build_ns" in log:
        image = "unconfirmed"
        try:
            removed = log["image_removed"]
            if (removed["absent"] is True and valid(log["guest_image"]) and removed["image"] == log["guest_image"]
                    and type(removed["ns"]) is int and removed["ns"] > log["ready_ns"]):
                image = "tag_removed"
        except (TypeError, KeyError):
            pass
    out["resources"]["guest_image"] = image
    try:
        if checkpoint["status"] != "received":
            out["failed_stage"] = "checkpoint_delivery"
            return out
        grant = permit(site, checkpoint, transfer, log["permit"]["issued_ns"])
        require(same(grant, log["permit"]), "unrelated grant")
        out.update(permit_sha256=digest(grant), prompt=PROMPT)
        out["failed_stage"] = "model_image"
        require("model" in log, "missing model image")
        verify_role(grant, "model", log, out)
        out["failed_stage"] = "guest_image"
        require(log["model"]["removed"]["ns"] < log["build_ns"] < log["ready_ns"] < grant["expires_ns"],
                "unbound image build")
        verify_role(grant, "guest", log, out)
        out["failed_stage"] = "tool_harness"
        require(same(log["verification"], dict(source=SOURCE["cpu_harness.py"], harness=HARNESS,
                     rewards=[1], counts={("sum", "min", "max", "span")[out["command"][0]]: 1},
                     lease=digest(log["guest"]["lease"]), result=out["result"])), "unverified trace")
        out["harness_verified"] = True
        out["failed_stage"] = "task_release"
        require(image == "tag_removed" and log["guest"]["removed"]["ns"] < log["verified_ns"] < removed["ns"]
                < log["finished_ns"] <= grant["expires_ns"]
                and set(log) == {"permit", "model", "build_ns", "guest_image", "ready_ns", "guest",
                                 "verification", "verified_ns", "image_removed", "finished_ns"}, "task incomplete")
        out.update(status="accepted", failed_stage=None, elapsed_ns=log["finished_ns"]-grant["issued_ns"])
    except (KeyError, TypeError, ValueError, IndexError, OSError):
        pass
    return out
