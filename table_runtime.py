"""Runner-side execution of the one-shot development task after the original handoff."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
from time import monotonic_ns
from uuid import uuid4

from alarm_review import require
from inference_receipt import digest
from table_task import (GRANT, HARNESS, MEMORY, NS, SECONDS, SOURCE, inputs, issue,
                        permit, program, verify_role)


def docker(*args, deadline=None, data=None, output=subprocess.PIPE):
    timeout = 15 if deadline is None else (deadline-monotonic_ns())/NS
    require(timeout > 0, "task timed out")
    return subprocess.run(["docker", *args], input=data, text=True, stdout=output, stderr=subprocess.DEVNULL,
                          check=True, timeout=timeout).stdout


def room():
    available = next(int(line.split()[1])*1024 for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    return dict(cpus=len(os.sched_getaffinity(0)), available=available)


def inventory(staging, role, node, grant, code, image):
    host = node["HostConfig"]
    require(node["Image"] == image and node["State"]["Status"] == "created", "wrong worker")
    isolation = dict(network=host["NetworkMode"], readonly=host["ReadonlyRootfs"], privileged=host["Privileged"],
                     nonroot=node["Config"]["User"] == f"{os.getuid()}:{os.getgid()}" and os.getuid() > 0,
                     no_caps="ALL" in host["CapDrop"] and not host["CapAdd"],
                     no_escalation=any(v.startswith("no-new-privileges") for v in host["SecurityOpt"]),
                     swap=host["MemorySwap"]-host["Memory"], published=bool(host["PortBindings"]),
                     devices=bool(host["Devices"] or host["DeviceRequests"]))
    mounts = [m for m in node["Mounts"] if m["Type"] != "tmpfs"]
    if role == "model":
        mount, = mounts
        require(mount["Type"] == "bind" and mount["Source"] == str(staging/"recipient")
                and mount["Destination"] == "/copy" and not mount["RW"], "wrong recipient")
    else:
        require(not mounts, "unexpected tool mount")
    frame = dict(isolation=isolation, container=digest([grant, node["Id"]]), image=digest([grant, image]),
                 program=sha256(code).hexdigest(), memory=host["Memory"], nano_cpus=host["NanoCpus"],
                 pids=host["PidsLimit"], recipient_ro=bool(mounts))
    if role == "guest":
        versions = staging/"versions"
        docker("cp", node["Id"]+":/versions", str(versions), deadline=grant["expires_ns"])
        frame["recipe"] = sha256(program("table_guest.Dockerfile")).hexdigest()
        frame["packages"] = [dict(name=name, version=version, binary=binary, copyright=notice)
                             for name, version, binary, notice in
                             (line.split() for line in versions.read_text().splitlines())]
    return dict(frame, **room())


def execute(staging, role, image, log):
    grant = log["permit"]
    expiry = grant["expires_ns"]
    memory = str(MEMORY[role])
    code = program("table_infer.py" if role == "model" else "table_guest.py")
    args = ["--mount", f"type=bind,src={staging/'recipient'},dst=/copy,readonly"] if role == "model" else []
    python = ["python", "-B"] if role == "model" else ["python3", "-I", "-B"]
    row = log[role] = dict(events=[])
    owner = "table.task=" + uuid4().hex
    log["failure"] = role + "_create"
    try:
        cid = docker("create", "--label", owner, "-i", "--pull=never", "--network=none", "--read-only",
                     "--user", f"{os.getuid()}:{os.getgid()}", "--security-opt=no-new-privileges", "--cap-drop=ALL",
                     "--tmpfs", "/tmp:rw,noexec,nodev,nosuid,size=32m,mode=1777", "--pids-limit=64", "--cpus=1",
                     "--memory", memory, "--memory-swap", memory, *args, image, *python, "-c", code.decode(),
                     deadline=expiry).strip()
        row["worker"] = digest([grant, cid])
        log["failure"] = role + "_lease"
        node, = json.loads(docker("inspect", cid, deadline=expiry))
        require(re.fullmatch("[0-9a-f]{64}", cid) and node["Id"] == cid, "unknown worker")
        row["frame"] = inventory(staging, role, node, grant, code, image)
        lease = row["lease"] = issue(grant, role, row["frame"], log, monotonic_ns())
        payload = [grant, lease] if role == "model" else [
            digest(lease), inputs(log["model"]), [p["binary"] for p in row["frame"]["packages"]],
            lease["expires_ns"], grant["boot"]]
        log["failure"] = role + "_run"
        # Retain only structured emitted receipts, even after timeout or a nonzero exit.
        with (staging/role).open("x+") as stream:
            row["started_ns"] = monotonic_ns()
            try:
                docker("start", "-a", "-i", cid, data=json.dumps(payload), output=stream, deadline=lease["expires_ns"])
            finally:
                stream.seek(0)
                for line in stream:
                    row["events"].append(json.loads(line))
                state = json.loads(docker("inspect", "--format", "{{json .State}}", cid))
                if state["Status"] == "exited":
                    row.update(exited_ns=monotonic_ns(), exit_code=state["ExitCode"], oom=state["OOMKilled"])
        log["failure"] = role + "_release"
    finally:
        identity = docker("container", "ls", "--all", "--quiet", "--no-trunc", "--filter", "label="+owner).strip()
        if identity:
            require(re.fullmatch("[a-f0-9]{64}", identity), "ambiguous worker")
            row.setdefault("worker", digest([grant, identity]))
            docker("rm", "-f", identity)
            require(not docker("container", "ls", "--all", "--quiet", "--filter", "id="+identity).strip(),
                    "worker remains")
            row["removed"] = dict(container=digest([grant, identity]), absent=True, ns=monotonic_ns())
    log["failure"] = role + "_review"
    verify_role(grant, role, log, {})


def confirm(log):
    grant = log["permit"]
    origin = grant["origin"]
    path = Path("ray-source/ci/cpu_harness.py")
    checksum = sha256(path.read_bytes()).hexdigest()
    require(checksum == SOURCE[path.name], "unlocked tool verifier")
    harness = runpy.run_path(str(path))
    event = log["model"]["events"][1]
    serial = log["guest"]["events"][2]
    op, col, _ = serial["fields"]
    batch = origin["model_version"], event["model"], [event["prompt"]], [event["command"]]
    trace = HARNESS, origin["model_version"], origin["model_sha256"], [[0, op, col, serial["result"]]]
    rewards, counts = harness["verify"](batch, trace, [grant["prompt"]], dataset=0)
    log["verification"] = dict(source=checksum, harness=HARNESS, rewards=rewards, counts=counts,
                               lease=digest(log["guest"]["lease"]), result=serial["result"])
    log["verified_ns"] = monotonic_ns()


def perform(staging, site, checkpoint, transfer, log):
    log["failure"] = "task_permission"
    require(os.environ.get("OPS_TABLE_GRANT") == GRANT and os.environ.get("OPS_TABLE_SECONDS") == str(SECONDS)
            and os.getuid() > 0, "missing separate task grant")
    grant = log["permit"] = permit(site, checkpoint, transfer, monotonic_ns())
    log["failure"] = "model_image"
    image = (staging/"image").read_text().strip()
    require(re.fullmatch("sha256:[a-f0-9]{64}", image)
            and docker("image", "inspect", "--format", "{{.Id}}", image, deadline=grant["expires_ns"]).strip()
            == image, "missing original image")
    execute(staging, "model", image, log)
    log["failure"] = "guest_image"
    tag = "table-" + uuid4().hex + ":once"
    log["build_ns"] = monotonic_ns()
    try:
        # Only the generic Debian recipe goes to the local builder. No repository context.
        docker("build", "--quiet", "-t", tag, "-", data=program("table_guest.Dockerfile").decode(),
               deadline=grant["expires_ns"])
        image = docker("image", "inspect", "--format", "{{.Id}}", tag, deadline=grant["expires_ns"]).strip()
        require(re.fullmatch("sha256:[a-f0-9]{64}", image), "missing guest image")
        log["guest_image"] = digest([grant, image])
        log["ready_ns"] = monotonic_ns()
        execute(staging, "guest", image, log)
        log["failure"] = "tool_harness"
        confirm(log)
        log["failure"] = "task_release"
    finally:
        if docker("image", "ls", "--quiet", "--filter", "reference="+tag).strip():
            docker("image", "rm", tag)
            require(not docker("image", "ls", "--quiet", "--filter", "reference="+tag).strip(), "image remains")
            log["image_removed"] = dict(image=log.get("guest_image"), absent=True, ns=monotonic_ns())
    log["finished_ns"] = monotonic_ns()
    del log["failure"]
