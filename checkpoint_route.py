"""Host orchestration for a single, transient Docker bridge after usage collection."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from select import select
import subprocess
from time import monotonic_ns
from uuid import uuid4

from alarm_review import require
from checkpoint_peer import read_file
from inference_receipt import digest
from order_checkpoint import ROLES, PEER_MEMORY, decide


def docker(*args, data=None):
    return subprocess.run(["docker", *args], input=json.dumps(data) if data is not None else None,
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          check=True, timeout=15).stdout.strip()


def command(container, mode):
    return ("exec", "-i", container, "python", "-B", "checkpoint_peer.py", mode)


def inventory(network, peers, staging, item):
    start = monotonic_ns()
    grant = item["grant"]
    net, = json.loads(docker("network", "inspect", network))
    members = net["Containers"]
    require(net["Id"] == network and set(members) == set(peers.values()), "unexpected bridge member")
    scope = digest([digest(item), network])
    frame = dict(start_ns=start, network=dict(scope=scope, internal=net["Internal"], driver=net["Driver"],
                                              peers=len(members)))
    configs = {}
    for role, container in peers.items():
        node, = json.loads(docker("inspect", container))
        host, settings = node["HostConfig"], node["NetworkSettings"]
        link, = settings["Networks"].values()
        mount, = node["Mounts"]
        require(node["Id"] == container and node["State"]["Running"]
                and link["NetworkID"] == network and link["MacAddress"] == members[container]["MacAddress"]
                and link["EndpointID"] == members[container]["EndpointID"]
                and link["IPAddress"] == members[container]["IPv4Address"].split("/")[0]
                and link["IPAddress"] and link["MacAddress"]
                and mount["Type"] == "bind" and mount["Source"] == str(staging/role)
                and mount["Destination"] == "/copy", "unexpected execution boundary")
        cfg = dict(scope=scope, boot=grant["boot"], location=grant[role],
                   ip=link["IPAddress"], mac=link["MacAddress"])
        observed = json.loads(docker(*command(container, "observe"), data=cfg))
        require(observed["endpoint"] == digest([scope, cfg["ip"], cfg["mac"]]), "unrelated endpoint")
        frame[role] = dict(observed, docker_readonly=not mount["RW"],
                           published=bool(host["PublishAllPorts"] or host["PortBindings"] or settings["Ports"]),
                           isolated=host["ReadonlyRootfs"] and not host["Privileged"] and "ALL" in host["CapDrop"]
                           and any(s.startswith("no-new-privileges") for s in host["SecurityOpt"]),
                           memory_limit=host["Memory"], nano_cpus=host["NanoCpus"])
        configs[role] = cfg
    require(configs["source"]["ip"] != configs["recipient"]["ip"], "duplicate endpoint")
    frame["cpus"] = len(os.sched_getaffinity(0))
    frame["memory_available"] = next(int(row.split()[1])*1024 for row in
                                     Path("/proc/meminfo").read_text().splitlines() if row.startswith("MemAvailable:"))
    return frame, configs


def send_once(peers, configs, log):
    for role, other in (ROLES, ROLES[::-1]):
        configs[role].update(peer=configs[other]["ip"], decision=log["decision"])
    with subprocess.Popen(["docker", *command(peers["source"], "serve")], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as server:
        try:
            json.dump(configs["source"], server.stdin)
            server.stdin.close()
            require(select([server.stdout], [], [], 5)[0] and server.stdout.readline().strip() == "ready",
                    "source unavailable")
            try:
                reply = docker(*command(peers["recipient"], "fetch"), data=configs["recipient"])
                log["received"] = json.loads(reply)
            finally:
                # A lost confirmation is not evidence that the source never sent the object.
                require(server.wait(timeout=6) == 0, "missing send receipt")
                log["sent"] = json.load(server.stdout)
        finally:
            if server.poll() is None:
                server.kill()


def deliver(staging, item, log):
    """Create no network until business, grant, phase and last-charge checks have passed."""
    # A partial order should name the last boundary without exporting Docker errors or addresses.
    log["failure"] = "create_isolated_peers"
    image = (staging/"image").read_text().strip()
    require(re.fullmatch(r"sha256:[a-f0-9]{64}", image) and os.getuid() > 0, "no local order image")
    with ExitStack() as stack:
        network = docker("network", "create", "--internal", "--driver", "bridge", "order-"+uuid4().hex)
        stack.callback(docker, "network", "rm", network)
        peers = {}
        for role in ROLES:
            mount = f"type=bind,src={staging/role},dst=/copy" + (",readonly" if role == "source" else "")
            container = docker("create", "--pull=never", "--network", network, "--read-only", "--cap-drop=ALL",
                               "--security-opt=no-new-privileges", "--user", f"{os.getuid()}:{os.getgid()}",
                               "--memory", str(PEER_MEMORY), "--memory-swap", str(PEER_MEMORY), "--cpus=0.5",
                               "--mount", mount, image, "sleep", "60")
            stack.callback(docker, "rm", "-f", container)
            peers[role] = container
            docker("start", container)
        log["failure"] = "inspect_isolated_path"
        frame, configs = inventory(network, peers, staging, item)
        log["frame"] = frame
        plan = log["decision"] = decide(item, frame, monotonic_ns())
        if plan["action"] == "fetch_once":
            log["failure"] = "one_shot_transfer"
            send_once(peers, configs, log)
        log["failure"] = "peer_cleanup"
    log["cleaned"] = True
    if plan["action"] == "fetch_once":
        log["failure"] = "host_readback"
        grant = item["grant"]
        original, copy = [read_file(staging/role/"receipt", grant["boot"], grant[role]) for role in ROLES]
        log["disk"] = dict(location=grant["recipient"], bytes=len(copy), sha256=sha256(copy).hexdigest(),
                           source_unchanged=original == copy, checked_ns=monotonic_ns())
    del log["failure"]
