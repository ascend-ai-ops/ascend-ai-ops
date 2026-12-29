"""Run inside the original order image, with only the received object mounted read-only."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import signal
import sys
from time import monotonic_ns

from alarm_review import require
from checkpoint_peer import FILE, ROOT, read_file
from inference_receipt import digest
from order_compat import PINNED
from site_path import mount_info


def main():
    permit, lease = json.load(sys.stdin)
    origin = permit["origin"]
    charge = origin["charge"]
    boot = sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest()
    require(os.getuid() and boot == permit["boot"] and lease["role"] == "model"
            and lease["request"] == digest(permit) and charge["step"] == 4 and charge["units"] == 1
            and charge["event"] and origin["model_version"] == 5, "wrong inference grant")
    signal.signal(signal.SIGALRM, lambda *_: os._exit(124))
    signal.setitimer(signal.ITIMER_REAL, max(1, lease["expires_ns"]-monotonic_ns())/1e9)
    mount = mount_info(ROOT, digest(permit), strict=True)
    require(mount["matches"] and mount["readonly"], "unbound recipient")
    source = {p: sha256(Path(p).read_bytes()).hexdigest() for p in ("cpu_sequence.py", "cpu_harness.py")}
    require(all(value == PINNED[p] for p, value in source.items()), "unexpected inference source")
    require(lease["issued_ns"] < monotonic_ns() < lease["expires_ns"], "expired read")
    raw = read_file(FILE, boot, permit["recipient"])
    checksum = sha256(raw).hexdigest()
    require(len(raw) == permit["bytes"] and checksum == charge["checkpoint_sha256"], "wrong step")

    import torch
    from cpu_sequence import SequencePolicy, fingerprint

    torch.set_num_threads(1)
    require(torch.__version__ == "2.7.1+cpu", "runtime drift")
    state = torch.load(BytesIO(raw), weights_only=True, map_location="cpu")
    require(type(state["version"]) is int and state["version"] == origin["model_version"], "wrong version")
    policy = SequencePolicy()
    policy.model.load_state_dict(state["model"], strict=True)
    policy.version = state["version"]
    policy.model.eval()
    model = fingerprint(policy.model)
    require(model == origin["model_sha256"], "wrong model")
    print(json.dumps(dict(kind="loaded", lease=digest(lease), ns=monotonic_ns(), version=policy.version,
                          model=model, checkpoint=checksum, bytes=len(raw), mount=permit["recipient"],
                          readonly=mount["readonly"], source=source, torch=torch.__version__)), flush=True)
    require(monotonic_ns() < lease["expires_ns"], "expired inference")
    with torch.inference_mode():
        command, = policy.model.generate(torch.tensor([permit["prompt"]], dtype=torch.long), greedy=True).tolist()
    print(json.dumps(dict(kind="prediction", lease=digest(lease), ns=monotonic_ns(), prompt=permit["prompt"],
                          command=command, model=fingerprint(policy.model))), flush=True)


if __name__ == "__main__":
    main()
