"""Read back all four committed training states after the live stream stops."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

from lease_worker import initial, restore, validate_loaded
from recovery_profile import calibrate, observation


def local():
    import torch
    baseline = calibrate()
    cpu = next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
               if s.startswith("model name"))
    return dict(cpu=cpu,torch=torch.__version__,threads=torch.get_num_threads(),
                dispatch=torch.backends.cpu.get_cpu_capability(),
                boot=sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest(),
                source={p:sha256(Path(p).read_bytes()).hexdigest() for p in
                        ("cpu_sequence.py","cpu_harness.py","lease_worker.py","recovery_profile.py")},
                baseline=baseline)


def inspect_order(desk):
    import torch
    machine = local()
    committed = []
    for step,digest,payload in desk.control.execute("SELECT step,digest,payload FROM progress ORDER BY step"):
        if sha256(payload).hexdigest()!=digest:
            raise ValueError("checkpoint readback")
        policy = initial()
        restore(policy,torch.load(BytesIO(payload),map_location="cpu",weights_only=True),step)
        validate_loaded(policy,torch.load(BytesIO(payload),map_location="cpu",weights_only=True))
        committed.append(dict(step=step,digest=digest,state=observation(policy)))
    return dict(machine=machine,committed=committed)


if __name__=="__main__":
    Path(sys.argv[1]).write_text(json.dumps(dict(local(),revision=sys.argv[2],run=sys.argv[3]),sort_keys=True))
