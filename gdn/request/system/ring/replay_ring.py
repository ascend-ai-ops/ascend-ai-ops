"""Change only the single-row FLA update in the staged 16-step request."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import request_flow as flow
from request_flow import single, torch

src = flow.load("fla_update_sources", HERE / "source.py")
bridge = flow.load("fla_update_bridge", HERE / "bridge.py")


class Convolution:
    def __init__(self, prefill, update):
        self.prefill = prefill
        self.update = update
        self.totals = Counter()
        self.steps = []

    def __call__(self, qkv, w, history):
        if len(qkv) == 64:
            assert not self.steps
            return self.prefill(qkv, w, history)
        previous = history.clone()
        y, counters = self.update(qkv, w, history)
        assert torch.equal(history[0, :2], previous[0, 1:]) and torch.equal(history[0, 2], qkv[0])
        assert y.isfinite().all() and y.shape == (1, 8192)
        self.totals.update(counters)
        self.steps.append(counters)
        return y, counters


@torch.no_grad()
def main(folder, root):
    assert __debug__
    torch.set_num_threads(1)
    headers = src.prepare(root)
    update = []
    for i, path in enumerate(headers):
        out = root / f"impl{i}"
        out.mkdir(exist_ok=True)
        update.append(bridge.build(path, out, bool(i)))

    req = single.req
    arch = platform.machine()
    routing = single.dispatch.install(req)
    classes, buffers = flow.verify_worker(root)
    state = req.modules(root / "io")["candidate"]
    meta = json.loads((req.GDN / "evidence" / arch / "ascendc.json").read_text())["live"]
    gate = req.build(req.GDN / "bridge" / arch, root, "live", meta)
    flatten = req.indexer()
    prefill = flow.chain.conv.build(root)
    provide = flow.sources.variants(root)["original"]
    recurrent = flow.chain.consumer.module(root, False)
    split = flow.chain.splitters(root)
    norm, _ = flow.norm_src.variants(root)["candidate"]
    sides = {}
    with patch.object(req, "project", flow.gate_input):
        for label, op in zip(("original", "candidate"), update, strict=True):
            conv = Convolution(prefill, op)
            engine = flow.Engine(False, (provide, recurrent, norm, conv, split))
            result = single.run(classes["single"], buffers, state, gate, flatten, True, engine)
            assert len(conv.steps) == 15 and all(row == conv.steps[0] for row in conv.steps)
            sides[label] = dict(request=result, per_decode=conv.steps[0], totals=conv.totals)
    left, right = sides.values()
    assert left["request"] == right["request"]
    assert routing["calls"][:16] == routing["calls"][16:] and len(routing["calls"]) == 32
    a, b = left["totals"], right["totals"]
    pairs = 15 * 16
    for key in ("set_flags", "wait_flags", "mte2_v_sets", "mte2_v_waits", "state_sets", "state_waits"):
        assert a[key] - b[key] == pairs, (key, a, b)
    for key in ("mte2_copies", "mte3_copies", "weight_read_bytes", "history_read_bytes",
                "ring_elements_checked", "input_sets", "input_waits"):
        assert a[key] == b[key] > 0, key
    assert b["state_sets"] == b["state_waits"] == 0
    assert a["input_waits"] == pairs and b["ring_elements_checked"] == 4 * 8192 * 15
    assert a["history_slots_on_input_wait"] == 0 and b["history_slots_on_input_wait"] == 3 * pairs
    report = dict(arch=arch, mode="UPDATE", tile=512, device_compile=False, events_modelled=True,
                  sources=src.PIN, fla=src.REV, candidate_header=src.CANDIDATE, ascend=req.ASCEND["rev"],
                  patch=hashlib.sha256((HERE / "ring.patch").read_bytes()).hexdigest(),
                  dispatch=routing, variants=sides, avoided_event_pairs=pairs)
    (folder / "ring.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("verified", a, b, [t["channel"] for t in right["request"]["steps"]], flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(sys.argv[2]), Path(tmp))
