"""Feed the exact same recurrence tensors to the generated TileLang code and output projection."""
import json
import os
from pathlib import Path
import platform
import sys
import tempfile

import torch
from bridge import build

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from project import consume, weights, digest


class Norm:
    def __init__(self, call):
        self.call = call

    def forward_oot(self, x, z, out):
        self.metrics = self.call(x, z, weights()[0], out)
        return out


@torch.no_grad()
def main(folder):
    assert __debug__
    torch.set_num_threads(1)
    prior = json.loads((folder / "norm.json").read_text())
    assert platform.machine() == prior["arch"]
    target = prior["variants"]["single"]["recurrence"]
    assert digest(weights()[1]) == target["out_weight"]
    with tempfile.TemporaryDirectory() as tmp:
        norm = Norm(build(folder.resolve(), Path(tmp)))
        records = []
        for step in target["normalization"]:
            offset = step["offset"]
            x = torch.load(Path(os.environ["RUNNER_TEMP"]) / f"observed-{offset}.pt",
                           map_location="cpu", weights_only=True)
            assert digest(x) == step["x"]
            _, record = consume(x, offset, norm, "rne")
            assert record["gate"] == step["gate"] and record["z_stride"] == step["z_stride"]
            record.update(traffic=norm.metrics, same_channel=record["selected"] == step["selected"],
                          same_norm=record["norm"] == step["norm"],
                          same_projection=record["projected"] == step["projected"])
            records.append(record)
    assert len(records) == 16
    summary = {k: sum(s[k] for s in records) for k in ("same_norm", "same_projection", "same_channel")}
    print(summary, flush=True)
    (folder / "tile-consumer.json").write_text(json.dumps(
        dict(arch=platform.machine(), direct_projection_comparison=summary, steps=records),
        indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
