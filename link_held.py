"""Sample fresh profiles only after the proposal artifact is available."""
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
from secrets import token_hex
from tempfile import TemporaryDirectory

from assistant_drill import Desk


def execute(proof, service, trainer, exercise):
    raw = Path("/tmp/link-seal.json").read_bytes()
    plans = json.loads(raw)
    sample = os.environ["LINK_SAMPLE"]
    if (sample not in ("a","b") or plans["commit"]!=proof["commit"]
            or plans["run"]!=os.environ["GITHUB_RUN_ID"] or plans["release"] is not False):
        raise ValueError("wrong sealed plan")
    nonce = token_hex(16)
    rng = Random(nonce)
    proof.update(design="link-holdout-v1", sample=sample, seed=nonce,
                 proposal=sha256(raw).hexdigest(),run=plans["run"])
    if plans["schema"]=="margin-plan-v1":
        from margin_held import run
        run(proof,plans,rng,service,trainer,exercise)
        Path("/tmp/confluence.json").write_text(json.dumps(proof))
        return
    sites = ("edge","metro","congested")
    for index,site in enumerate(sites if sample=="a" else sites[::-1]):
        plan = plans["sites"][site]
        limit = plan["limit_ms"]
        schedules = [[rng.choice((32768,65536)), rng.randint(24,48)*1_000_000,
                      rng.randint(limit-20,limit)*1_000_000] for _ in range(11)]
        order = ("historical","envelope")
        if (index+(sample=="b"))%2:
            order = order[::-1]
        for method in order:
            policy = plan[method]
            if policy not in ("small","capped","feedback"):
                raise ValueError("no approved shared-lane policy")
            arm = f"{site}-{method}"
            with TemporaryDirectory() as folder, closing(Desk(folder)) as desk:
                row = exercise(Path(folder),desk,service,trainer,policy,arm,schedules,True,
                               (10,40,100,200))
                proof["trials"].append(row)
                print(sample,arm,policy,len(row["api"]),len(row["steps"]))
    Path("/tmp/confluence.json").write_text(json.dumps(proof))
