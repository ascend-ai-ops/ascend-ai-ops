"""Freeze two admission rules before a fresh matched run, including waits beyond development."""
from random import Random
import proof_pipeline
from slot_review import need

REFERENCE = "51396583692"
DEVELOPMENT = (REFERENCE,"275e8416cde668db9723d52b0560f71028d08c58",
               "201da37c8343d4c438f05967e9c1135480d5c6b07ba40f61832a3ce8055be457")
CANDIDATES = ("fenced","reserve")
ARMS = ("serial","pruned",*CANDIDATES)


def contract(commit,run):
    spec = proof_pipeline.contract(commit,run)
    return dict(spec,holdout=REFERENCE,modes=list(ARMS),reserve_ns=proof_pipeline.RESERVE,
                proof_range_ms=[43,92],file_range_ms=[52,86])


def schedule(seed):
    rng = Random(seed+47)
    key = None
    for case in proof_pipeline.schedule(seed):
        j = proof_pipeline.ARMS.index(case["mode"])
        if case["stratum"]!=key:
            key = case["stratum"]
            proof_ms = rng.randint(43,92) if case["proof_ms"] else 0
            file_ms = rng.randint(52,86) if case["ms"] else 0
        yield dict(case,mode=ARMS[j],proof_ms=proof_ms,ms=file_ms,second_ms=file_ms)


def derive(source):
    """Use only development records. Round the maximum observed lag up to whole milliseconds."""
    ms = proof_pipeline.MS
    lengths = [e["accounted"]-e["finished"] for c,r in zip(proof_pipeline.schedule(source["seed"]),source["records"])
               if c["mode"]=="pruned" for e in r["events"] if e["state"]=="accept"]
    need(len(lengths)>0,"no development samples")
    return ((max(lengths)+ms-1)//ms)*ms


if __name__=="__main__":
    from pressure_archive import capture
    _,source,_,_,development = capture(DEVELOPMENT,"pipeline")
    need(derive(source)==proof_pipeline.RESERVE and development["reviews"]["pruned"]["status"]=="reject",
         "unverified reserve")
    import json
    from pathlib import Path
    import sys
    Path("slot-seal.json").write_text(json.dumps(contract(*sys.argv[1:]),sort_keys=True)+"\n")
