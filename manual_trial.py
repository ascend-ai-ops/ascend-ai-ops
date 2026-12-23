"""Branch a retained lab case. Only public calibration data can enter the test container."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from time import monotonic_ns
from uuid import uuid4

from manual_archive import evidence
from manual_case import initialize, inspect, command
from recovery_fence import fingerprint, history
from recovery_site import boot, reader_image
from screening_review import candidate_check
from volume_trial import check, docker


def execute(runtime,target):
    # Pin the container by image ID. No volume, network, customer checkpoint or deployment credentials.
    raw = docker("run","--rm","-i","--network","none","--read-only","--cap-drop","ALL",
                 "--security-opt","no-new-privileges","--user","65534:65534",
                 "--tmpfs","/tmp:rw,noexec,nosuid,size=64m,mode=1777","--cpus","2","--memory","4g",
                 runtime["image"],"python","-B","recovery_profile.py","screen",
                 stdin=json.dumps(target),timeout=90)
    return json.loads(raw)


def run(db,trial,site,case,target,runtime):
    scope = initialize(db,case,trial)
    def apply(rev,actor,action,subject="",receipt=None):
        return command(db,scope,rev,actor,action,subject,receipt=receipt)
    def propose(rev):
        check(apply(rev,"operator","request_one_probe",site)=="proposed","request")
        return fingerprint(inspect(db)["permit"])
    withdrawn = propose(0)
    check(apply(1,"operator","approve",withdrawn)=="forbidden","self approval")
    check(apply(1,"reviewer","keep_hold")=="held","withdrawal")
    token = propose(2)
    check(apply(3,"reviewer","approve",withdrawn)=="unbound","stale approval")
    check(apply(3,"reviewer","approve",token)=="approved","review")
    barrier = Barrier(2)
    def compete(worker):
        barrier.wait(timeout=5)
        return apply(4,worker,"claim",token)
    with ThreadPoolExecutor(2) as pool:
        codes = list(pool.map(compete,("worker-a","worker-b")))
    check(sorted(codes)==["claimed","stale"],"permit reuse")
    actor = inspect(db)["owner"]
    check(apply(5,actor,"download",token)=="forbidden","download denied")
    begin = monotonic_ns()
    outcome = execute(runtime,target)
    end = monotonic_ns()
    check(reader_image()==runtime,"runtime changed")
    probe = dict(outcome,container_ns=end-begin)
    decision = candidate_check(target["calibration"],probe)
    receipt = dict(permit=token,scope=scope,site=site,worker=actor,
                   updates=decision["updates"],result=fingerprint(probe))
    check(apply(5,actor,"finish",token,receipt)=="reported","unbound receipt")
    check(apply(6,actor,"restore",token)=="unbound","unauthorized restore")
    check(apply(6,"operator","request_one_probe",site)!="proposed","extra probe")
    return dict(trial=trial,scope=scope,case_id=case["case_id"],site=site,events=history(db),
                runtime=runtime,probe=probe,begin=begin,end=end,receipt=receipt,state=inspect(db),
                simulation=True,release=False)


if __name__=="__main__":
    case,target = evidence()
    with TemporaryDirectory() as d:
        result = run(Path(d)/"branch.db",uuid4().hex,boot(case["run"]),case,target,reader_image())
    result.update(commit=os.environ["GITHUB_SHA"],run=os.environ["GITHUB_RUN_ID"])
    Path("manual-rehearsal.json").write_text(json.dumps(result,sort_keys=True))
