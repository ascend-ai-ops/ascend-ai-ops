"""Run-scoped disaster-recovery drill. No model input from users, no deployment or accounting access."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from threading import Barrier
from shutil import copyfile
from time import monotonic_ns
from uuid import uuid4

from journey_review import audit
from recovery_fence import act, fingerprint, govern, history, initialize
from volume_trial import check, docker


def boot(run):
    return sha256((run+":"+Path("/proc/sys/kernel/random/boot_id").read_text().strip()).encode()).hexdigest()


def inputs():
    raw = Path("journey.json").read_bytes()
    report = json.loads(raw)
    run = os.environ["GITHUB_RUN_ID"]
    audit(report,os.environ["GITHUB_SHA"],run)
    files = [[line["size"],line["digest"]] for line in report["journey"]["lines"]]
    ref = [{k:v for k,v in row.items() if k!="binding"} for row in report["proofs"]]
    return run,sha256(raw).hexdigest(),files,ref


def profile():
    result = json.loads(docker("run","--rm","--network","none","usage-lab",
                               "python","-B","recovery_profile.py"))
    print("replay profile",result,flush=True)
    return result


def isolated(script,data,*args):
    return json.loads(docker("run","--rm","-i","--network","none","--read-only",
        "--cap-drop","ALL","--security-opt","no-new-privileges","--user","65534:65534",
        "--tmpfs","/tmp:rw,noexec,nosuid,size=64m,mode=1777","--cpus","2","--memory","4g",
        "usage-lab","python","-B",script,*args,stdin=json.dumps(data),timeout=120))


def prepare():
    evidence = Path("journey.json")
    record = json.loads(evidence.read_bytes())
    record["placement_mode"] = "rng-drill" if os.environ.get("EXHAUST_SITES")=="true" else "ordinary"
    record["replay_cpu"] = profile()
    check([r["reference"] for r in record["replay_cpu"]["calibration"][:3]]==
          [r["reference"] for r in record["proofs"]],"source calibration")
    from screening_review import study
    reference = record["replay_cpu"]["calibration"]
    record["screening"] = isolated("screening_trial.py",reference)
    print("paired trials",study(reference,record["screening"]),flush=True)
    evidence.write_text(json.dumps(record))
    run,anchor,files,_ = inputs()
    out = Path("synthetic-replica")
    out.mkdir()
    for step,(size,digest) in enumerate(files,1):
        src = Path("received")/f"{step}.pt"
        check(not src.is_symlink() and src.is_file() and 0<size<=8*1024*1024,"source type")
        data = src.read_bytes()
        check(len(data)==size and sha256(data).hexdigest()==digest,"foreign object")
        (out/src.name).write_bytes(data)
    with open(os.environ["GITHUB_OUTPUT"],"a") as stream:
        print("anchor="+anchor,"origin="+boot(run),sep="\n",file=stream)


def measure(instance):
    info, = json.loads(docker("inspect",instance))
    mount, = [x for x in info["Mounts"] if x["Destination"]=="/replica"]
    cfg = info["HostConfig"]
    check(info["Id"]==instance and info["State"]["Running"] and mount["Type"]=="volume"
          and not mount["RW"] and cfg["NetworkMode"]=="none" and cfg["ReadonlyRootfs"]
          and not any(x["Type"]=="bind" for x in info["Mounts"]),"unsafe mount")
    return mount["Name"]


def provision(vol,files):
    code = """from pathlib import Path
from hashlib import sha256
import json
for i,(size,obj) in enumerate(json.loads(input()),1):
    data = Path('/source/'+str(i)+'.pt').read_bytes()
    if len(data)!=size or sha256(data).hexdigest()!=obj: raise ValueError('payload')
    target = Path('/copy/'+str(i)+'.pt')
    with target.open('xb') as f: f.write(data)
print(json.dumps([sha256(p.read_bytes()).hexdigest() for p in sorted(Path('/copy').glob('*.pt'))]))"""
    result = json.loads(docker("run","--rm","-i","--network","none","--read-only",
                               "-v",str(Path("synthetic-replica").resolve())+":/source:ro",
                               "-v",vol+":/copy","usage-lab","python","-B","-c",code,
                               stdin=json.dumps(files)))
    check(result==[obj for _,obj in files],"copy mismatch")
    return result


def reader_image():
    info, = json.loads(docker("image","inspect","usage-lab"))
    code = """from importlib.metadata import distributions
import json
packages = {d.metadata['Name'].lower():d.version for d in distributions()}
print(json.dumps(dict(ray=packages.get('ray'),numpy=packages['numpy'],torch=packages['torch'])))"""
    packages = json.loads(docker("run","--rm","--network","none","--read-only",
                                 info["Id"],"python","-B","-c",code))
    check(packages==dict(ray=None,numpy="2.2.6",torch="2.7.1+cpu"),"unexpected reader dependencies")
    return dict(image=info["Id"],size=info["Size"],packages=packages)


def select(origin,expected,slot):
    run,anchor,_,_ = inputs()
    site = boot(run)
    check(anchor==expected and site!=origin and slot in ("1","2","3"),"origin or candidate")
    source = json.loads(Path("journey.json").read_bytes())["replay_cpu"]
    from screening_review import candidate_check
    from restart_review import same
    runtime = reader_image()
    start = monotonic_ns()
    mode = json.loads(Path("journey.json").read_bytes())["placement_mode"]
    change = (1,2,4)[int(slot)-1] if mode=="rng-drill" else None
    args = ["drill",str(change)] if change else ["screen"]
    probe = isolated("recovery_profile.py",source,*args)
    result = dict(slot=int(slot),site=site,anchor=anchor,runtime=runtime,container_ns=monotonic_ns()-start,**probe)
    result["requested_shift"] = change
    print("screen",candidate_check(source["calibration"],result),flush=True)
    eligible = same(dict(result["cpu"],cpu=""),dict(source,cpu=""))
    check(result["eligible"] is eligible,"disputed screening decision")
    check(not change or not eligible,"drill did not reject")
    Path("candidate-"+slot+".json").write_text(json.dumps(result))
    with open(os.environ["GITHUB_OUTPUT"],"a") as stream:
        print("eligible="+str(eligible).lower(),file=stream)
    print("eligible",eligible)


def run_site(origin,expected,slot):
    run,anchor,files,ref = inputs()
    local = boot(run)
    cpu = profile()
    candidate = json.loads(Path("candidate-"+slot+".json").read_bytes())
    from restart_review import same
    from screening_review import candidate_check
    source = json.loads(Path("journey.json").read_bytes())["replay_cpu"]
    candidate_check(source["calibration"],candidate)
    check(same(candidate,dict(candidate,runtime=reader_image(),slot=int(slot),site=local,anchor=anchor,cpu=cpu,eligible=True))
          and same(dict(source,cpu=""),dict(cpu,cpu="")) and origin!=local and anchor==expected,
          "unapproved site")
    db = Path("replacement.db")
    initialize(db,anchor,fingerprint(ref))
    volumes = ["recovery-"+uuid4().hex for _ in range(2)]
    mounts,workers,outputs = {},[],[]

    def launch(vol):
        cid = docker("run","-d","--network","none","--read-only","--cap-drop","ALL",
                     "--security-opt","no-new-privileges","--user","65534:65534",
                     "--tmpfs","/tmp:rw,noexec,nosuid,size=64m,mode=1777",
                     "--cpus","2","--memory","4g","-v",vol+":/replica:ro",
                     "usage-lab","sleep","360")
        workers.append(cid)
        check(measure(cid)==vol,"mount mismatch")
        return cid

    def attempt(ticket,cid,status,result=None):
        check(act(db,ticket,cid,measure(cid),result)==status,status)

    def compute(ticket,cid):
        begin = monotonic_ns()
        payload = dict(files=files,challenge=ticket["challenge"],anchor=anchor)
        answer = json.loads(docker("exec","-i",cid,"python","-B","recovery_node.py",
                                  stdin=json.dumps(payload),timeout=90))
        outputs.append(dict(instance=cid,start=begin,end=monotonic_ns(),answer=answer))
        check(fingerprint(answer["proofs"])==fingerprint(ref),"state drift")
        return answer

    try:
        for v in volumes:
            docker("volume","create",v)
            mounts[v] = provision(v,files)
        a,b,c = launch(volumes[0]),launch(volumes[1]),launch(volumes[1])
        one = govern(db,0,volumes[0])
        preview = dict(instance=a,at=monotonic_ns(),volume=measure(a))
        govern(db,1)
        attempt(one,a,"revoked")
        three = govern(db,2,volumes[1])
        attempt(one,a,"obsolete")
        attempt(three,a,"wrong-volume")
        attempt(three,b,"claimed")
        late = compute(three,b)
        govern(db,3)
        attempt(three,b,"revoked",late)
        five = govern(db,4,volumes[1])
        attempt(three,b,"obsolete",late)
        barrier = Barrier(2)
        def race(cid):
            mount = measure(cid)
            barrier.wait(timeout=10)
            return act(db,five,cid,mount)
        with ThreadPoolExecutor(2) as pool:
            codes = list(pool.map(race,(b,c)))
        check(sorted(codes)==["claimed","occupied"],"contention")
        owner = (b,c)[codes.index("claimed")]
        attempt(five,owner,"wrong-result",late)
        # Only the board is rolled back. No live writers or open connections during replacement.
        copyfile(db,"before-submit.db")
        clean = compute(five,owner)
        attempt(five,owner,"verified",clean)
        attempt(five,owner,"closed",clean)
        copyfile(db,"confirmed.db")
        previous = history(db)
        copyfile("before-submit.db",db)
        try:
            act(db,five,owner,measure(owner),clean)
        except ValueError as exc:
            rollback = dict(at=monotonic_ns(),rejected=str(exc),instance=owner,
                            result=fingerprint(clean),snapshot=fingerprint(previous[:14]),
                            confirmed=fingerprint(previous))
        else:
            raise RuntimeError("old board admitted a replay")
        finally:
            copyfile("confirmed.db",db)
        check(history(db)==previous,"recovery failed")
        return dict(run=run,anchor=anchor,origin=origin,site=local,replicas=mounts,workers=workers,
                    rollback=rollback,replay_cpu=cpu,runtime=candidate["runtime"],
                    preview=preview,trail=history(db),outputs=outputs,release=False)
    finally:
        for cid in workers:
            docker("rm","-f",cid)
        for v in volumes:
            docker("volume","rm",v)


if __name__=="__main__":
    if sys.argv[1:]==["prepare"]:
        prepare()
    elif sys.argv[1]=="select":
        select(*sys.argv[2:])
    else:
        Path("replacement.json").write_text(json.dumps(run_site(*sys.argv[1:])))
