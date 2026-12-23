"""Version challenge on a disposable copy of a real CPU order. No release or billing endpoint."""
from hashlib import sha256
import json
from pathlib import Path

from recovery_site import inputs
from volume_trial import check, docker, wait_for


def exercise(control,reader):
    reads,submissions = [],[]
    def fetch(ticket,race=False):
        response = reader("fetch",dict(ticket=ticket,race=race))
        reads.append(response)
        return response["answer"]
    def submit(ticket,answer):
        submissions.append(reader("finish",dict(ticket=ticket,answer=answer)))

    control("save","old")
    one = control("issue")
    fetch(dict(one,scope="foreign"))
    control("same")
    fetch(one)
    two = control("issue")
    control("save","current")
    control("load","old")
    fetch(two)
    control("load","current")
    control("revoke")
    fetch(two)
    control("different")
    damaged = control("issue")
    fetch(damaged)
    control("restore")
    three = control("issue")
    control("different")
    control("restore")
    fetch(three)
    four = control("issue")
    late = fetch(four)
    control("revoke")
    submit(four,late)
    five = control("issue")
    old = fetch(five)
    control("media_fault")
    submit(five,old)
    submit(five,old)
    control("restore")
    submit(five,old)
    six = control("issue")
    submit(six,old)
    final = fetch(six,True)
    submit(six,old)
    submit(six,final)
    submit(six,final)
    return dict(reads=reads,submissions=submissions,trail=control("audit"),release=False)


def main():
    run,anchor,files,ref = inputs()
    root = Path("synthetic-replica").resolve()
    path = Path("version-config.json").resolve()
    blob = b"".join((root/f"{i}.pt").read_bytes() for i in (1,2,3))
    path.write_text(json.dumps(dict(scope=anchor,files=files,proofs=ref,size=len(blob),digest=sha256(blob).hexdigest())))
    common = ["--read-only","--cap-drop","ALL","--security-opt","no-new-privileges",
              "--user","65534:65534","--tmpfs","/tmp:rw,noexec,nosuid,size=96m,mode=1777",
              "--cpus","2","--memory","4g"]
    nodes = []
    try:
        host = docker("run","-d",*common,"--network","none","-v",str(root)+":/source:ro",
                      "-v",str(path)+":/manifest:ro","usage-lab","python","-B","version_store.py","serve")
        nodes.append(host)
        wait_for(host,"ready",20)
        client = docker("run","-d",*common,"--network","container:"+host,"usage-lab","sleep","300")
        nodes.append(client)
        def control(*args):
            return json.loads(docker("exec",host,"python","-B","version_store.py",*args))
        def reader(op,body):
            if op=="fetch":
                body.update(files=files)
            return json.loads(docker("exec","-i",client,"python","-B","version_reader.py",op,
                                     stdin=json.dumps(body),timeout=90))
        links = []
        for node in nodes:
            row, = json.loads(docker("inspect",node))
            links.append(dict(id=row["Id"],network=row["HostConfig"]["NetworkMode"],
                              mounts=sorted([m["Destination"],m["RW"]] for m in row["Mounts"]
                                            if m["Type"]!="tmpfs"),
                              readonly=row["HostConfig"]["ReadonlyRootfs"]))
        check(links[1]["mounts"]==[] and links[0]["network"]=="none","unexpected mounts or network")
        report = exercise(control,reader)
        report.update(run=run,anchor=anchor,links=links)
        Path("version-check.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    finally:
        for cid in reversed(nodes):
            docker("rm","-f",cid)
        path.unlink(missing_ok=True)


if __name__=="__main__":
    main()
