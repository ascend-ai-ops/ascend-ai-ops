"""HTTP-only consumer. Parse one bounded batch before touching the training runtime."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
from time import monotonic_ns

from recovery_node import consume


def retrieve(address,ticket,files,race=False,verify=consume):
    total = sum(size for size,_ in files)
    if len(files)!=3 or not all(type(size)==int and 0<size<=8*1024*1024 for size,_ in files):
        raise ValueError("unbounded request")
    split = Barrier(2) if race else None

    def request(_):
        if split:
            split.wait(timeout=5)
        return exchange(address,"fetch",dict(ticket=ticket),total)
    if race:
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(request,range(2)))
    else:
        results = [request(0)]
    ret = dict(calls=[r for r,_ in results],verify_ns=0,compute_ns=0,answer=None)
    replies = [body for response,body in results if response["status"]==200]
    if not replies:
        return ret
    body, = replies
    start = monotonic_ns()
    if len(body)!=total:
        raise ValueError("short delivery")
    with TemporaryDirectory() as folder:
        dest = Path(folder)
        cursor = 0
        for step,(size,digest) in enumerate(files,1):
            payload = body[cursor:cursor+size]
            if sha256(payload).hexdigest()!=digest:
                raise ValueError("foreign checkpoint")
            (dest/f"{step}.pt").write_bytes(payload)
            cursor += size
        begin = monotonic_ns()
        ret["verify_ns"] = begin-start
        ret["answer"] = verify(dest,dict(anchor=ticket["scope"],challenge=ticket["challenge"],files=files))
        ret["compute_ns"] = monotonic_ns()-begin
    return ret


def exchange(address,path,request,limit):
    conn = HTTPConnection(*address,timeout=10)
    try:
        begin = monotonic_ns()
        conn.request("POST","/"+path,json.dumps(request))
        response = conn.getresponse()
        body = response.read(limit+1)
        elapsed = monotonic_ns()-begin
        if len(body)>limit or int(response.getheader("Content-Length"))!=len(body) or (response.status!=200 and body):
            raise ValueError("unexpected response")
        return dict(status=response.status,received=len(body),elapsed_ns=elapsed),body
    finally:
        conn.close()


if __name__=="__main__":
    data = json.load(sys.stdin)
    address = ("127.0.0.1",8139)
    if sys.argv[1]=="fetch":
        print(json.dumps(retrieve(address,**data)))
    elif sys.argv[1]=="finish":
        print(json.dumps(exchange(address,"finish",data,0)[0]))
