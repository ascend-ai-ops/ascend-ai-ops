"""Local experiment injector and client. Fault selection is a process argument only."""
from http.client import HTTPConnection, RemoteDisconnected
import json
from pathlib import Path
import signal
import sys

from meter_service import canonical, server, snapshot
from meter_volume import claim, provision


def reply(value):
    print(canonical(value),flush=True)


def serve(path,volume,previous,anchor,mode,run,host,port):
    if previous==0:
        provision(path,volume)
    grant = claim(path,volume,previous,anchor)
    with server(grant,host,port) as srv:
        reply(dict(point="started",binding=grant.ready(),main=snapshot(grant,run),
                   probe=snapshot(grant,run+"-probe"),port=srv.server_port))

        def stop(event,message):
            reply(dict(point=event,event=message["event"],epoch=grant.epoch))
            while True:
                signal.pause()

        def before(message,status):
            if mode=="before" and status=="conflict":
                stop("conflict-in-tx",message)

        def after(message,status):
            if mode=="after" and status=="conflict":
                stop("conflict-committed",message)
            if mode=="live" and status=="inserted":
                if srv.inserts==3:
                    reply(dict(point="anchor",head=grant.ready()["head"]))
                if srv.inserts==4:
                    stop("credit-committed",message)

        srv.before_commit = before
        srv.after_commit = after
        srv.serve_forever()


def send(address,path,message=None):
    conn = HTTPConnection(address,timeout=25)
    try:
        conn.request("POST" if message else "GET",path,canonical(message).encode() if message else None)
        response = conn.getresponse()
        return [response.status,json.loads(response.read())]
    except (RemoteDisconnected,ConnectionResetError):
        return [0,None]
    finally:
        conn.close()


if __name__=="__main__":
    if sys.argv[1]=="client":
        for call in json.load(sys.stdin):
            reply(send(*call))
    elif sys.argv[1]=="serve":
        serve(**json.load(sys.stdin))
    else:
        raise SystemExit("unknown lab mode")
