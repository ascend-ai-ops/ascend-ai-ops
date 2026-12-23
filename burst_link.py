"""Byte-indexed link simulator. The sender sees completed ACKs only."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from hashlib import sha256
import os
from queue import Queue
import socket
from time import monotonic_ns as clock, sleep

from shared_link import HEADER, CHUNK

MODES = ("small","feedback","capped","separate")


class Sender:
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError("unknown sender")
        self.mode = mode
        self.fast = 0

    def length(self, position, remaining):
        cap = 8192 if self.mode=="capped" else CHUNK
        size = cap if self.mode!="small" and self.fast>=2 else 4096
        return min(size, CHUNK-position%CHUNK, remaining)

    def ack(self, size, elapsed):
        if size<=0 or elapsed<=0:
            raise ValueError("invalid ACK")
        self.fast = self.fast+1 if elapsed*CHUNK <= 100_000_000*size else 0


def sink(listener, file, scenario, tags, alarm_ns):
    """One connection per lane. Only the receiver has the service curve."""
    edge,fast,slow = scenario
    conn,_ = listener.accept()
    conn.settimeout(8)
    count = pos = 0
    observed = []
    with conn, conn.makefile("rb") as reader, (file.open("xb") if file else nullcontext()) as output:
        while True:
            kind,n = HEADER.unpack(reader.read(HEADER.size))
            if n>CHUNK:
                raise ValueError("oversize")
            packet = reader.read(n)
            if len(packet)!=n:
                raise ValueError("truncated")
            begin = clock()
            if kind==b"D" and output and n:
                rate = slow if edge<=pos<edge+32768 else fast
                sleep(((rate*n+CHUNK-1)//CHUNK)/1e9)
                output.write(packet)
                pos += n
            elif kind==b"A" and count<len(tags) and packet==tags[count].encode():
                count += 1
                sleep(alarm_ns/1e9)
            elif kind==b"E" and not n and count==len(tags):
                if output:
                    output.flush()
                    os.fsync(output.fileno())
                conn.sendall(b"K")
                return observed
            else:
                raise ValueError("unknown, missing or duplicated packet")
            observed.append([kind.decode(),n,begin,clock()])
            conn.sendall(b"K")


def send(conn, kind, payload):
    conn.sendall(HEADER.pack(kind,len(payload))+payload)
    if conn.recv(1)!=b"K":
        raise IOError("missing ACK")


def transfer(data, path, phase, mode, notify, scenario, offsets=(10,40,120,420), alarm_ns=2_000_000):
    """Inject a control request near startup and four during the slow interval."""
    if type(alarm_ns) is not int or not 2_000_000<=alarm_ns<=50_000_000:
        raise ValueError("alarm service rate")
    sender = Sender(mode)
    separate = mode=="separate" and bool(data)
    if data and len(data)<scenario[0]+32768:
        raise ValueError("file too small to cover slowdown")
    tags = [f"{phase}-{j}" for j in range(5 if data else 1)]
    packets, alarms = [], []
    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(3))

        def open_lane(file, ids):
            listener = stack.enter_context(socket.create_server(("127.0.0.1",0)))
            listener.settimeout(8)
            future = pool.submit(sink,listener,file,scenario,ids,alarm_ns)
            channel = stack.enter_context(socket.create_connection(listener.getsockname(),timeout=8))
            return channel, future

        main, received = open_lane(path if data else None, [] if separate else tags)
        control, other = open_lane(None,tags) if separate else (main,None)
        pending = deque()
        releases = Queue()

        def deliver(due, start):
            ident = tags[len(alarms)]
            send(control,b"A",ident.encode())
            end = clock()
            reply = notify(ident)
            alarms.append([due,start,end,reply])

        def dispatch():
            for _ in tags:
                due = releases.get(timeout=8)
                while (wait := due-clock())>0:
                    sleep(wait/1e9)
                deliver(due,clock())

        def schedule(due):
            if separate:
                releases.put(due)
            else:
                pending.append(due)

        fanout = pool.submit(dispatch) if separate else None
        arrival = clock()
        schedule(arrival+(3_000_000 if data else 0))
        pos = 0
        while pos<len(data) or pending:
            start = clock()
            if pending and pending[0]<=start:
                deliver(pending.popleft(),start)
                continue
            if pos==len(data):
                sleep((pending[0]-start)/1e9)
                continue
            n = sender.length(pos,len(data)-pos)
            if pos==scenario[0]:
                for ms in offsets:
                    schedule(start+ms*1_000_000)
            send(main,b"D",data[pos:pos+n])
            end = clock()
            packets.append(["D",n,start,end])
            sender.ack(n,end-start)
            pos += n
        send(main,b"E",b"")
        if separate:
            fanout.result()
            send(control,b"E",b"")
        rx = received.result()
        aux = other.result() if other else []
    recovered = path.read_bytes() if data else b""
    if recovered!=data:
        raise ValueError("replica mismatch")
    return dict(bytes=len(data),digest=sha256(recovered).hexdigest(),arrival=arrival,complete=clock(),
                packets=packets,alarms=alarms,received=rx,aux=aux)
