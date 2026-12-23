"""Loopback byte transfer with an explicit single-server egress queue."""
from collections import deque
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
import socket
import struct
from time import monotonic_ns as clock, sleep

CHUNK = 16384
SERVICE_NS = 36_000_000
HEADER = struct.Struct("!cI")


def receive(listener, path, phase):
    connection, _ = listener.accept()
    connection.settimeout(8)
    with connection, connection.makefile("rb") as stream, (path.open('xb') if path else nullcontext()) as output:
        while True:
            kind, size = HEADER.unpack(stream.read(HEADER.size))
            if size > CHUNK:
                raise ValueError("frame too large")
            raw = stream.read(size)
            if len(raw)!=size:
                raise ValueError("short frame")
            if kind == b"D":
                output.write(raw)
            elif kind == b"A" and raw == phase.encode():
                pass
            elif kind == b"E" and not size:
                if output:
                    output.flush()
                    os.fsync(output.fileno())
                connection.sendall(b"K")
                return
            else:
                raise ValueError("unknown frame")
            connection.sendall(b"K")


def block_size(mode, service_ns):
    """Largest power-of-two quantum reserving 150ms for processing and jitter."""
    if type(service_ns) is not int or not 0<=service_ns<=400_000_000:
        raise ValueError("service estimate")
    if mode in ("fifo","priority"):
        return CHUNK
    if mode!="bounded":
        raise ValueError("unknown policy")
    size = CHUNK
    while size*service_ns > CHUNK*100_000_000:
        size //= 2
    return size


def transfer(data, path, phase, mode, notify, service_ns=SERVICE_NS, proportional=False, estimate=None):
    if not 0<=service_ns<=400_000_000:
        raise ValueError("invalid emulated rate")
    size = block_size(mode,service_ns if estimate is None else estimate)
    if mode=="bounded" and not proportional:
        raise ValueError("byte pacing required")
    blocks = deque((b"D",data[j:j+size]) for j in range(0,len(data),size))
    alarm = (b"A",phase.encode())
    packets = []
    if not blocks:
        blocks.append(alarm)
    with socket.create_server(("127.0.0.1",0)) as listener, ThreadPoolExecutor(1) as readers:
        listener.settimeout(8)
        receiver = readers.submit(receive,listener,path if data else None,phase)
        with socket.create_connection(listener.getsockname(),timeout=8) as channel:
            while blocks:
                kind, raw = blocks.popleft()
                start = clock()
                # The protected pair arrives just as the first data packet
                # starts service. Only the order of waiting packets may change.
                if not packets:
                    arrival = clock()
                    if kind == b"D":
                        (blocks.appendleft if mode!="fifo" else blocks.append)(alarm)
                if kind == b"D":
                    delay = (len(raw)*service_ns+CHUNK-1)//CHUNK if proportional else service_ns
                    sleep(delay/1e9)
                channel.sendall(HEADER.pack(kind,len(raw))+raw)
                if channel.recv(1)!=b"K":
                    raise IOError("no packet acknowledgement")
                packets.append([kind.decode(),len(raw),start,clock()])
                if kind == b"A":
                    response = notify(phase)
            channel.sendall(HEADER.pack(b"E",0))
            if channel.recv(1)!=b"K":
                raise IOError("no persistence receipt")
        receiver.result()
    recovered = path.read_bytes() if data else b''
    if data != recovered:
        raise ValueError("readback mismatch")
    return dict(bytes=len(data), digest=sha256(recovered).hexdigest(), packets=packets,
                arrival=arrival, response=response, complete=clock())
