"""One non-root TCG launcher. Only /task, init and a static utility enter the ramdisk."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from select import select
import signal
import subprocess
import sys
from time import monotonic_ns

INIT = b"""#!/bin/busybox sh
set -eu
read -r tag op col ctx < /task
echo "TABLE_BOOT $tag"
case "$op$col$ctx" in [0-3][0-3][0-7]) ;; *) exit 1 ;; esac
a=$((100 * ctx + 10 * col + 1))
b=$((a + 2))
c=$((a + 6))
case "$op" in
    0) value=$((a + b + c)) ;;
    1) value=$a ;;
    2) value=$c ;;
    3) value=$((c - a)) ;;
esac
echo "TABLE_RESULT $tag $op $col $ctx $value"
exec /bin/busybox poweroff -n -f
"""


def ramdisk(task, busybox):
    # newc encodes the guest console node without creating any device on the host.
    archive = bytearray()
    entries = [("bin", 0o40755, b""), ("dev", 0o40755, b""), ("dev/console", 0o20600, b""),
               ("bin/busybox", 0o100755, busybox), ("init", 0o100755, INIT),
               ("task", 0o100400, task), ("TRAILER!!!", 0, b"")]
    for ino, (name, mode, data) in enumerate(entries, 1):
        major, minor = (5, 1) if name == "dev/console" else (0, 0)
        fields = (ino, mode, 0, 0, 1, 0, len(data), 0, 0, major, minor, len(name)+1, 0)
        archive.extend(("070701" + "".join(f"{v:08x}" for v in fields) + name).encode() + b"\0")
        archive.extend(bytes(-len(archive) % 4))
        archive.extend(data)
        archive.extend(bytes(-len(archive) % 4))
    return archive + bytes(-len(archive) % 512)


def observe(vm, tag, emit):
    # Never wait for a clean shutdown to preserve a completed serial response.
    seen = 0
    shutdown = []
    while True:
        readable = select([vm.stdout], [], [], 0.1)[0]
        message = vm.stdout.readline() if readable else None
        data = Path("/tmp/serial").read_text(errors="replace")
        lines = [s for s in data.splitlines(keepends=True) if s.startswith("TABLE_") and s.endswith("\n")]
        for raw in lines[seen:]:
            line = raw.rstrip("\r\n")
            if seen == 0 and line == "TABLE_BOOT " + tag:
                emit("boot")
            elif seen == 1 and re.fullmatch(r"TABLE_RESULT " + tag + r" [0-3] [0-3] [0-7] [0-9]{1,4}", line):
                _, _, op, column, context, result = line.split()
                emit("serial", fields=[int(op), int(column), int(context)], result=int(result))
            else:
                raise ValueError("unbound or duplicate serial record")
            seen += 1
        if message == "":
            break
        if message:
            event = json.loads(message)
            if event.get("event") == "SHUTDOWN":
                shutdown.append(event["data"])
    if seen != 2 or len(shutdown) != 1 or shutdown[0].get("guest") is not True \
            or shutdown[0].get("reason") != "guest-shutdown":
        raise ValueError("unconfirmed execution or poweroff")
    emit("shutdown", reason=shutdown[0]["reason"])
    emit("emulator_exit", exit_code=vm.wait())


def main():
    tag, fields, binaries, deadline, boot = json.load(sys.stdin)
    if not (os.getuid() and sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest() == boot
            and re.fullmatch("[a-f0-9]{64}", tag) and len(fields) == 3
            and all(type(n) is int and 0 <= n < limit for n, limit in zip(fields, (4, 4, 8)))):
        raise ValueError("invalid guest input")
    # The launcher is PID 1. An expired lease must also stop the VM if the CLI has disconnected.
    signal.signal(signal.SIGALRM, lambda *_: os._exit(124))
    signal.setitimer(signal.ITIMER_REAL, max(1, deadline-monotonic_ns())/1e9)
    paths = ("/kernel", "/usr/bin/qemu-system-x86_64", "/bin/busybox")
    if [sha256(Path(p).read_bytes()).hexdigest() for p in paths] != binaries:
        raise ValueError("guest image changed")
    task = ("%s %d %d %d\n" % (tag, *fields)).encode()
    initrd = ramdisk(task, Path(paths[2]).read_bytes())
    Path("/tmp/initrd").write_bytes(initrd)

    def emit(kind, **values):
        print(json.dumps(dict(kind=kind, lease=tag, ns=monotonic_ns(), **values)), flush=True)

    # QMP is a private pipe. A serial answer or emulator exit alone is not guest shutdown.
    args = [paths[1], "-no-user-config", "-nodefaults", "-machine", "pc,accel=tcg", "-cpu", "qemu64",
            "-smp", "1", "-m", "256M", "-display", "none", "-nic", "none", "-monitor", "none",
            "-serial", "file:/tmp/serial", "-no-reboot", "-S", "-qmp", "stdio",
            "-kernel", paths[0], "-initrd", "/tmp/initrd", "-append",
            "console=ttyS0,115200 rdinit=/init quiet loglevel=0 panic=-1"]
    if monotonic_ns() >= deadline:
        raise ValueError("expired tool lease")
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as vm:
        if "QMP" not in json.loads(vm.stdout.readline()):
            raise ValueError("no QMP greeting")
        for command in ("qmp_capabilities", "cont"):
            if monotonic_ns() >= deadline:
                raise ValueError("expired boot")
            print(json.dumps({"execute": command}), file=vm.stdin, flush=True)
            while True:
                response = json.loads(vm.stdout.readline())
                if "error" in response:
                    raise ValueError("guest start failed")
                if "return" in response:
                    break
        emit("started", initrd=sha256(initrd).hexdigest(), input_sha256=sha256(task).hexdigest())
        observe(vm, tag, emit)


if __name__ == "__main__":
    main()
