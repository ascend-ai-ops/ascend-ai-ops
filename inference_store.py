"""One runner-local inference ledger, from host reservation to read-only collection."""
from contextlib import closing, contextmanager
from hashlib import sha256
import os
from pathlib import Path
import re
import sqlite3
import stat
from tempfile import TemporaryDirectory
from time import monotonic_ns

from alarm_review import require, same
from inference_receipt import USAGE_SCHEMA, digest
from lease_ledger import SCOPE
from meter_volume import open_existing
from site_probe import dispatch_inputs

MOUNT = Path("/ordinary-usage")
BOOK = "inference.db"


def namespace(boot):
    ns = Path("/proc/self/ns/mnt").stat()
    return digest([boot, ns.st_dev, ns.st_ino])


def location(path, boot):
    """A bind mount shares directory and file identities, not Linux mount IDs."""
    folder, book = path.parent.lstat(), path.lstat()
    require(stat.S_ISDIR(folder.st_mode) and stat.S_IMODE(folder.st_mode) == 0o700
            and stat.S_ISREG(book.st_mode) and stat.S_IMODE(book.st_mode) == 0o600
            and book.st_nlink == 1 and book.st_dev == folder.st_dev, "unsafe usage file")
    fs = digest([boot, folder.st_dev])
    return dict(filesystem=fs, directory=digest([fs, folder.st_ino]), file=digest([fs, book.st_ino]))


@contextmanager
def reserve(site):
    """Pin an empty inode outside the checkout until the host has received this order."""
    with TemporaryDirectory(dir=os.environ["RUNNER_TEMP"]) as folder:
        path = Path(folder).resolve() / "usage" / BOOK
        path.parent.mkdir(mode=0o700)
        work = Path.cwd().stat().st_dev
        require(path.parent.stat().st_dev == work, "different runner work disk")
        fd = os.open(path, os.O_RDONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "rb") as pinned:
            site["usage_store"] = dict(scope=[*SCOPE, site["run"]], host_namespace=namespace(site["boot"]),
                                       work_filesystem=digest([site["boot"], work]),
                                       location=location(path, site["boot"]), prepared_ns=monotonic_ns())
            yield path.parent.parent, path, pinned


def owner(site, admission_sha256, where):
    return dict(scope=[*SCOPE, site["run"]], revision=site["revision"], boot=site["boot"],
                admission_sha256=admission_sha256, location=where)


def open_writer(path, scope):
    """Never initialize a replacement file if the reserved bind mount is missing."""
    site, admission, _ = dispatch_inputs(os.environ["ORDER_RUN"], os.environ["GITHUB_SHA"])
    store = site["usage_store"]
    mounts = [fields for fields in map(str.split, Path("/proc/self/mountinfo").read_text().splitlines())
              if fields[4] == str(MOUNT)]
    writer = namespace(site["boot"])
    require(path == MOUNT / BOOK and len(mounts) == 1 and "rw" in mounts[0][5].split(",")
            and writer != store["host_namespace"] and scope == store["scope"] == [*SCOPE, site["run"]]
            and store["work_filesystem"] == store["location"]["filesystem"]
            and location(path, site["boot"]) == store["location"]
            and list(path.parent.iterdir()) == [path] and path.stat().st_size == 0,
            "unbound or occupied usage mount")
    binding = owner(site, admission, store["location"])
    db = open_existing(path)
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE origin (binding TEXT NOT NULL)")
            db.execute("INSERT INTO origin VALUES (?)", (digest(binding),))
            db.execute(USAGE_SCHEMA)
        return db, dict(namespace=writer, binding=binding, opened_ns=monotonic_ns())
    except BaseException:
        db.close()
        raise


def read_closed(path, binding):
    """Read a quiescent, single-file DELETE journal database without recovery or sidecar writes."""
    boot = binding["boot"]
    require(location(path, boot) == binding["location"] and list(path.parent.iterdir()) == [path],
            "usage identity changed or journal still present")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as source:
        before = os.fstat(source.fileno())
        content = sha256(source.read()).hexdigest()
        with closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1", uri=True)) as reader:
            reader.execute("PRAGMA trusted_schema=OFF")
            require(reader.execute("PRAGMA quick_check").fetchall() == [("ok",)]
                    and reader.execute("SELECT * FROM origin").fetchall() == [(digest(binding),)],
                    "wrong usage origin or corrupt file")
            rows = reader.execute("SELECT * FROM usage ORDER BY seq").fetchall()
        end = path.lstat()
        require(os.path.samestat(before, end) and before.st_ctime_ns == end.st_ctime_ns
                and location(path, boot) == binding["location"] and list(path.parent.iterdir()) == [path],
                "usage file changed during collection")
    seal = dict(binding_sha256=digest(binding), file_sha256=content, bytes=end.st_size,
                version=digest([end.st_ctime_ns, end.st_mtime_ns]), batches=len(rows),
                values_sha256=digest([binding["scope"], rows]))
    return rows, seal


def receive(path, pinned, site, admission_sha256, order):
    """Called on the runner after order.sh has removed the writer container."""
    started = monotonic_ns()
    boot = sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest()
    where = location(path, boot)
    host = namespace(boot)
    trace = order["inference"]["persistence"]
    require(boot == site["boot"] == order["state_audit"]["machine"]["boot"]
            and host == site["usage_store"]["host_namespace"] != trace["store"]["namespace"]
            and order["commit"] == site["revision"] and order["order"]["run"] == site["run"]
            and order["inference"]["scope"] == site["usage_store"]["scope"]
            and where == site["usage_store"]["location"]
            and os.path.samestat(os.fstat(pinned.fileno()), path.lstat())
            and path.stat().st_dev == Path.cwd().stat().st_dev and "usage_delivery" not in order,
            "unrelated usage file or receipt")
    rows, seal = read_closed(path, owner(site, admission_sha256, where))
    require(same(rows, order["inference"]["bills"]) and same(seal, trace["seal"]),
            "usage changed after writer close")
    return dict(namespace=host, location=where, seal=seal, mode="ro",
                order_sha256=digest(order), started_ns=started, received_ns=monotonic_ns())


def review(site, admission_sha256, order):
    """Reconcile two independent reads with the already reviewed per-token charges."""
    store = site["usage_store"]
    usage = order["inference"]
    trace = usage["persistence"]
    writer, seal = trace["store"], trace["seal"]
    host = order["usage_delivery"]
    where = store["location"]
    binding = owner(site, admission_sha256, where)
    contract = order["order"]["contract"]
    require(binding["scope"] == [contract["tenant"], contract["number"], order["order"]["run"]]
            and binding["revision"] == order["commit"] and binding["boot"] == order["state_audit"]["machine"]["boot"],
            "unrelated usage order")
    require(set(where) == {"filesystem", "directory", "file"}
            and all(re.fullmatch("[0-9a-f]{64}", v) for v in (
                *where.values(), writer["namespace"], host["namespace"], seal["file_sha256"], seal["version"]))
            and where["filesystem"] == store["work_filesystem"] and host["mode"] == "ro"
            and host["namespace"] == store["host_namespace"] != writer["namespace"]
            and same(host["location"], where) and same(writer["binding"], binding)
            and store["scope"] == usage["scope"] == order["dispatch"]["scope"] == binding["scope"],
            "unbound runner, container or ledger")
    require(type(seal["bytes"]) is int and seal["bytes"] > 0 and seal["batches"] == len(usage["bills"])
            and seal["binding_sha256"] == digest(binding) and same(host["seal"], seal)
            and seal["values_sha256"] == trace["readback_sha256"] == digest([usage["scope"], usage["bills"]])
            and host["order_sha256"] == digest({k:v for k,v in order.items() if k != "usage_delivery"}),
            "different order, file or charge values")
    clocks = [store["prepared_ns"], writer["opened_ns"], order["window"][0], order["stop_ns"],
              trace["closed_ns"], trace["readback_ns"], trace["finished_ns"], host["started_ns"], host["received_ns"]]
    require(all(type(t) is int and t > 0 for t in clocks) and all(a < b for a,b in zip(clocks, clocks[1:])),
            "usage collection outside handoff")
    return dict(status="received", batches=seal["batches"], file_sha256=seal["file_sha256"],
                values_sha256=seal["values_sha256"], host_collection_ns=host["received_ns"]-host["started_ns"],
                after_stop_ns=host["received_ns"]-order["stop_ns"], storage="runner_work_filesystem",
                independent_device="unverified", customer_settlement=False)
