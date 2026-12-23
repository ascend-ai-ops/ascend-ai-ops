"""Isolated CPU experiment. One unrelated tenant posts usage while the alarm reply is pending."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import os
from pathlib import Path
import sqlite3
from threading import Event, get_native_id
from time import monotonic_ns as now, sleep, thread_time_ns

from alarm_journal import connect


def model_sample():
    # Linux schedstat columns are on-CPU time, runnable wait and switches.
    start = now()
    stats = Path("/proc/thread-self/schedstat")
    sched = list(map(int,stats.read_text().split())) if stats.exists() else None
    return dict(start=start,tid=get_native_id(),cpu=thread_time_ns(),sched=sched,end=now())


def begin_finish(db,key):
    """Record actual contention in the dispatcher's transaction, including a zero-wait attempt."""
    db.execute("PRAGMA busy_timeout=0")
    attempt,busy = now(),None
    try:
        db.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError as error:
        if error.sqlite_errorcode!=sqlite3.SQLITE_BUSY:
            raise
        busy = now()
        db.execute("PRAGMA busy_timeout=2000")
        db.execute("BEGIN IMMEDIATE")
    locked = now()
    db.execute("INSERT INTO finish_clock VALUES(?,?,?,?,?)",(key,os.getpid(),attempt,busy,locked))


class Meter:
    def __init__(self,layout,path,scope):
        if layout not in ("shared","separate","sliced"):
            raise ValueError("unknown meter layout")
        self.path = Path(path)
        self.meter = self.path if layout!="separate" else self.path.with_name("usage.db")
        if layout=="separate":
            self.meter.touch(exist_ok=False)
        self.scope = scope
        with closing(connect(self.path)) as db,db:
            if os.environ.get("METER_WAIT"):
                db.execute("CREATE TABLE wait_clock(mode,nonce,op,at,attempt,locked,retries)")
            db.execute("CREATE TABLE finish_clock(nonce TEXT PRIMARY KEY,pid,attempt,busy,locked)")
        self.reply = Event()
        if layout=="sliced":
            from meter_batch import install
            install(self.meter,scope[2])
        else:
            with closing(connect(self.meter)) as db,db:
                db.execute("""CREATE TABLE usage(tenant TEXT,job TEXT,run TEXT,seq INTEGER,units INTEGER,
                              PRIMARY KEY(tenant,job,run,seq))""")
        self.recovery = None
        if os.environ.get("METER_RECOVERY"):
            from meter_takeover import Recovery
            self.recovery = Recovery(self.meter,scope[2],os.environ["METER_RECOVERY"])
        self.pool = ThreadPoolExecutor(1)
        self.ready = Event()
        self.data = dict(layout=layout,scope=scope,pid=str(os.getpid()),
                         files=[self.identity(target) for target in (self.path,self.meter)])

    @staticmethod
    def identity(target):
        stat = target.stat()
        return [stat.st_dev,stat.st_ino]

    def hold(self):
        rows = [("red","batch-2",self.scope[2],i,i+1) for i in range(32)]
        with closing(connect(self.meter)) as db,db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            db.executemany("INSERT INTO usage VALUES(?,?,?,?,?)",rows)
            start = now()
            self.ready.set()
            # Fixed synthetic delay while holding the other tenant's transaction.
            sleep(.300)
            ending = now()
        committed = now()
        with closing(connect(self.meter)) as db,db:
            replay = db.execute("INSERT OR IGNORE INTO usage VALUES(?,?,?,?,?)",rows[-1]).rowcount
        return dict(start=start,ending=ending,committed=committed,replay=replay)

    def overlap(self,nonce,before,after):
        if hasattr(self,"writer"):
            raise RuntimeError("multiple competing writes")
        self.data.update(nonce=nonce,before=before,after=after)
        if self.recovery:
            self.writer = self.pool.submit(self.recovery.execute,self.ready,self.reply)
        elif self.data["layout"]=="sliced":
            from meter_batch import write_batch
            self.writer = self.pool.submit(write_batch,self.meter,self.scope[2],self.ready,self.reply)
        else:
            self.writer = self.pool.submit(self.hold)
        if not self.ready.wait(3):
            raise TimeoutError("missing usage transaction")
        self.data["ready"] = now()

    def replied(self):
        if self.data["layout"]=="sliced":
            self.data["ack"] = now()
            self.reply.set()

    def collect(self):
        self.data["writer"] = self.writer.result(timeout=5)
        self.pool.shutdown()
        with closing(connect(self.path)) as db:
            if os.environ.get("METER_WAIT"):
                self.data["waits"] = db.execute("SELECT * FROM wait_clock ORDER BY rowid").fetchall()
            self.data["finish"] = db.execute("SELECT * FROM finish_clock").fetchall()
        with closing(connect(self.meter)) as db:
            self.data["rows"] = db.execute("SELECT * FROM usage ORDER BY seq").fetchall()
        return self.data
