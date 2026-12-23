"""One synthetic tenant's immutable batch. Only a complete batch is visible to billing."""
from contextlib import closing
from time import monotonic_ns as now, sleep

from alarm_journal import connect


def expected(run):
    return [("red","batch-2",run,i,i+1) for i in range(32)]


def install(path,run):
    with closing(connect(path)) as db,db:
        db.executescript("""
            CREATE TABLE contract(tenant TEXT,job TEXT,run TEXT,closed INTEGER,
                                  PRIMARY KEY(tenant,job,run));
            CREATE TABLE staging(tenant TEXT,job TEXT,run TEXT,seq INTEGER,units INTEGER,
                                 PRIMARY KEY(tenant,job,run,seq));
            CREATE VIEW usage AS SELECT s.* FROM staging s
                JOIN contract c USING(tenant,job,run) WHERE c.closed=1;
        """)
        db.execute("INSERT INTO contract VALUES('red','batch-2',?,0)",(run,))


def stage(path,run,index,*,opened=None,delay=0,binding=None):
    """Resume from a verified prefix. A retry cannot change units, order or owner."""
    rows = expected(run)
    if type(index) is not int or not 0<=index<8:
        raise ValueError("unknown slice")
    with closing(connect(path)) as db,db:
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        managed = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='authority'").fetchone()
        if managed or binding is not None:
            from meter_volume import Binding,Fenced
            if not managed or not isinstance(binding,Binding):
                raise Fenced("missing batch authority")
            binding.guard(db)
        key = rows[0][:3]
        state = db.execute("SELECT * FROM contract").fetchall()
        actual = db.execute("SELECT * FROM staging ORDER BY seq").fetchall()
        size = len(actual)
        if size>32 or size%4 or actual!=rows[:size] or state!=[(*key,int(size==32))]:
            raise ValueError("changed batch or contract")
        if 4*index<size:
            return None
        if 4*index!=size:
            raise ValueError("noncontiguous batch")
        db.executemany("INSERT INTO staging VALUES(?,?,?,?,?)",rows[size:size+4])
        start = now()
        if opened is not None:
            opened.set()
        if delay:
            sleep(delay)
        if index==7:
            if db.execute("SELECT * FROM staging ORDER BY seq").fetchall()!=rows:
                raise ValueError("incomplete batch")
            db.execute("UPDATE contract SET closed=1")
        ending = now()
        if binding is not None:
            import os
            db.execute("INSERT INTO stage_history VALUES(?,?,?,?,?)",
                       (index,binding.epoch,os.getpid(),start,ending))
    return dict(index=index,start=start,ending=ending,committed=now())


def visible(path):
    with closing(connect(path)) as db:
        return db.execute("SELECT * FROM usage ORDER BY seq").fetchall()


def write_batch(path,run,opened,reply):
    chunks = []
    for i in range(8):
        record = stage(path,run,i,opened=opened if i==0 else None,delay=.0375)
        if not record:
            raise RuntimeError("unexpected existing order")
        record["visible"] = len(visible(path))
        chunks.append(record)
        if i==0:
            # Let the pending receipt and its replacement finish. Bound the concession.
            resumed = reply.wait(.150)
            until = now()
        elif i<7:
            sleep(.005)
    return dict(start=chunks[0]["start"],ending=chunks[-1]["ending"],
                committed=chunks[-1]["committed"],chunks=chunks,resumed=resumed,until=until,
                replay=int(stage(path,run,7) is not None))
