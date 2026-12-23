"""Two independent controller processes. Interrupt the primary after commit, before replying."""
import multiprocessing as mp
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from cut_review import fingerprint
from durable_budget import boot
from alarm_review import require,same
from recovery_fence import history
import sharing_authority as store


def controller(conn,path,run,name,expected,denied):
    # Recompute the proof before accepting traffic. Only the review event delivers it.
    proof = store.receipt(run)
    conn.send(os.getpid())
    with conn:
        while True:
            op,*args = conn.recv()
            if op=="quit":
                return
            if op=="claim":
                lease = store.claim(path,run,name,args[0])
                gate = store.restore_gate(path,run,lease,expected,denied)
                conn.send(lease)
            elif op=="frame":
                d,now = args
                if same(d.get("values"),denied):
                    store.begin(path,run)
                    response = store.finish(path,run,proof)
                    if name=="primary" and response=="recorded":
                        os._exit(75)
                state = store.inspect(path,run)
                store.check(state,lease)
                gate.blocked = state["phase"]!="screening"
                decision = gate.observe(d,now)
                if decision["action"]=="open":
                    ticket = store.issue(path,run,lease)
                    require(ticket["sequence"]==gate.epoch,"reader generation mismatch")
                conn.send(decision)
            elif op=="accept":
                store.accept(path,run,ticket)
                conn.send("accepted")
            elif op=="retire":
                store.retire(path,run,lease,args[0])
                conn.send("retired")
            else:
                raise ValueError(op)


class Pair:
    def __init__(self,root,run):
        self.path = Path(root)/"authority.db"
        self.run = run
        self.workers = {}
        self.sources = []
        self.transition = None

    def connect(self,expected,denied):
        store.create(self.path,self.run)
        ctx = mp.get_context("spawn")
        for name in ("primary","backup"):
            parent,child = ctx.Pipe()
            proc = ctx.Process(target=controller,args=(child,self.path,self.run,name,expected,denied))
            proc.start()
            child.close()
            self.workers[name] = (proc,parent)
            require(parent.poll(40) and parent.recv()==proc.pid,"controller startup")
        self.current = "primary"
        self.lease = self.call("claim",0)
        return self

    def call(self,*request):
        _,pipe = self.workers[self.current]
        pipe.send(request)
        require(pipe.poll(15),"controller timeout")
        return pipe.recv()

    def observe(self,d,now):
        try:
            decision = self.call("frame",d,now)
        except EOFError:
            proc,_ = self.workers[self.current]
            proc.join(4)
            require(self.current=="primary" and proc.exitcode==75,"unexpected controller loss")
            state = store.inspect(self.path,self.run)
            require(state["phase"]=="veto","unconfirmed veto")
            self.current = "backup"
            self.lease = self.call("claim",self.lease["generation"])
            self.transition = dict(index=len(self.sources),exit=proc.exitcode,reader=state["reader"],
                                   phase=state["phase"],generation=self.lease["generation"])
            # The backup sees a loss of telemetry first. It must drain from durable state
            # without relying on replay of the review message.
            decision = self.call("frame",{"up":0},now)
        self.sources.append(self.current)
        self.epoch = decision["epoch"]
        return decision

    def accept(self):
        require(self.call("accept")=="accepted","reader was retired")

    def retire(self,receipt):
        require(receipt["response"]=="drained" and self.call("retire",receipt["epoch"])=="retired",
                "reader not drained")

    def report(self):
        return dict(host=fingerprint(boot()),pids={k:v[0].pid for k,v in self.workers.items()},transition=self.transition,
                    sources=self.sources,trail=history(self.path),final=store.inspect(self.path,self.run))

    def close(self):
        for proc,pipe in self.workers.values():
            if proc.is_alive():
                try:
                    pipe.send(("quit",))
                except (BrokenPipeError,EOFError):
                    pass
            pipe.close()
            proc.join(5)
            if proc.is_alive():
                proc.terminate()
                proc.join()


if __name__=="__main__":
    from sharing_watch import live
    with TemporaryDirectory() as root:
        pair = Pair(root,os.environ["RUN_KEY"])
        try:
            live(pair)
        finally:
            pair.close()
