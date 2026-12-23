"""Exercise independent rollbacks in an offline dispatcher. Never switch a running tenant."""
from copy import deepcopy
from itertools import count, permutations

from factor_methods import search,score
from factor_protocol import flags,SHAPES
from slot_protocol import sha
from slot_queue import Queue
from slot_review import need

LAYERS = ("goal","method","execution")


def probe(rule):
    """Run the real queue with a simulated busy worker, then release all completions."""
    traces = {}
    for shape,(arm,mode) in zip(SHAPES,rule):
        options = flags(mode)
        sent = []
        done = set()
        def submit(i):
            sent.append([i])
            return i
        def merge(i,j):
            sent.append([i,j])
            return i,j
        queue = Queue(48,options["bounded"],count(1).__next__,done.__contains__,
                      submit,submit,merge if options["merge"] else None,options["prioritize"])
        for i in range(48):
            queue.admit(i,False)
        done.update(range(48))
        queue.pump()
        need([i for _,i in queue.work]==list(range(48)),"lost batch")
        traces[shape] = dict(arm=arm,mode=mode,calls=len(sent),dispatch=sha(sent))
    return traces


class Shadow:
    def __init__(self,plan,goal,method):
        self.scope = sha(plan)
        self.before = dict(goal=goal,method=method,execution=deepcopy(plan["reference"]))
        self.active = deepcopy(self.before)
        self.pending = {}
        self.history = []

    def stage(self,key,variant):
        need(key in LAYERS and key not in self.pending,"already staged")
        self.active[key] = deepcopy(variant)
        token = dict(scope=self.scope,generation=len(self.history),layer=key,
                     previous=deepcopy(self.before[key]),current=deepcopy(variant))
        self.pending[key] = sha(token)
        self.history.append(dict(stage=sha(token)))
        return token

    def restore(self,token):
        key = token["layer"]
        need(key in self.pending and self.pending[key]==sha(token)
             and self.active[key]==token["current"],"stale or foreign restore")
        previous_state = deepcopy(self.active)
        self.active[key] = deepcopy(token["previous"])
        del self.pending[key]
        need(all(self.active[k]==previous_state[k] for k in LAYERS if k!=key),"cross-layer change")
        self.history.append(dict(restore=sha(token),state=sha(self.active)))


def drill(training,plan):
    """Exercise the actual scoring, selection and queue paths in all six restore orders."""
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def proposed(goal,method):
        decision = search(training,goal,method)
        need(decision==plan["selections"][goal][method],"unreproducible method")
        return decision

    def evaluate(state):
        goal,method,rule = (state[key] for key in LAYERS)
        selection = proposed(goal,method)
        return dict(selection=sha(selection),loss=sha(score(training,rule,goal)),
                    traffic=probe(rule))

    outcomes = []
    for prior,next_method in (("mean","worst_regret"),("worst_regret","observed")):
        variant = proposed("occupancy",next_method)["rule"]
        for order in permutations(LAYERS):
            shadow = Shadow(plan,"delivery",prior)
            original = evaluate(shadow.active)
            tokens = {key:shadow.stage(key,value) for key,value in
                      zip(LAYERS,("occupancy",next_method,variant))}
            staged = evaluate(shadow.active)
            for key in order:
                shadow.restore(tokens[key])
                check = evaluate(shadow.active)
                if "execution" not in shadow.pending:
                    need(check["traffic"]==original["traffic"],"dispatch drift")
                else:
                    need(check["traffic"]==staged["traffic"],"unrequested dispatch rollback")
            need(not shadow.pending and shadow.active==shadow.before and check==original,"restore incomplete")
            outcomes.append(dict(order=order,method=next_method,journal=sha(shadow.history),
                                 before=original,staged=staged,after=check))
    return dict(replays=len(outcomes),journal=sha(outcomes),release=False)
