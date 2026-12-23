"""Bound pending work on a serial Ray actor, leaving backlog in the driver."""
from collections import deque

LIMIT = 4


class Queue:
    def __init__(self, size, bounded, clock, ready, online, shared, merge=None, prioritize=True):
        self.bounded = bounded
        self.merge = merge
        self.prioritize = prioritize
        self.clock, self.ready = clock, ready
        self.online, self.shared = online, shared
        self.admissions = []
        self.work = [None]*size
        self.ordinary, self.urgent, self.pending = deque(), deque(), deque()

    def send(self, i, fn):
        self.work[i] = (self.clock(), fn(i))

    def admit(self, i, extra):
        if not self.bounded or extra:
            self.send(i, self.shared if extra else self.online)
            if self.bounded:
                self.admissions.append(self.work[i][0])
            return
        self.admissions.append(self.clock())
        (self.urgent if self.prioritize and i % 16 == 0 else self.ordinary).append(i)
        self.pump()

    def waiting(self):
        return bool(self.ordinary or self.urgent)

    def pump(self):
        while self.waiting():
            if len(self.pending) == LIMIT:
                if not self.ready(self.pending[0]):
                    break
                self.pending.popleft()
            i = (self.urgent or self.ordinary).popleft()
            if self.merge and i % 16 and self.ordinary and self.ordinary[0] % 16:
                j = self.ordinary.popleft()
                sent = self.clock()
                left,right = self.merge(i,j)
                self.work[i], self.work[j] = (sent,left), (sent,right)
            else:
                self.send(i, self.online)
            self.pending.append(self.work[i][1])
