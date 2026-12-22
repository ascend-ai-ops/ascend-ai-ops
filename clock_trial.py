"""Fixed-arrival CPU inference vs concurrent on-policy learning."""
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import torch
from cpu_harness import execute
from cpu_sequence import SequencePolicy, fingerprint, prompts
from clock_review import END, MS, ORDER, PHASE, arrivals, summary
from pressure import (MAX_AGE, TRACES, Pressure, assess, schedule, BUDGET, pause_ns,
                      ORDER as FEEDBACK_ORDER)

clock = time.monotonic_ns


def until(deadline):
    while (left := deadline - clock()) > 0:
        time.sleep(left / 1e9)


def trainer(pipe, bus, order, probe=None):
    torch.set_num_threads(1)
    for arm in order:
        placement = probe.place(arm) if probe else None
        policy = SequencePolicy()
        policy.supervised()
        pipe.send(fingerprint(policy.model))
        start, floor = pipe.recv()
        updates, reads = [], []
        left = BUDGET
        cpu = time.process_time_ns()
        until(start)
        while arm != "solo" and (a := clock()-start) < END:
            batch, behavior = policy.sample()
            result = policy.update(batch, execute(batch), behavior)
            b = clock()-start
            if result[0] != "updated":
                raise RuntimeError(result)
            updates.append([a,b])
            if arm in ("feedback", "protected"):
                with bus.get_lock():
                    count, last, high = bus[:]
                    now = clock()-start
                pause = pause_ns(b-a, left, now) if high else 0
                mode = "hold" if now-last >= MAX_AGE else "limit" if pause else "run"
                if (arm == "protected" and mode == "limit"
                        and len(updates)*END < floor*(now+pause)):
                    mode = "protect"
                reads.append([now, count, mode])
                if mode == "hold":
                    break
                if mode == "limit":
                    until(start + now + pause)
                    left -= pause
            if arm == "guard" and PHASE <= b < 2*PHASE:
                until(start + min(2*PHASE, b + (b-a)))
        until(start+END)
        used = time.process_time_ns()-cpu
        pipe.send(dict(**({"train_mask": placement} if probe else {}), updates=updates, reads=reads, trainer_cpu_ns=used, version=policy.version,
                       trainer_end=fingerprint(policy.model), final_eval=policy.evaluate()))
        pipe.recv()


def trial(pipe, bus, order, timeline, floor=0, probe=None):
    torch.set_num_threads(1)
    policy = SequencePolicy()
    policy.supervised()
    model = policy.model
    base = policy.evaluate()
    checkpoint = base["digest"]
    rows = prompts(True)
    batches = [rows[(i % (32//size))*size:(i % (32//size)+1)*size]
               for i, (_, size) in enumerate(timeline)]
    reference = model.generate(rows, greedy=True)
    expected = [reference[(i % (32//size))*size:(i % (32//size)+1)*size]
                for i, (_, size) in enumerate(timeline)]
    for chunk in batches[:35]:
        model.generate(chunk, greedy=True)
    first = []
    def token_hook(module, args):
        if args[0].shape[1] == 5:
            first.append(clock())
    handle = model.register_forward_pre_hook(token_hook)
    runs = []
    for arm in order:
        if not pipe.poll(60):
            raise TimeoutError("trainer not ready")
        trainer_start = pipe.recv()
        extra = {}
        if probe:
            extra = dict(infer_mask=probe.place(arm), counters=[probe.sample()], batch_cpu=[])
        bus[:] = [0, 0, 0]
        feedback = Pressure()
        published = []
        start = clock()+100*MS
        pipe.send((start, floor))
        records, predictions = [], []
        cpu = time.process_time_ns()
        for (due, _), chunk in zip(timeline, batches):
            until(start+due)
            first.clear()
            begin = clock()
            if probe:
                before = time.process_time_ns()
            output = model.generate(chunk, greedy=True)
            if probe:
                extra["batch_cpu"].append(time.process_time_ns()-before)
            finish = clock()
            if probe:
                extra["counters"].append(probe.sample())
            backlog = max(0, records[-1][2] - due) if records else 0
            high = feedback.observe(backlog)
            with bus.get_lock():
                sent = clock()-start
                bus[:] = [len(published)+1, sent, int(high)]
            published.append(sent)
            token, = first
            records.append([begin-start, token-start, finish-start])
            predictions.append(output)
        infer_cpu = time.process_time_ns()-cpu
        if not pipe.poll(30):
            raise TimeoutError("trainer did not drain")
        train = pipe.recv()
        mismatches = sum(not torch.equal(a, b) for a,b in zip(predictions, expected))
        runs.append(dict(arm=arm, checkpoint=checkpoint, changed=fingerprint(model)!=checkpoint,
                         trainer_start=trainer_start, batches=records, published=published, infer_cpu_ns=infer_cpu,
                         mismatches=mismatches, matches=base["exact_matches"], **train, **extra))
        pipe.send(True)
        print(arm, train["version"], mismatches, flush=True)
    if probe:
        probe.place("mixed")
    handle.remove()
    return dict(commit=os.getenv("GITHUB_SHA", "local"), torch=torch.__version__, runs=runs,
                auto_promote=False)


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    bus = ctx.Array("q", 3)
    dynamic = os.getenv("PRESSURE") == "1"
    order = FEEDBACK_ORDER * len(TRACES) if dynamic else ORDER
    proc = ctx.Process(target=trainer, args=(child, bus, order))
    proc.start()
    child.close()
    try:
        if dynamic:
            report = dict(commit=os.environ.get("GITHUB_SHA", "local"), torch=torch.__version__,
                          controller="backlog-v2", auto_promote=False, traces={name: trial(parent, bus, FEEDBACK_ORDER, schedule(name))["runs"]
                                                      for name in TRACES})
        else:
            report = trial(parent, bus, ORDER, arrivals())
        proc.join(15)
        assert proc.exitcode == 0
        Path("clock.json").write_text(json.dumps(report))
        print("CLOCK_SUMMARY", json.dumps(assess(report) if dynamic else summary(report)))
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
