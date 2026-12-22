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

clock = time.monotonic_ns


def until(deadline):
    while (left := deadline - clock()) > 0:
        time.sleep(left / 1e9)


def trainer(pipe):
    torch.set_num_threads(1)
    for arm in ORDER:
        policy = SequencePolicy()
        policy.supervised()
        pipe.send(fingerprint(policy.model))
        start = pipe.recv()
        updates = []
        cpu = time.process_time_ns()
        until(start)
        while arm != "solo" and (a := clock()-start) < END:
            batch, behavior = policy.sample()
            result = policy.update(batch, execute(batch), behavior)
            b = clock()-start
            if result[0] != "updated":
                raise RuntimeError(result)
            updates.append([a,b])
            if arm == "guard" and PHASE <= b < 2*PHASE:
                until(start + min(2*PHASE, b + (b-a)))
        until(start+END)
        used = time.process_time_ns()-cpu
        pipe.send(dict(updates=updates, trainer_cpu_ns=used, version=policy.version,
                       trainer_end=fingerprint(policy.model), final_eval=policy.evaluate()))
        pipe.recv()


def trial(pipe):
    torch.set_num_threads(1)
    policy = SequencePolicy()
    policy.supervised()
    model = policy.model
    base = policy.evaluate()
    checkpoint = base["digest"]
    rows = prompts(True)
    timeline = arrivals()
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
    for arm in ORDER:
        if not pipe.poll(60):
            raise TimeoutError("trainer not ready")
        trainer_start = pipe.recv()
        start = clock()+100*MS
        pipe.send(start)
        records, predictions = [], []
        cpu = time.process_time_ns()
        for (due, _), chunk in zip(timeline, batches):
            until(start+due)
            first.clear()
            begin = clock()
            output = model.generate(chunk, greedy=True)
            finish = clock()
            token, = first
            records.append([begin-start, token-start, finish-start])
            predictions.append(output)
        infer_cpu = time.process_time_ns()-cpu
        if not pipe.poll(30):
            raise TimeoutError("trainer did not drain")
        train = pipe.recv()
        mismatches = sum(not torch.equal(a, b) for a,b in zip(predictions, expected))
        runs.append(dict(arm=arm, checkpoint=checkpoint, changed=fingerprint(model)!=checkpoint,
                         trainer_start=trainer_start, batches=records, infer_cpu_ns=infer_cpu,
                         mismatches=mismatches, matches=base["exact_matches"], **train))
        pipe.send(True)
        print(arm, train["version"], mismatches, flush=True)
    handle.remove()
    return dict(commit=os.getenv("GITHUB_SHA", "local"), torch=torch.__version__, runs=runs,
                auto_promote=False)


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=trainer, args=(child,))
    proc.start()
    child.close()
    try:
        report = trial(parent)
        proc.join(15)
        assert proc.exitcode == 0
        Path("clock.json").write_text(json.dumps(report))
        print("CLOCK_SUMMARY", json.dumps(summary(report)))
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
