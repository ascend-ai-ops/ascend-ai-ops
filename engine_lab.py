"""Synthetic deployment and CPU-only replay. No cluster credentials or model downloads."""
import json
from statistics import median
from time import perf_counter_ns
from campaign import Pool, Trial, admit


def run(history, limits, now):
    permit = admit(history, now, limits)
    output = dict(admission=permit, trials=[], auto_promote=False)
    if permit["mode"] != "experiment":
        return output
    if history[-1].chip != "cpu" or history[-1].deployment != "dense-fp32-v1":
        raise ValueError("no compatible lab adapter")
    import numpy as np

    rng = np.random.default_rng(71)
    x, w, y = [rng.normal(size=shape).astype("float32") * 0.1
               for shape in [(128, 512), (512, 256), (128, 256)]]
    reference = x @ w
    updated = w - (x.T @ (reference - y)) * (0.01 / len(x))
    deadline = perf_counter_ns() + limits.run_s * 10**9

    def sample(task, batch):
        if perf_counter_ns() >= deadline:
            raise TimeoutError("CPU lab budget exhausted")
        start = perf_counter_ns()
        if task == "infer":
            result = np.concatenate([x[i:i+batch] @ w for i in range(0, len(x), batch)])
            expected = reference
        else:
            grad = np.zeros_like(w)
            for i in range(0, len(x), batch):
                part = x[i:i+batch]
                grad += part.T @ (part @ w - y[i:i+batch])
            result = w - grad * (0.01 / len(x))
            expected = updated
        elapsed = perf_counter_ns() - start
        np.testing.assert_allclose(result, expected, rtol=1e-4, atol=1e-5, equal_nan=False)
        return elapsed

    for task in ("infer", "train"):
        samples = {8: [], 32: [], 128: []}
        for width in samples:
            sample(task, width)
        for repeat in range(6):
            order = list(samples)
            if repeat % 2:
                order.reverse()
            for width in order:
                samples[width].append(sample(task, width))
        output["trials"].append(dict(task=task, samples_ns=samples,
                                     median_ns={k: median(v) for k, v in samples.items()}))
    return output


if __name__ == "__main__":
    pool = [Pool(i*300, "lab", "cpu", "local", "dense-fp32-v1",
                 "infer+train", 2, 0, 100, 2700) for i in range(7)]
    fixed = run(pool, Trial(), 1800)
    changed = run(pool[1:], Trial(), 1800)
    assert len(fixed["trials"]) == 2 and not changed["trials"]
    print(json.dumps(dict(scope="CPU microbenchmark / synthetic history",
                          stable=fixed, insufficient_history=changed), indent=2))
