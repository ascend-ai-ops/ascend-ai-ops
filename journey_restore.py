"""Exercise the consumer with a wrong RNG cursor, without changing the received checkpoint."""
from hashlib import sha256
import json
from pathlib import Path

import torch

from file_live import capture, load
from lease_worker import initial, loaded_fields, restore, train, validate_loaded


def draw():
    with torch.random.fork_rng(devices=[]):
        return sha256(torch.randint(0,256,(64,),dtype=torch.uint8).numpy().tobytes()).hexdigest()


def inspect(out,advance):
    trace = json.loads((out/"trace.json").read_bytes())
    results = []
    for step,_,_,obj in trace["steps"]:
        data = (out/f"{step}.pt").read_bytes()
        if sha256(data).hexdigest()!=obj:
            raise ValueError("delivery checksum")
        baseline = initial()
        for _ in range(step):
            train(baseline)
        validate_loaded(baseline,load(data))
        control = draw()
        reference = baseline.evaluate()
        train(baseline)
        expected = capture(baseline)
        client = initial()
        restore(client,load(data),step)
        if advance and step==3:
            torch.rand(1)
        fields = loaded_fields(client,load(data))
        actual = draw()
        restored = client.evaluate()
        train(client)
        results.append(dict(step=step,file=obj,size=len(data),fields=fields,restored=restored,
                            random_probe=[control,actual],reference=reference,next_state=loaded_fields(client,expected)))
    return results


if __name__=="__main__":
    print(json.dumps(inspect(Path("/export"),True)))
