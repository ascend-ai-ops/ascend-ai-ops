"""Hold site conditions fixed across normal and slowed-down control traffic."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from assistant_drill import Desk


def run(proof,plan,rng,service,trainer,exercise):
    proof["design"] = "margin-held-v1"
    tag = proof["sample"]
    rates = [[rng.choice((32768,65536)),rng.randint(24,48)*1_000_000,
              rng.randint(320,340)*1_000_000] for _ in range(11)]
    stress = rng.randint(43,48)*1_000_000
    def measure(name, policy, delay):
        if policy not in ("small","capped","feedback"):
            raise ValueError("extra resources forbidden")
        with TemporaryDirectory() as folder, closing(Desk(folder)) as desk:
            result = exercise(Path(folder),desk,service,trainer,policy,name,rates,True,
                              (10,40,100,200),delay)
            result["alarm_service_ns"] = delay
            proof["trials"].append(result)
            print(tag,name,policy,delay,len(result["steps"]))
            return any(reply[-1]-due>200_000_000 for e in result["events"]
                       for due,_,_,reply in e["link"]["alarms"])

    rejected = []
    for idx,(phase,delay) in enumerate((("normal",2_000_000),("stress",stress))):
        methods = ["original","candidate"]
        if (idx+(tag=="b"))%2:
            methods.reverse()
        for method in methods:
            missed = measure(phase+"-"+method,plan[method],delay)
            if method=="candidate" and missed:
                rejected.append(phase)
    # A rollback is a fresh, separately metered exercise. It does not change
    # the original score and must not be included in the two paired budgets.
    proof["rejected"] = rejected
    for phase in rejected:
        measure("rollback-"+phase,plan["original"],stress if phase=="stress" else 2_000_000)
