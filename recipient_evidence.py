"""Reconstruct the false absences a restored, independently closed copy would imply."""
import json
from recipient_watch import archive,replay
from slot_review import need

COPY = ("51404252072","79399f8dc5292e23c92d1ea85d365246aaa20cab",
        "8735e9a085013497978673cca108350e0fc0b6edbc37bc0ad083ad997f9838ce")


def compare(report):
    stale = report["old_copy"]["result"]
    old = {row["order"][2]:row["status"] for row in stale["probes"]}
    reference = {row["order"][2]:row["status"] for row in report["known"]["probes"]}
    need(set(old)==set(reference) and len(old)==6 and stale["blocked"] is True,
         "missing negative test")
    errors = sorted(k for k,v in old.items() if v=="absent" and reference[k]=="present")
    phases = stale["state"]["phases"]
    need(len(phases)==6 and all(phase=="unknown" and ref is None for _,_,phase,ref in phases)
         and not stale["state"]["reviews"] and not stale["state"]["units"],"unsafe restored action")
    conflict = report["conflict"]["state"]
    need(conflict["units"]==report["late"]["state"]["units"],"changed posted units")
    return dict(false_absences=errors,held=len(phases),verified_absent=sum(v=="absent" for v in reference.values()),
                final_units=len(conflict["units"]),disputed=[k for k,_,phase,_ in conflict["phases"] if phase=="dispute"],
                release=False)


def study():
    baseline = replay()
    prior,sizes = archive()
    data,new_sizes = archive(COPY)
    need(prior["recipient-flow"]["reference"]!=data["recipient-flow"]["reference"]
         and prior["recipient-flow"]["primary"]!=data["recipient-flow"]["primary"],
         "reused identity")
    need(prior["delivery-metrics"]==data["delivery-metrics"] and sizes==new_sizes,
         "recovery altered monitor contract")
    return dict(baseline=baseline,restoration=compare(data["recipient-flow"]),
                observations=new_sizes,alerts={frame["name"]:frame["alerts"] for frame in data["handoff-trace"]},
                release=False)


if __name__=="__main__":
    print(json.dumps(study(),indent=2,sort_keys=True))
