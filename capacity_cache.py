"""Node-local CPU calibration receipts. No project authority or weights are cached."""
from alarm_review import require
from capacity_plan import MS,sha
from lease_ledger import SCOPE

TTL = 60_000*MS
CACHE_ARMS = ["demand","cached"]


def binding(host,actor,commit,trial,quota):
    return sha(dict(scope=list(SCOPE),profile="native",project_version="v1",process=actor,
                    host=host,commit=commit,trial=trial,cpu_quota=quota))


def valid_entry(entry,key,at):
    return (type(entry) is list and len(entry)==2 and entry[0]==key and
            type(at) is int and type(entry[1]) is int and 0<entry[1]<=at<entry[1]+TTL)


def verify_cache(raw):
    actor = raw["workers"][1][0]
    key = binding(raw["host"],actor,raw["commit"],raw["trial"],raw["cpu"])
    prior = None
    hits = misses = clears = 0
    for batch in raw["cases"]:
        for row in batch["series"]:
            work = row["service"]
            if row["arm"]=="demand":
                require("cache" not in work,"cache leaked to control")
                continue
            require(row["arm"]==row["mode"]=="cached","wrong cache policy")
            if "denied" in work:
                require("cache" not in work and "late" not in work,"unauthorized use")
                prior = None
                clears += 1
                continue
            at,observed,hit = work["cache"]
            require(work["begin"]<at<work["grant"] and key==observed and
                    hit is valid_entry(prior,key,at),"cache identity or age")
            if hit:
                require("late" not in work,"charged a hit twice")
                hits += 1
            else:
                require(at<work["late"][0]<work["late"][1]<work["grant"],"unverified miss")
                prior = [key,work["late"][1]]
                misses += 1
    return dict(hits=hits,misses=misses,clears=clears)
