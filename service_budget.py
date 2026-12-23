"""Read-only choice of a service-time ceiling for a single lab transfer."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Observation:
    route: str
    epoch: int
    at_ns: int
    ns_per_16k: int


def budget(route, epoch, now, observed, ceiling):
    """An estimate for a displaced route must not authorize a large packet."""
    if (not route or type(epoch) is not int or epoch<1 or type(now) is not int or now<0
            or type(ceiling) is not int or not 0<ceiling<=400_000_000):
        return None
    if (observed is None or observed.route!=route or type(observed.epoch) is not int
            or observed.epoch!=epoch or type(observed.at_ns) is not int
            or not 0<=now-observed.at_ns<=1_500_000_000):
        return ceiling
    if type(observed.ns_per_16k) is not int or not 0<observed.ns_per_16k<=ceiling:
        return None
    return observed.ns_per_16k


def choose(policy, route, epoch, now, observation, ceiling):
    if policy=="last":
        return observation.ns_per_16k
    if policy=="validated":
        return budget(route,epoch,now,observation,ceiling)
    if policy=="reserve":
        return budget(route,epoch,now,None,ceiling)
    raise ValueError("unknown rate policy")
