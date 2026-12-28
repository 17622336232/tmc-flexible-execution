"""An event-instrument-only, time-only service price update.

No action is taken based on this bit alone. Each action still requires
a matching historical programme, robust prices and live joint reserves.
"""
from dataclasses import dataclass
from math import isfinite
from statistics import median


@dataclass(frozen=True)
class Limit:
    previous_high: float
    center: float
    minimum_change: float
    blocks: int


def calibrate(clock_pairs, difference):
    if not isfinite(difference) or difference<=0:
        raise ValueError("Missing service stress")
    per = {}
    for key, singles, _ in clock_pairs:
        if len(singles)!=4 or any(not 0<write<due<=48 for due,write in singles):
            raise ValueError("Unmatched service")
        per.setdefault(key,[]).append(median(d-u for d,u in singles))
    if len(per)<4:
        return None
    return Limit(max(max(x) for x in per.values()),median(median(v) for v in per.values()),
                 difference/2,len(per))


def update(previous, evidence, limit):
    """None denotes no fresh estimate, never a zero duration."""
    if (not isinstance(limit,Limit) or limit.blocks<4 or evidence is None or len(evidence)!=4
            or any(not isfinite(x) or not 0<x<=48 for x in evidence)):
        return previous
    v = median(evidence)
    return v>limit.previous_high and v-limit.center>=limit.minimum_change


def receipt(records, accepted, *, returned, next_view="S"):
    # Extract only physically issued and accepted primary receipt durations.
    if not returned or len(records)<4 or len(accepted)<4:
        return None
    outcome = []
    for i in range(4):
        sites,d,u,_ = records[i]
        expected = [next_view+str(i+1)]
        if (list(sites)!=expected or list(accepted[i])!=expected or not 0<u<d<=48):
            return None
        outcome.append(d-u)
    return tuple(outcome)
