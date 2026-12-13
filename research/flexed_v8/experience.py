"""Frozen block samples, observed survival and paired conservative selection (§V)."""
from dataclasses import dataclass
from math import isfinite
from random import Random
from collections import defaultdict


@dataclass(frozen=True)
class Sample:
    key: str
    block: str
    duration: float
    outcome: tuple               # joint returns, never a physical ground-truth rate
    status: str = "complete"     # complete, censored, failed, unavailable
    weight: float = 1.
    completed: float = 0.
    context: tuple = ()


@dataclass(frozen=True)
class Price:
    lower: float
    upper: float
    failure_low: float = 0.
    failure_high: float = 0.

    def __post_init__(self):
        if not (0 <= self.lower <= self.upper and isfinite(self.upper)
                and 0 <= self.failure_low <= self.failure_high <= 1):
            raise ValueError("Inconsistent cost/risk interval")

    @classmethod
    def from_run(cls, result):
        return cls(result.cost,result.cost,float(result.fail),float(result.fail))

    @classmethod
    def unknown(cls, horizon):
        return cls(0,horizon,0,1)


def survival(samples, elapsed, *, cutoff=float("inf"), context=()):
    """Eq. 4. No repeated polls. Earlier right-censored rows have unknown survival."""
    if elapsed < 0:
        raise ValueError("Invalid elapsed time")
    seen, rows, ambiguous = {}, [], []
    for s in samples:
        if s.completed >= cutoff or s.context[:len(context)] != context:
            continue
        if not (s.weight > 0 and isfinite(s.weight) and isfinite(s.duration) and s.duration>=0):
            raise ValueError("Invalid historical sample")
        if s.key in seen:
            if seen[s.key] != s:
                raise ValueError("Conflicting terminal events")
            continue
        seen[s.key]=s
        if s.status == "censored" and s.duration <= elapsed:
            ambiguous.append(s)
        elif s.duration > elapsed:
            rows.append(s)
    return rows, ambiguous


def empirical(rows, elapsed, by):
    mass = sum(s.weight for s in rows)
    if not mass:
        return None
    result = defaultdict(float)
    for s in rows:
        if s.status == "complete" and elapsed < s.duration <= elapsed+by:
            result[s.outcome] += s.weight/mass
    return dict(result)


def windows(samples, *, n=16, seed=811, minimum=4):
    """Use a joint block bootstrap and the observed slow quartile as stress, not CIs."""
    if len(samples) < minimum:
        return {}
    blocks = defaultdict(list)
    for sample in samples:
        blocks[sample.block].append(sample)
    rng = Random(seed)
    keys = sorted(blocks)
    ordered = sorted(samples, key=lambda r:(-r.duration,r.key))
    groups = {"empirical":list(samples),"slow":ordered[:max(1,(len(ordered)+3)//4)]}
    for i in range(n):
        groups["blocks-%02d"%i] = [v for _ in keys for v in blocks[rng.choice(keys)]]
    return groups


def choose(incumbent, candidates, groups, evaluate, *, margin=.05, max_risk=0.,
           quality=None, overhead=0.):
    """Compare complete continuations on paired histories. Equal gains keep incumbent.

    evaluate(mode, sample) must include all recovery, position and terminal costs.
    Missing support remains an interval to the horizon, never an optimistic zero.
    """
    modes = list(dict.fromkeys([incumbent]+list(candidates)))
    if not groups or any(not g for g in groups.values()):
        return {"selected":incumbent,"why":"no-support","scores":{}}
    prices = {}
    def price(m,s):
        key=(m,s.key)
        if key not in prices:
            prices[key] = evaluate(m,s)
        return prices[key]
    scores = {}
    for m in modes:
        if m == incumbent:
            continue
        if quality is not None and not quality.get(m,False):
            scores[m]={"excluded":"insufficient-quality"}
            continue
        gains, risks = {}, {}
        for name, group in groups.items():
            mass = sum(s.weight for s in group)
            gain = risk = 0.
            for sample in group:
                rho,pi = price(incumbent,sample), price(m,sample)
                gain += sample.weight * (rho.lower - pi.upper)
                risk += sample.weight * (pi.failure_high - rho.failure_low)
            gains[name] = gain/mass-overhead
            risks[name] = risk/mass
        g,r = min(gains.values()),max(risks.values())
        scores[m] = {"gain_s":g, "risk_delta":r, "worst_gain_group":min(gains,key=gains.get),
                     "worst_risk_group":max(risks,key=risks.get),
                     "accepted":g>margin and r<=max_risk}
    winners = [m for m in scores if scores[m].get("accepted")]
    winner = min(winners,key=lambda m:(-scores[m]["gain_s"],m)) if winners else incumbent
    return {"selected":winner,"why":"paired-bound" if winners else "preserve","scores":scores}


def continuation_history(history,state,opts):
    """A witnessed single-image entry timeout is not a surviving two-image job.

    Only usable after an actual earlier proposal. Never infer the missing return,
    admit an unclassified outage or hide failure in mission statistics. Require
    support from matched, completed follow-up jobs before changing the price
    stratum. A separate adverse scenario charges the observed entry loss.
    """
    if not opts.get("phase_support",history.get("phase_clock") is True) or state.get("images",0)<2:
        return history
    rows=history.get("medium",[])
    failed=[r for r in rows if not r["ok"]]
    structural=sum(r.get("status")=="invalid_metadata" for r in failed)
    # An invalid first response ends that task. In a *different* episode,
    # allow only same-request physical work after a genuine, evidence-bound
    # first answer has already arrived. An unknown/unusable status, a later
    # failure or an account condition never qualifies.
    if structural and not state.get("accepted_entry"):
        return history
    if not failed or any(r.get("phase")!="entry" or r["n"]!=1
                         or r.get("status") not in ("timeout","invalid_metadata") for r in failed):
        return history
    same=[r for r in rows if r["ok"] and r.get("phase")=="continuation"
          and r["n"]==state["images"] and r["duration"]>state.get("elapsed",0.)]
    if len(same)<opts["min_medium"] or len({r["block"] for r in same})<2:
        return history
    starts=[r for r in rows if r.get("phase")=="entry" and r["n"]==1]
    if len(starts)<opts["min_medium"] or len(starts)==len(failed):
        return history
    # Keep the original profile immutable. Timing estimates retain completed
    # observations; censored attempts are separately charged at the deadline.
    stress=dict(failures=len(failed),entries=len(starts),matched=len(same),
                fraction=len(failed)/len(starts))
    if structural:
        stress.update(invalid_metadata=structural,physical_only=True)
    return {**history,"medium":[r for r in rows if r["ok"]],"entry_stress":stress}


def entry_stress(price,history,deadline):
    """Additional whole-mission service outage on both arms at the observed
    entry frequency. This is a stress assumption, not a confidence interval or
    evidence that service hazards are equal across different request kinds.
    """
    p=history.get("entry_stress",{}).get("fraction",0.)
    if not p:
        return price
    return Price((1-p)*price.lower+p*deadline,(1-p)*price.upper+p*deadline,
                 (1-p)*price.failure_low+p,(1-p)*price.failure_high+p)
