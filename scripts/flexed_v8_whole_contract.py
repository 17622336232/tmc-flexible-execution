"""Bind a precomputed pair of complete missions to what the robot can see.

Offline only. The signature of an instruction and goal order is not a
certificate about prices, observed starts or the menu actually proposed.
The controller receives no test index, evaluator layout or future clock.
"""
from dataclasses import dataclass
from hashlib import sha256
from math import floor, isfinite
from pickle import dumps
from time import perf_counter

from scripts import flexed_v8_whole_program as policy

_STANDARD = policy.quote
GUARDS = ("reference", "stream", "proof")


@dataclass(frozen=True)
class StartKey:
    intent: str
    instrument: str
    runtime: str
    state: tuple
    prices: str
    plans: tuple


@dataclass(frozen=True)
class Offer:
    start: StartKey
    estimate: policy.Profile
    checksum: str


def stamp(value):
    # Hash a trusted in-memory value only. Nothing is deserialized. A
    # different Python representation can only prevent reuse of a quote.
    return sha256(dumps(value, protocol=4)).hexdigest()


def certificate(p, f, s, c, o, scope, q, *, runtime, instrument):
    if (not scope or not runtime or instrument != policy.INSTRUMENT or
            not q.get("changed") or q.get("selected") != "together" or
            q.get("program") != "survey" or not q.get("signature") or
            not q.get("branches") or not all(q.get(k, {}).get("ok") for k in GUARDS)):
        return None
    if (scope.camera != s or p.named or p.batch or not p.width_implicit or
            not p.order or f.at != p.order[0] or f.pending or not f.repair_available or
            not all(isfinite(x) and x >= 0 for x in (f.seconds, f.motion, f.sends))):
        return None
    tag = policy.binding(p, scope, o, c.goals)
    if tag != q["signature"]:
        return None
    original = tuple(p.follow)
    proposed = tuple(q.get("return_order", original))
    if (not original or sorted(proposed) != sorted(original) or
            (original != proposed and not p.follow_open)):
        return None
    # Keep the actual hard budgets in the online proof. The bucket handles
    # millisecond startup jitter ONLY, never replaces the exact proof.
    for k in GUARDS:
        g = q[k]
        if not (0 < g["seconds"] <= f.seconds - .001 * o["compute_ms"] and
                0 <= g["motion"] <= f.motion and 0 < g["sends"] <= f.sends):
            return None
    frame = (f.at, floor(f.seconds), f.motion, f.sends, f.pending, f.repair_available)
    # Hash actual prices, measurements, original history and settings.
    # The original source bytes of policies and training are in runtime.
    # No job id, expected answers or fixture are present in this function.
    costs = stamp((o, c.goals, c.prior, c.legs, c.home, c.shots, c.feedback,
                   c.initial_legs, c.fresh_front, c.calibration, c.role_minimum,
                   c.previous_legs, c.opening_tls, c.cache, c.front_cache, c.read_cache,
                   c.role_centers, c.nearest_history))
    plans = (tuple(p.order), original, proposed, q["branches"],
             tuple(tuple(sorted(q[k].items())) for k in GUARDS))
    return StartKey(tag, instrument, runtime, frame, costs, plans)


def bind(key, profile):
    if (not isinstance(key, StartKey) or not isinstance(profile, policy.Profile) or
            key.intent != profile.contract or key.instrument != profile.scope or
            profile.scope != policy.INSTRUMENT):
        raise ValueError("Different estimator or price contract")
    return Offer(key, profile, stamp((key, profile)))


def select(start, offer, options):
    keep = dict(selected="stream", why="different-context", scores={})
    if (not isinstance(start, StartKey) or not isinstance(offer, Offer) or
            start != offer.start or offer.checksum != stamp((start, offer.estimate))):
        return keep
    return policy.vote(offer.estimate, start.intent, options, instrument=start.instrument)


def dispatch(offers, runtime):
    """Independently regenerate both legal continuations before looking them up."""
    def decide(p, f, s, c, o, scope, *, delayed=False, profile=None,
               intervention=None, instrument=None):
        begin = perf_counter()
        if profile is not None or intervention is not None:
            raise ValueError("Calibration and application must be disjoint")
        q = _STANDARD(p, f, s, c, o, scope, delayed=delayed,
                      intervention="survey", instrument=instrument)
        start = certificate(p, f, s, c, o, scope, q, runtime=runtime, instrument=instrument)
        if q["changed"]:
            offer = offers.get(q["signature"]) if start is not None else None
            answer = select(start, offer, o)
            q.update(scores=answer["scores"], why=answer["why"], program=answer["selected"],
                     history_matched=answer["why"] not in ("different-context","no-matched-costs"),
                     price_key=stamp(start) if start else None)
            if q["program"] != "survey":
                q.update(changed=False, selected=q["preferred"])
                q.pop("return_order", None)
        elapsed = perf_counter() - begin
        if elapsed >= .001 * o["compute_ms"]:
            q.update(changed=False, selected=q["preferred"], why="calculation-limit")
            q.pop("return_order", None)
            q.pop("program", None)
        q["compute_s"] = perf_counter() - begin
        return q
    return decide
