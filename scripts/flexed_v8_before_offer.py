"""An offline, pre-opening schedule catalogue. No benchmark phase in this API."""
from dataclasses import dataclass, replace
from time import perf_counter
from types import SimpleNamespace
from scripts import flexed_v8_whole_contract as guard

policy = guard.policy
FIELDS = ("goals", "prior", "legs", "home", "shots", "feedback", "initial_legs",
          "fresh_front", "calibration", "role_minimum", "previous_legs", "cache",
          "front_cache", "read_cache", "role_centers", "nearest_history")


@dataclass(frozen=True)
class Manifest:
    """Identity of the observed training services, fit, duties and software."""
    observed: str
    fitted: str
    runtime: str


@dataclass(frozen=True)
class Entry:
    start: str
    manifest: Manifest
    profile: policy.Profile
    digest: str


def pack(start, manifest, profile):
    if (not start or not isinstance(manifest, Manifest) or
            not all((manifest.runtime, manifest.observed, manifest.fitted)) or
            not isinstance(profile, policy.Profile) or profile.scope != policy.INSTRUMENT):
        raise ValueError("Missing source in training snapshot")
    token = guard.stamp((start, manifest, profile))
    return Entry(start, manifest, profile, token)


@dataclass(frozen=True)
class Catalog:
    runtime: str
    observed: str
    index: tuple  # tuple of (intent, immutable binding to the fitted source)
    items: tuple

    def lookup(self, key):
        if not key or key.runtime != self.runtime or key.instrument != policy.INSTRUMENT:
            return None
        if (len(self.items) != len(self.index) or len(dict(self.index)) != len(self.index)
                or len({x.profile.contract for x in self.items}) != len(self.items)):
            return None
        item = next((x for x in self.items if x.profile.contract == key.intent), None)
        if (not item or item.manifest.runtime != self.runtime or item.manifest.observed != self.observed
                or item.start != guard.stamp(key) or item.profile.scope != key.instrument or
                dict(self.index).get(key.intent) != item.digest or
                guard.stamp((item.start, item.manifest, item.profile)) != item.digest):
            return None
        return item


def snapshot(entries):
    if not entries:
        raise ValueError("Empty calibration")
    entries = tuple(entries)
    base = entries[0].manifest
    if (any(x.manifest.runtime != base.runtime or x.manifest.observed != base.observed for x in entries)
           or len({x.profile.contract for x in entries}) != len(entries)):
        raise ValueError("Mixed price snapshots")
    return Catalog(base.runtime,base.observed,tuple((x.profile.contract,x.digest) for x in entries),entries)


def prices(c):
    # This instrument never reads the connection signal. The evaluator
    # traps any attempt to use it. Hash independent fields separately so
    # identity sharing between immutable copies cannot change the result.
    return SimpleNamespace(**{k:guard.stamp(getattr(c,k)) for k in FIELDS if k!="goals"},
                           goals=c.goals, opening_tls=None)


def opener(runtime, *, catalog=None, fixed=None):
    if not runtime or ((catalog is None) == (fixed is None)) or fixed not in (*policy.ARMS,None):
        raise ValueError("Exactly one start mechanism is required")

    def choose(p,f,s,c,o,scope,*,instrument,delayed=False):
        start = perf_counter()
        initial = guard._STANDARD(p,f,s,c,o,scope,delayed=delayed,instrument=instrument,
                                  intervention="survey")
        if initial["changed"]:
            key = guard.certificate(p,f,s,prices(c),o,scope,initial,
                                    instrument=instrument,runtime=runtime)
            item = catalog.lookup(key) if catalog is not None else None
            if fixed is not None and key:
                which = dict(selected=fixed,why="calibration",scores={})
            elif item is None:
                which = dict(selected="stream",why="no-previous-template",scores={})
            else:
                which = policy.vote(item.profile,key.intent,o,instrument=instrument)
            initial.update(why=which["why"],scores=which["scores"],program=which["selected"],
                           price_key=guard.stamp(key) if key else None,
                           historical=item is not None,
                           training_source=item.manifest.observed if item is not None else None)
            if which["selected"] != "survey":
                initial.update(changed=False,selected=initial["preferred"])
                initial.pop("return_order", None)
        if perf_counter()-start >= .001*o["compute_ms"]:
            initial.update(changed=False,selected=initial["preferred"],why="calculation-limit")
            for k in ("return_order","price_key","program"):
                initial.pop(k,None)
        initial.update(compute_s=perf_counter()-start)
        return initial
    return choose
