"""Check material support before removing a dependence on the current viewpoint.

The finite local calculation treats each material identifier as a complete
requirement (including object, validity and source constraints). Geometry or
a possible capture may propose support, but only an admitted frame can discharge it.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from .event_workflow import ALWAYS, UNKNOWN, residuals


def minimal_bundles(bundles):
    """Retain inclusion-minimal alternatives, including the empty requirement."""
    kept = []
    for bundle in sorted(set(map(frozenset, bundles)), key=len):
        if not any(previous <= bundle for previous in kept):
            kept.append(bundle)
    return frozenset(kept)


def local_cut_bundles(worlds, *, held, outside, local):
    """Return minimum additional local materials sufficient in every retained world.

    A world is a list of obligations, each represented by alternative complete
    supports. An empty result is infeasible. A result containing the empty bundle
    means no additional local acquisition. An empty world list is unverified.
    """
    worlds = tuple(worlds)
    if not worlds:
        return frozenset()
    elsewhere = frozenset(held) | frozenset(outside)
    allowed = elsewhere | frozenset(local)
    demands = frozenset({frozenset()})
    for obligations in worlds:
        for supports in obligations:
            options = (bundle - elsewhere for bundle in map(frozenset, supports) if bundle <= allowed)
            demands = minimal_bundles(left | right for left, right in product(demands, options))
            if not demands:
                return demands
    return demands


def nonanticipative(continuations):
    """Check explicit feasible trajectories against their observed histories.

    Each trajectory is a sequence of (observable event, next action).
    The event precedes the action. Histories constructed from hidden world IDs or
    future return values are outside this interface's contract.
    """
    by_history = {}
    for continuation in continuations:
        history = ()
        for event, action in continuation:
            history += (event,)
            if by_history.setdefault(history, action) != action:
                return False
    return bool(by_history)


def held_support(queries, prior, sources):
    """Find a physical bundle for every potentially active unresolved reading.

    Sources are already archived, eligible frames, indexed by measured viewpoint.
    The caller retains the original permission guards and may still need a revisit
    if a real reading fails. This establishes available material, not readability.
    """
    values = tuple(int(prior[i]) if i in prior else UNKNOWN for i in range(len(queries)))
    possible = residuals(queries, values)
    supports = tuple(tuple({image} for image, site in sources.items() if site in query.sites)
                     for i, query in enumerate(queries) if values[i] == UNKNOWN and possible[i])
    return local_cut_bundles((supports,), held=(), outside=(), local=sources)


@dataclass(frozen=True)
class TerminalRewrite:
    fields: tuple
    image_hashes: tuple
    complete_branches: int
    possible_branches: int


def terminal_rewrite(queries, prior, selected, available, identities, *, max_fields=2) -> TerminalRewrite | None:
    """Stage a terminal presentation only if no Boolean branch requires new material.

    A complete branch can submit on arrival. Other branches keep their authorized
    readings, drawn from verified held inputs. An unknown response leaves the
    judgment open and its original bytes available for a retry.
    """
    fields = tuple(sorted(selected))
    if not fields or len(fields) > max_fields:
        return None
    values = tuple(int(prior[i]) if i in prior else UNKNOWN for i in range(len(queries)))
    before = residuals(queries, values)
    for i in fields:
        image = selected[i]
        if (values[i] != UNKNOWN or before[i] != ALWAYS
                or available.get(image) not in queries[i].sites or image not in identities):
            return None

    supports = {i: tuple({image} for image, site in available.items()
                         if image in identities and site in query.sites)
                for i, query in enumerate(queries) if values[i] == UNKNOWN and before[i]}
    frozen = tuple({selected[i]} for i in fields)
    worlds = []
    complete = 0
    for answers in product((0, 1), repeat=len(fields)):
        updated = list(values)
        for i, value in zip(fields, answers):
            updated[i] = value
        pending = tuple(i for i, (guard, value) in enumerate(zip(residuals(queries, updated), updated))
                        if guard and (guard != ALWAYS or value == UNKNOWN))
        complete += not pending
        worlds.append(tuple((source,) for source in frozen) + tuple(supports[i] for i in pending))
    # With no return assumed, each still possible field needs material from the
    # current ledger. A staged action cannot treat the unsettled answer as known.
    if not complete or frozenset() not in local_cut_bundles(worlds, held=identities, outside=(), local=()):
        return None
    retained = {selected[i] for i in fields}
    for sources in supports.values():
        if sources:
            image, = sources[0]
            retained.add(image)
    return TerminalRewrite(fields, tuple((image, identities[image]) for image in sorted(retained)),
                           complete, len(worlds))
