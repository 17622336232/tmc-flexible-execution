"""Conditional continuation certificates (§IV). No probabilities here.

Each segment is one fixed causal local program, including its skip cases.
All segment outcomes must rejoin at the advertised interface. If a program
changes a resource/pose/material that still matters, place it inside the
same segment as its consumer, or explicitly include the state in the key.
"""
from dataclasses import dataclass
from itertools import product
from math import inf, isfinite
from time import perf_counter
from typing import Mapping, Tuple


@dataclass(frozen=True)
class Load:
    seconds: float
    energy: float = 0.
    sends: int = 0
    valid: bool = True
    exit: str = "anchor"   # pose + residual state fingerprint at handoff
    # Latest wall offset at which evidence may be used by this segment.
    expires: float = inf
    consume_at: float = 0.

    def __post_init__(self):
        if (not all(isfinite(v) and v >= 0 for v in (self.seconds, self.energy, self.consume_at))
                or self.consume_at > self.seconds or type(self.sends) is not int or self.sends < 0
                or not self.expires >= 0):
            raise ValueError("Invalid local work bound")


@dataclass(frozen=True)
class Segment:
    name: str
    keys: tuple
    cases: Mapping[tuple, Load]
    release: float = 0.
    due: float = inf
    entry: str = "anchor"
    exit: str = "anchor"
    return_energy: float = 0.  # guaranteed return from this checkpoint, not consumed twice


@dataclass(frozen=True)
class Limits:
    deadline: float
    energy: float = inf
    sends: int = 1000
    reserve: float = 0.
    hover: float = 0.
    origin: str = "anchor"
    destination: str = "anchor"


@dataclass(frozen=True)
class Proof:
    admitted: bool
    reason: str
    bound: float
    splits: tuple = ()
    leaves: tuple = ()


def certify(segments: Tuple[Segment, ...], domains, visible_by, limits: Limits, *, prefix=Load(0),
            depth=3, until=inf):
    """Bound a *fixed* continuation. Splitting tightens bounds, never changes any action.

    visible_by is a guaranteed common observation boundary, including validation.
    Segments may use a result only after that boundary. Their fixed predecessors
    are charged once. Durations include active and internal waiting energy.
    """
    if (not prefix.valid or prefix.exit != limits.origin or not segments
            or not all(x >= 0 for x in (limits.deadline, limits.energy, limits.reserve, limits.hover))
            or prefix.consume_at > prefix.expires or prefix.seconds > limits.deadline
            or prefix.energy + limits.reserve > limits.energy or prefix.sends > limits.sends):
        return Proof(False, "prefix", inf)
    split_log, leaves = [], []
    loc = limits.origin
    for seg in segments:
        if (seg.entry != loc or len(set(seg.keys)) != len(seg.keys) or not seg.release >= 0
                or not seg.return_energy >= 0 or not seg.due >= 0):
            return Proof(False, "handoff", inf)
        loc = seg.exit
        for key in seg.keys:
            if key not in visible_by or key not in domains or not domains[key] or not 0 <= visible_by[key] < inf:
                return Proof(False, "unobserved-condition", inf)
    if loc != limits.destination:
        return Proof(False, "terminal-pose", inf)

    def visit(fixed, start=0, saved=()):
        # Retain the common part up to the first modified segment, including
        # energy and request balances. No state merging by predicted duration.
        bounds = list(saved[:start])
        finish, energy, sends = bounds[-1] if bounds else (prefix.seconds, prefix.energy, prefix.sends)
        for index in range(start, len(segments)):
            seg = segments[index]
            if perf_counter() > until:
                return False, "compute-timeout", inf
            t = max([finish, seg.release] + [visible_by[k] for k in seg.keys])
            loads = []
            for key in product(*[(fixed[k],) if k in fixed else domains[k] for k in seg.keys]):
                row = seg.cases.get(key)
                if row is None or not row.valid or row.exit != seg.exit:
                    return False, "no-common-continuation:" + seg.name, inf
                loads.append(row)
                if len(loads) % 64 == 0 and perf_counter() > until:
                    return False, "compute-timeout", inf
            duration = max(x.seconds for x in loads)
            # Even the branch with the shortest work must stay until rejoin.
            energy += (t - finish)*limits.hover + max(
                x.energy + limits.hover*(duration-x.seconds) for x in loads)
            finish = t + duration
            sends += max(x.sends for x in loads)
            bounds.append((finish, energy, sends))
            reason = None
            if finish > min(limits.deadline, seg.due):
                reason = "window"
            elif energy + limits.reserve + seg.return_energy > limits.energy:
                reason = "reserve"
            elif sends > limits.sends:
                reason = "requests"
            elif any(t + x.consume_at > x.expires for x in loads):
                reason = "expired"
            if reason is None:
                continue
            # Rank shared causes by total change in preceding segment loads.
            influence = {}
            first = {}
            for j, earlier in enumerate(segments[:index+1]):
                for p, k in enumerate(earlier.keys):
                    if k in fixed:
                        continue
                    first.setdefault(k, j)
                    by_other = {}
                    for key, row in earlier.cases.items():
                        if all(key[i] == fixed[v] for i, v in enumerate(earlier.keys) if v in fixed):
                            by_other.setdefault(key[:p]+key[p+1:], []).append(
                                row.energy if reason == "reserve" else row.sends if reason == "requests" else row.seconds)
                    change = max((max(z)-min(z) for z in by_other.values()), default=0.)
                    influence[k] = influence.get(k, 0.) + change
            if len(fixed) >= depth or not influence:
                return False, reason+":"+seg.name, finish
            k = min(influence, key=lambda x: (-influence[x], x))
            split_log.append((tuple(sorted(fixed.items())), k, first[k], reason))
            worst = 0.
            for value in domains[k]:
                ok, why, elapsed = visit({**fixed, k: value}, first[k], bounds)
                if not ok:
                    return False, why, elapsed
                worst = max(worst, elapsed)
            return True, "split", worst
        leaves.append((tuple(sorted(fixed.items())), tuple(bounds)))
        return True, "joint", finish

    ok, why, finish = visit({})
    if perf_counter() > until:
        ok, why = False, "compute-timeout"
    return Proof(ok, why, finish, tuple(split_log), tuple(leaves))


def common_prefix(trajectories):
    """Non-anticipation check on complete, timestamped dispatch histories.

    A trajectory is (public receipts, controlled decisions). Receipts that
    arrive at exactly t are processed before dispatch at t. No use of hidden
    outcomes or of the future duration of a running job in the decision token.
    """
    for i, (facts, actions) in enumerate(trajectories):
        for other_facts, other_actions in trajectories[:i]:
            for t in sorted({a[0] for a in actions + other_actions}):
                if [e for e in facts if e[0] <= t] != [e for e in other_facts if e[0] <= t]:
                    break
                if [a for a in actions if a[0] == t] != [a for a in other_actions if a[0] == t]:
                    return False
    return True
