"""P2 zero-request checks for complete policy value and finite state equivalence."""
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from experiments.flexible_execution.revision_audit import digest, read, save
from research.flexible_scheduling.cross_source_workflow import CrossSourceWorkflow
from research.flexible_scheduling.event_workflow import Mission, Query
from research.flexible_scheduling.paired_policy_value import Outcome, choose


class AnalyticalCosts(CrossSourceWorkflow):
    def read_ticks(self, source, mask):
        return {1: 20, 2: 18, 4: 10}.get(mask, super().read_ticks(source, mask))


def exact_check(move):
    task = Mission(("front", "side"),
                   (Query("A", (0,)), Query("B", (1,)), Query("C", (1,), (((0, True),),))),
                   ((0, move - 1), (move - 1, 0)), (1, 1), (True, True), 0, 1, (0, 20, 22),
                   finish=1)
    graph = AnalyticalCosts(task, 24)
    exact = {}
    residual = {}

    def cost(table, key, state):
        state_key = key(state)
        if state_key not in table:
            table[state_key] = min(action_values(table, key, state).values(), default=0)
        return table[state_key]

    @lru_cache(None)
    def transitions(state, action):
        return graph.successors(state, action)

    def action_values(table, key, state):
        return {action: t + sum(p * cost(table, key, child) for p, child in branches)
                for action in graph.dispatches(state)
                for t, branches in (transitions(state, action),)}

    root = graph.initial()
    whole = cost(exact, lambda state: state, root)
    quotient = cost(residual, graph.signature, root)
    mismatches = []
    count = 0
    for state in tuple(exact):
        raw = action_values(exact, lambda state: state, state)
        reduced = action_values(residual, graph.signature, state)
        count += len(raw)
        if raw != reduced:
            mismatches.append(repr(state))
    if mismatches or whole != quotient:
        raise AssertionError("A residual state changed the exact actions or values")
    expected = min(max(20, move) + (18 + 22) / 2, move + 24 + 10 / 2)
    if whole != expected:
        raise AssertionError("The exact event search and closed-form comparison disagree")
    return dict(motion_ticks=move, whole_value=whole, residual_value=quotient,
                exact_states=len(exact), residual_states=len(residual), checked_actions=count,
                optimal_actions=[asdict(a) for a, v in action_values(exact, lambda s: s, root).items()
                                 if v == whole])


def scenarios(motion, cross_observations, *, include_slow, error):
    """A/B/C illustrative durations from the package with cross-joint stress variants.

    Asserted Boolean values are generated before evaluation and become visible only at
    the first successful A-bearing operation. A failed combined answer is unverified;
    the fixed illustration charges the task deadline and supplies no alternate answer.
    """
    variants = cross_observations if include_slow else cross_observations[:1]
    groups = {}
    for idx, cross in enumerate(variants):
        group = {"overlap": {}, "collect": {}, "wait": {}}
        for positive in (False, True):
            label = "A true" if positive else "A false"
            trailing = 22 if positive else 18
            group["wait"][label] = Outcome(20 + motion + trailing, True)
            group["overlap"][label] = Outcome(max(20, motion) + trailing, True)
            group["collect"][label] = Outcome(motion + cross + (10 if positive else 0), not error)
        groups[f"cross-duration-{idx + 1}"] = group
    return groups


def run():
    out = Path("outputs/flexed-v6/mechanism")
    out.mkdir(parents=True, exist_ok=True)
    history = Path("outputs/continuing/native-service-history-dev01.json")
    cross = [v["seconds"] for v in read(history)["samples"]["cross"] if v["delivered"]]
    draws = [
        ("package-6s", 6, [24], False, False, True),
        ("package-11s", 11, [24], False, False, True),
        ("package-18s", 18, [24], False, False, True),
        ("package-prohibited", 6, [24], False, False, False),
        ("archived-fast-cross-only", 6, cross, False, False, True),
        ("archived-cross-envelope", 6, cross, True, False, True),
        ("joint-read-failure-stress", 6, cross, False, True, True),
    ]
    rows = []
    for name, motion, times, slow, error, allowed in draws:
        result, eligibility, groups = choose(scenarios(motion, times, include_slow=slow, error=error),
            fallback="wait", legal=("wait", "overlap", "collect") if allowed else ("wait",),
            deadline=120, min_gain=0, max_success_loss=0)
        rows.append(dict(scenario=name, choice=result, candidate_values=eligibility,
                         groups={g: {k: asdict(v) for k, v in p.items()} for g, p in groups.items()}))
    exact = [exact_check(motion) for motion in (6, 11, 18)]
    save(out/"exact_policy_check.json", dict(mode="finite symbolic single-slot model", rows=exact, new_requests=0))
    save(out/"time_risk_calibration.json", dict(
        mode="fixed policy sensitivity with symbolic conditional durations and two archived cross-duration levels",
        new_requests=0, raw_history=digest(history), rows=rows, independently_measured_joint_failures=0,
        caveat="These two observations are neither a service distribution nor a true counterfactual trajectory."))
    print("Exact checks:", [(r["motion_ticks"], r["whole_value"], r["exact_states"], r["residual_states"])
                            for r in exact])
    print("Pre-outcome policy:", [(r["scenario"], r["choice"]) for r in rows])


if __name__ == "__main__":
    run()
