"""Compare complete policies against a shared fallback on supported scenarios."""
from dataclasses import dataclass
from math import isfinite
from statistics import mean


@dataclass(frozen=True)
class Outcome:
    elapsed_s: float
    strict: bool
    extras: float = 0.0


@dataclass(frozen=True)
class PolicyValue:
    restricted_s: float
    success: float
    cvar_s: float
    objective: float


def summarize(outcomes, *, deadline, alpha, resource_weight=0.0, risk_weight=0.0):
    """Treat each supplied paired outcome equally, including recorded failures."""
    outcomes = tuple(outcomes)
    if (not outcomes or not isfinite(deadline) or deadline <= 0 or not 0 <= alpha < 1
            or any(not isfinite(w) or w < 0 for w in (resource_weight, risk_weight))):
        raise ValueError("Invalid risk objective or empty scenario group")
    if any(not isfinite(o.elapsed_s) or not isfinite(o.extras) or o.elapsed_s < 0 or o.extras < 0
           for o in outcomes):
        raise ValueError("Scenario outcomes must contain nonnegative finite costs")
    passed = [o.strict and o.elapsed_s <= deadline for o in outcomes]
    losses = sorted((o.elapsed_s if ok else deadline for o, ok in zip(outcomes, passed)), reverse=True)
    tail = len(losses) * (1 - alpha)
    cvar = sum(v * max(0.0, min(1.0, tail - i)) for i, v in enumerate(losses)) / tail
    average = mean(losses)
    objective = average + resource_weight * mean(o.extras for o in outcomes) + risk_weight * cvar
    return PolicyValue(average, mean(passed), cvar, objective)


def choose(groups, *, fallback, legal, deadline, min_gain, max_success_loss, alpha=.9,
           resource_weight=0.0, risk_weight=0.0):
    """Choose one policy before seeing a scenario, using the worst paired group.

    Group keys are predeclared distribution variants. For each group, every
    policy must have the same named scenario IDs. Unsupported policies should
    be omitted before calling this function, never assigned invented outcomes.
    """
    if (not groups or fallback not in legal or not isfinite(min_gain) or min_gain < 0
            or not 0 <= max_success_loss <= 1):
        raise ValueError("Missing feasible fallback or invalid comparison threshold")
    values = {}
    for group, policies in groups.items():
        expected = policies[fallback].keys()
        group_values = {}
        for policy in legal:
            outcomes = policies[policy]
            if outcomes.keys() != expected:
                raise ValueError("Each policy needs the same paired scenario group")
            group_values[policy] = summarize(outcomes.values(), deadline=deadline, alpha=alpha,
                resource_weight=resource_weight, risk_weight=risk_weight)
        values[group] = group_values
    estimates = {}
    for policy in sorted(set(legal) - {fallback}):
        gain = min(v[fallback].objective - v[policy].objective for v in values.values())
        success = min(v[policy].success - v[fallback].success for v in values.values())
        estimates[policy] = dict(gain_lower_s=gain, success_difference_lower=success,
                                 eligible=gain > min_gain and success >= -max_success_loss)
    viable = [p for p, v in estimates.items() if v["eligible"]]
    selected = max(viable, key=lambda p: estimates[p]["gain_lower_s"]) if viable else fallback
    return selected, estimates, values
