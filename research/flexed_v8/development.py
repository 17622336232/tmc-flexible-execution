"""One set of incremental V8 controls for ordinary mobile task execution.

The caller supplies the immutable experiment settings and the earlier
history. No prompt, observation, transport, reservation, ability or goal is
created here. The original interface and the two baseline interpreters
remain separate. This module cannot submit requests or open new trials.
"""
from dataclasses import dataclass
from hashlib import sha256
from .release_count import prepare_policy


COMMON=dict(verify_observation_claims=True,verify_remaining=True,prove_duties=True)
FEATURES=dict(observation_reduction=True,initial_pair=True,mixed_observations=True,
              count_matched_tail=True,worst_tail_fallback=True,order_safe=True,
              reference_stress=True,matched_direct_prefix=True,connection_history=True,
              check_pair_window=True,row_material=True,paired_follow_window=True,
              second_visit=True,keep_single=True,cover_custody_loss=True,
              roster_tail=True,staged_quotes=True,retain_explicit=True,last_primary_visit=True)
REMOVAL={
    "flexed":{},
    "no-backup":dict(disable_material=True),
    "no-forward":dict(disable_forward=True,required_transit=False),
    "no-defer":dict(disable_defer=True),
    "no-group":dict(disable_grouping=True),
    "no-history":dict(disable_experience=True,connection_history=False,required_transit=False),
    "unchanged":dict(disable_forward=True,disable_material=True,disable_defer=True,
                     disable_grouping=True,required_transit=False,connection_history=False),
}


@dataclass(frozen=True)
class Prepared:
    method: str
    settings: dict
    history: dict
    evidence: dict


def bind(task,settings,history,*,method,measurements=(),capabilities=None):
    """Prepare inputs for RowRobot and mobile_execution.run_bound.

    A reduced treatment can remove timing adjustments, never the joint
    proof. A plan without a delegation is still handled by the native loop.
    """
    if method=="original":
        return Prepared(method,settings,history,{})
    if method not in ("srdrone","typefly") and method not in REMOVAL:
        raise ValueError("Unknown execution treatment")
    scope=settings.get("timing_scope")
    if not scope or not isinstance(task,str) or not task.strip() or (
           scope.instruction_hash!=sha256(task.encode()).hexdigest()
           or settings.get("inspection")!=scope.camera):
        raise ValueError("Cannot transfer a task or its camera to another contract")
    flags=dict(settings["policy"])
    if capabilities:
        permitted={"scalar_camera","scalar_shapes","measured_details","required_transit","stall_reserve_s"}
        if not set(capabilities)<=permitted:
            raise ValueError("Additional capabilities outside the shared platform")
        flags.update(capabilities)
    flags.update(COMMON)
    if method in ("srdrone","typefly"):
        return Prepared(method,dict(settings,policy=flags),history,{})
    # These are requirements for this particular calibrated comparison,
    # not new permissions conveyed by the historical estimates.
    if not all(flags.get(k) for k in ("material_schedule","program_calendar","typed_guards",
                                       "require_write","strict_search_history","guarded_departure")):
        raise ValueError("Unsupported controller interface")
    if flags.get("split_survey") or flags.get("width_preference"):
        raise ValueError("Different prompt or unpublished instrument")
    if flags.get("min_rows",0)<4 or not 0<flags.get("compute_ms",0)<=40:
        raise ValueError("Changed evidence support or selection budget")
    streams=history.get("first_streams")
    if not streams or not streams.get("order") or "network" not in streams:
        raise ValueError("No chronological first-stream history")
    costs,flags,stats=prepare_policy(scope.camera,streams["order"],measurements,history,flags)
    flags.update(FEATURES)
    flags.update(REMOVAL[method])
    return Prepared("flexed",dict(settings,policy=flags),costs,stats)
