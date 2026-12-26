"""What can actually be learned from a lost service slot?

A pre-write network outage is not an observed negative label. A shared
shock can hit either method. These scenarios are deliberately sensitivity
models. No slot tape may be used to choose a real starting time.
"""
from math import isfinite
from .experience import Price


def issue_class(call):
    c=call["connection_phase_seconds"]
    err=call.get("error") or {}
    if ("connecting" in c and "tcp" not in c and "tls" not in c and "submitted" not in c
            and err.get("code")=="timeout" and err.get("status") is None):
        return "no-connection"
    if "submitted" not in c:
        return "unknown-write"
    if err:
        return "failed-after-write"
    return "returned"


def survival(pattern,calls,*,width=6):
    """Finite cyclic origins, fixed block origins, persistent and iid extremes.

    Pattern is 1 for *missing* transport. All starts are used, including
    starts in the middle of a burst. Repeated occurrences in the same
    trajectory do not count as multiple failures of that trajectory.
    """
    size=len(pattern)
    if (not size or type(calls) is not int or not 0<=calls<=size or
            type(width) is not int or not 0<width<=size or size%width or
            any(type(x) is not bool for x in pattern)):
        raise ValueError("Invalid service exposure model")
    seen=[not any(pattern[(i+j)%size] for j in range(calls)) for i in range(size)]
    good=sum(not o for o in pattern)/size
    return dict(none=1.,cyclic=sum(seen)/size,block=sum(seen[::width])/(size//width),
                episode=good if calls else 1.,independent=good**calls,
                arbitrary_low=max(0.,1.-calls*(1.-good)) if calls else 1.)


def partial(conditional,success,horizon=720.):
    """A fixed successful continuation, or a fully unidentified continuation.

    With no valid service shape, an optimistic zero is only the mathematical
    lower endpoint. A controller must charge the candidate its upper endpoint.
    """
    if not (isfinite(horizon) and horizon>0 and 0.<=success<=1.):
        raise ValueError("Invalid service bounds")
    risk=1.-success
    if conditional is None:
        return Price(risk*horizon,horizon,risk,1.)
    if not (0.<=conditional<=horizon):
        raise ValueError("Unbounded or failed continuation")
    expected=conditional*success+risk*horizon
    return Price(expected,expected,risk,risk)
