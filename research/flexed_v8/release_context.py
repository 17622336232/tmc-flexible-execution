"""Out-of-time measurement calibration. This module grants NO authority.

A first instrument may see the full instruction. Two rows that count the
same objects can differ in when a second observation may be requested.
Leave failed first exchanges in their original layout and question shape.
"""
from dataclasses import dataclass
from math import isfinite
from statistics import mean

from .panel_timing import typed,valid_shape,service_span

MODELS=("field","release","recent")


def gate(sensor):
    if getattr(sensor,"single_target",False):
        raise ValueError("A first-hit job cannot be priced like four obligatory measurements")
    if getattr(sensor,"pair_sources",False):
        return "independent"
    if sensor.collective:
        return "row"
    return "local" if getattr(sensor,"precollect",False) else "returned"


@dataclass(frozen=True)
class Observation:
    position: int
    field: str
    release: str
    kind: str
    samples: int
    refused: int
    wall: tuple
    visible: tuple
    unmatched: int

    @property
    def failure(self):
        return self.refused/self.samples

    def time(self,attr):
        a=getattr(self,attr)
        return mean(a) if a else None


def measure(order,sensor,row,legs):
    if (row["field"]!=sensor.name("S1") or len(legs)!=3
            or not all(isfinite(x) and x>0 for x in legs)):
        raise ValueError("Wrong observation role or station support")
    for name in ("each","together"):
        series=[s for s in row[name] if typed(s)]
        if not series:
            continue
        wall=[]
        residual=[]
        for s in series:
            if s["status"]!="complete":
                continue
            if not valid_shape(s,4 if name=="each" else 1,48.):
                raise ValueError("Unknown latency of a purportedly measured service")
            wall.append(sum(s["duration"]))
            residual.append(service_span(s,legs if name=="each" else ()))
        yield Observation(order,row["field"],gate(sensor),name,len(series),len(series)-len(wall),
                          tuple(wall),tuple(residual),len(row[name])-len(series))


def predict(history,target,policy,minimum=4):
    """The target is a descriptor only; never read a target time or an outcome."""
    if policy not in MODELS or minimum<4:
        raise ValueError("Invalid support threshold or model")
    indices=[(x.position,x.kind) for x in history]
    if len(indices)!=len(set(indices)) or any(i>=target.position for i,_ in indices):
        raise ValueError("Repeated or future layout in historical window")
    selected=sorted((s for s in history if s.field==target.field and s.kind==target.kind
                     and (policy=="field" or s.release==target.release)),key=lambda x:x.position)
    if policy=="recent":
        selected=selected[-4:]
    valid=[s for s in selected if s.wall]
    return dict(blocks=len(selected),timed=len(valid),
                failed_blocks=sum(s.refused>0 for s in selected),
                risk=mean(s.failure for s in selected) if len(selected)>=minimum else None,
                wall=mean(s.time("wall") for s in valid) if len(valid)>=minimum else None,
                visible=mean(s.time("visible") for s in valid) if len(valid)>=minimum else None)


def comparisons(history,targets):
    if not targets or history and min(x.position for x in targets)<=max(x.position for x in history):
        raise ValueError("The entire evaluated block must be later")
    for x in targets:
        guesses={method:predict(history,x,method) for method in MODELS}
        for method,guess in guesses.items():
            result=dict(position=x.position,field=x.field,release=x.release,kind=x.kind,model=method,
                        samples=x.samples,refused=x.refused,**guess)
            for attr in ("risk","wall","visible"):
                truth=x.failure if attr=="risk" else x.time(attr)
                value=guess[attr]
                err=None if truth is None or value is None else abs(truth-value)
                # Report layout-mean Brier for the actual binary events, not
                # the squared error against their average when there are ties.
                if attr=="risk" and err is not None:
                    err=truth*(1.-value)**2+(1.-truth)*value**2
                result["observed_"+attr]=truth
                result["loss_"+attr]=err
                result["shared_"+attr]=truth is not None and all(g[attr] is not None for g in guesses.values())
            yield result
