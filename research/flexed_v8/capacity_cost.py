"""Finite, non-clairvoyant two-part schedules at a single-camera limit.

A response can release a duty. A pending primary never supplies a field.
The upper-bound simulator passes observations only at the receipt boundary.
Calendar units are seconds. Write time and controller overhead cannot overlap
with the flight they authorize. No model or camera is invoked here.
"""
from dataclasses import dataclass
from math import isfinite

from .dual_sensor import opposite


@dataclass(frozen=True)
class Service:
    seconds: float
    write: float

    def __post_init__(self):
        if not 0<=self.write<=self.seconds or not 0<self.seconds<=48:
            raise ValueError("Out-of-contract camera service")


@dataclass(frozen=True)
class RowClock:
    legs: dict
    stops: frozenset
    photos: dict
    services: dict
    setup: float=6.
    fee: float=.0

    def move(self,a,b):
        return self.legs[a,b] if a!=b else 0.

    def readable(self,group):
        sides="".join(sorted({k[0] for k in group}))
        return self.services[sides,len(group)]


@dataclass(frozen=True)
class Job:
    order: tuple
    cut: int
    capacity: int
    early: bool
    collective: bool=False

    def __post_init__(self):
        if (not 1<=self.cut<len(self.order) or not 2<=self.capacity<=4
                or max(self.cut,len(self.order)-self.cut)>self.capacity
                or len(set(self.order))!=len(self.order) or self.early and self.collective
                or any(not k.startswith("S") for k in self.order)):
            raise ValueError("Not a legal two-part primary sweep")

    @property
    def head(self):
        return self.order[:self.cut]

    @property
    def tail(self):
        return self.order[self.cut:]

    def due(self,known):
        """Only actually returned booleans, in the same reverse sweep as the reference."""
        if not set(known)<=set(self.order) or any(type(v) is not bool for v in known.values()):
            raise ValueError("Unbound survey fact")
        if self.collective and len(known)!=len(self.order):
            return ()
        return tuple(opposite(k) for k in reversed(self.order) if known.get(k) is True)


@dataclass(frozen=True)
class Edit:
    kind: str
    early: tuple=()
    target: str=""

    @property
    def label(self):
        return self.kind+("-"+str(len(self.early)) if self.early else "")


def choices(job,known,here,stops):
    """Alternatives are generated from an observed prefix, never a future mask."""
    permitted=(job.head[-1],job.tail[0])+((opposite(job.head[-1]),) if job.early else ())
    if set(known)!=set(job.head) or here not in permitted:
        raise ValueError("Not a first-receipt state")
    due=job.due(known)
    yield Edit("W")
    target=opposite(job.tail[-1])
    if job.early and (job.tail[-1],target) in stops:
        yield Edit("P",target=target)
    if due and (job.tail[-1],due[0]) in stops:
        yield Edit("G",target=due[0])
    for k in range(1,min(len(due),job.capacity)+1):
        take=due[:k]
        if k+len(job.tail)<=job.capacity:
            yield Edit("combine",take)
        yield Edit("separate",take)


class Route:
    """One moving body and one service slot including submission."""
    def __init__(self,clock):
        self.clock=clock
        self.now=clock.setup+clock.photos["H"]
        self.at="H"
        self.shot=False
        self.calls=1
        self.travel=0.
        self.capture=clock.photos["H"]
        self.wait=clock.setup
        self.overlap=0.
        self.used=0
        self.sequence=[]

    def visit(self,k,picture=True):
        if self.at!=k:
            leg=self.clock.move(self.at,k)
            if not isfinite(leg) or leg<=0:
                raise ValueError("Unknown trip")
            self.travel+=leg
            self.now+=leg
            self.shot=False
            self.at=k
        if picture and not self.shot:
            self.now+=self.clock.photos[k]
            self.capture+=self.clock.photos[k]
            self.shot=True

    def read(self,group,advance=""):
        if not group or len(set(group))!=len(group):
            raise ValueError("Empty or duplicate packet")
        for k in group:
            self.visit(k)
        self.sequence.append(tuple(group))
        request=self.clock.readable(group)
        self.calls+=1
        return self.in_flight(request,advance)

    def in_flight(self,request,advance=""):
        end=self.now+request.seconds
        mark=self.now
        if advance and (self.at,advance) in self.clock.stops and request.seconds>request.write+self.clock.fee:
            self.now+=request.write+self.clock.fee
            start=self.now
            self.visit(advance,False)
            if self.now<end:
                self.visit(advance)
            self.overlap+=min(self.now,end)-start
            self.wait+=request.write+max(end-self.now,0.)
            self.now=max(self.now,end)
            return True
        self.wait+=request.seconds
        self.now=end
        return False


def head(job,clock,lead="G"):
    route=Route(clock)
    if lead not in ("W","P","G") or lead=="P" and not job.early:
        raise ValueError("First pre-collection not permitted")
    next_site={"W":"","G":job.tail[0],"P":opposite(job.head[-1])}[lead]
    route.read(job.head,next_site)
    return route


def programs(job,visible,clock):
    prefix=head(job,clock)
    return tuple(choices(job,visible,prefix.at,clock.stops))


def finish(job,route,visible,edit,remainder,*,detail_width=None,restore=False,dispatch=None):
    """Evaluate an already chosen program. No action may branch before its receipt."""
    if (set(visible)!=set(job.head) or not set(edit.early)<=set(job.due(visible))
            or edit not in choices(job,visible,route.at,route.clock.stops)):
        raise ValueError("Question is not yet permitted")
    width=job.capacity if detail_width is None else detail_width
    if not 1<=width<=job.capacity:
        raise ValueError("Invalid detail width")
    if edit.kind=="separate":
        # Use the next unobserved front during this known recheck.
        route.read(edit.early,job.tail[0])
    batch=job.tail
    if edit.kind=="combine":
        # If a real picture has already been taken, put it first. Prepending
        # a detour and losing that source is never counted as evidence reuse.
        batch=((batch[0],)+edit.early+batch[1:] if route.at==batch[0] and route.shot
               else edit.early+batch)
    if len(batch)>job.capacity:
        raise ValueError("Capacity exceeded")
    target=edit.target
    if dispatch:
        if (edit.target or dispatch.early or not dispatch.target or dispatch.target in edit.early
                or dispatch.kind not in ("P","G")
                or dispatch.kind=="G" and dispatch.target not in job.due(visible)
                or dispatch.kind=="P" and (not job.early or dispatch.target!=opposite(job.tail[-1]))):
            raise ValueError("Unknown continuation")
        target=dispatch.target
    moved=route.read(batch,target)
    # Only here does the second answer become observable.
    if set(remainder)!=set(job.order if job.collective else job.tail):
        raise ValueError("Incomplete second receipt")
    known=dict(visible,**remainder)
    due=[d for d in job.due(known) if d not in edit.early]
    return return_path(route,job.tail[-1],due,width,target if moved else "",restore,
                       set(job.order)|set(job.due(known)))


def return_path(route,origin,due,width,target="",restore=False,required=None):
    if target:
        if target in due:
            due.remove(target)
            due.insert(0,target)
            route.used=int(route.shot)
        elif restore:
            # Conservative legacy sensitivity only. The live material
            # receiver normally continues from its observed position.
            route.visit(origin,False)
    while due:
        group=due[:width]
        due=due[width:]
        route.read(group,due[0] if due else "")
    route.visit("H",False)
    delivered=[k for q in route.sequence for k in q]
    if (required is not None and set(delivered)!=required or len(delivered)!=len(set(delivered))
            or route.calls>14 or route.travel>240 or route.now>720):
        raise ValueError("Unexpected work or out-of-budget continuation")
    return route


def evaluate(job,clock,visible,edit,remainder,*,lead="G",**kwargs):
    current=head(job,clock,lead)
    return finish(job,current,visible,edit,remainder,**kwargs)
