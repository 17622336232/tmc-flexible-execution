"""Paired support for an explicitly authorized combination of camera roles.

The matching contract includes the exact issued task, ordered view roles,
entry pose and observations already available. Clocks are charged to final
delivery, including recovery and the home obligation. An empty history
never enables a new packet shape.
"""
from dataclasses import dataclass
from math import isfinite
from .experience import Price,Sample,choose,windows


@dataclass(frozen=True)
class Use:
    """Upper resource demand of a suffix through the verified return home."""
    motion: float
    sends: int
    repair: bool=False

    def fits(self,motion,sends,repair):
        return (type(self.motion) in (float,int) and isfinite(self.motion)
                and 0<=self.motion<=motion and type(self.sends) is int and 1<=self.sends<=sends
                and type(self.repair) is bool and (not self.repair or repair is True))


@dataclass(frozen=True)
class Comparison:
    contract: tuple
    layout: str
    reference: Price
    joint: Price
    source_match: bool
    verified: bool
    reference_usage: Use
    joint_usage: Use
    sealed_at: float


def charge(cost,use,limits):
    """Reprice failure at this flight's remaining deadline.

    Verified whole-suffix results are either exact failures or verified
    deliveries. A lost outcome is not a fast failure, and a shorter budget
    cannot turn a censored observation into an established delivery.
    """
    t,m,s,r=limits
    if (not isinstance(cost,Price) or not isinstance(use,Use) or not use.fits(m,s,r)
            or cost.failure_low!=cost.failure_high or cost.failure_high not in (0.,1.)):
        return None
    if cost.failure_high:
        return Price(t,t,1.,1.)
    if 0<cost.lower<=cost.upper<=t:
        return cost
    return None


def evaluate(rows,contract,limits,opt,cutoff=None):
    missing=dict(selected="keep",why="missing-matched-experience")
    if (type(cutoff) not in (float,int) or not isfinite(cutoff) or cutoff<=0
            or len(rows)<opt["min_rows"] or len(limits)!=4
            or any(type(x) not in (float,int) or not isfinite(x) or x<=0 for x in limits[:3])
            or type(limits[2]) is not int or type(limits[3]) is not bool):
        return missing
    observations=[]
    blocks=set()
    for i,r in enumerate(rows):
        if (not isinstance(r,Comparison) or type(r.layout) is not str or not r.layout.strip()
                or r.layout in blocks or r.contract!=contract or r.source_match is not True
                or r.verified is not True or type(r.sealed_at) not in (float,int)
                or not 0<r.sealed_at<cutoff):
            return missing
        blocks.add(r.layout)
        a,b=charge(r.reference,r.reference_usage,limits),charge(r.joint,r.joint_usage,limits)
        if a is None or b is None:
            return missing
        observations.append(Sample(str(i),r.layout,max(a.upper,b.upper),(a,b)))
    groups=windows(observations,n=opt["resamples"],minimum=opt["min_rows"])
    groups["slow-intervention"]=sorted(observations,key=lambda q:-q.outcome[1].upper)[:(len(rows)+3)//4]
    # The reference must not be penalized for uncertainty in issuance.
    return choose("keep",("join",),groups,
                  lambda mode,z:z.outcome[int(mode=="join")],
                  margin=opt["margin"],overhead=opt["compute_ms"]*.001)


def quote(work,options):
    frame=work.frame()
    opt=work.loop.options
    budget=(frame.seconds-opt["compute_ms"]*.001,frame.motion,frame.sends,frame.repair_available)
    prior=work.robot.costs.prior
    history=prior.get("mixed_suffix",())
    if type(history) not in (tuple,list) or any(not isinstance(r,Comparison) for r in history):
        return (),"invalid-comparison-archive",{}
    details={}
    choices=[]
    for g,(_,_,sig) in options.items():
        matched=[r for r in history if isinstance(r,Comparison) and r.contract==sig]
        q=evaluate(matched,sig,budget,opt,prior.get("mixed_cutoff"))
        s=q.get("scores",{}).get("join",{})
        details[" ".join(g)]=dict(rows=len(matched),why=q["why"],**s)
        if q["selected"]=="join":
            choices.append((-s["gain_s"],g))
    if not choices:
        return (),"retain-prior-plan",details
    return min(choices)[1],"paired-suffix",details
