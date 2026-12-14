"""Counterfactual action clocks on a separately permitted local close-up.

Nothing here grants execution, inspects raw truth, or predicts a time from
the pending request's eventual result. Only pricing samples contain outcomes.
"""
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from statistics import mean

MODES=("approach","store")


@dataclass(frozen=True)
class Prefix:
    width:int
    occupied:bool
    permission:bool

    def __post_init__(self):
        if type(self.width) is not int or self.width not in (1,2,3):
            raise ValueError("Unsupported front request")
        if type(self.occupied) is not bool or type(self.permission) is not bool:
            raise ValueError("Explicit local acquisition permission required")


@dataclass(frozen=True)
class After:
    left:float                   # From dispatch or after prepaid S spare
    move:float                   # Matched D leg on hit, measured proxy otherwise
    shutter:float
    restore:float                # Conditional rejoin charge if evaluated
    displaced:float
    direct:bool
    settled:bool

    def __post_init__(self):
        if (any(not isfinite(v) or v<0 for v in
              (self.left,self.move,self.shutter,self.restore,self.displaced))
                or min(self.move,self.shutter)<=0 or self.displaced>self.left+1e-6
                or self.direct and (self.displaced>0 or not self.settled)):
            raise ValueError("Unsupported alignment at the tentative close-up")


def price(x,mode,fee=.04):
    """Positive is a reduction. The same ID service and all later calls remain.

    Local decision overhead is conservatively debited once, even if hidden.
    A shutter may start only if the return is still pending on arrival.
    On any other instruction the old continuation has to be rejoined.
    """
    if mode not in MODES or not isfinite(fee) or fee<0:
        raise ValueError("Unsupported treatment")
    if not x.settled:
        return dict(gain=0.,shot=False,extra=0.,blocked=False,interrupted=True)
    if x.left<=fee:
        return dict(gain=-fee,shot=False,extra=0.,blocked=True,interrupted=False)
    shot=mode=="store" and x.move+fee<x.left
    length=x.move+(x.shutter if shot else 0.)
    if x.direct:
        gross=min(x.left,length)
        loss=0.
    else:
        gross=0.
        loss=max(0.,length-x.left)+x.restore+x.displaced
    return dict(gain=gross-loss-fee,shot=shot,extra=loss,blocked=False,interrupted=False)


def choose(prefix,training,*,margin=.25,minimum=4,fee=.04):
    """Select with other layouts only, retaining missing returns and full costs.

    The fitting target is local reconnection with the same route and calls,
    not the hidden condition. No training example receives a substitution
    for an unseen response. A width without independent support abstains.
    """
    answer=dict(selected="existing",charge=0.,purpose="timing-opportunity")
    if not prefix.permission:
        return dict(answer,why="strict")
    if prefix.occupied:
        return dict(answer,why="committed")
    if minimum<2 or not isfinite(margin) or margin<0:
        raise ValueError("Invalid decision settings")
    clocks=defaultdict(list)
    for group,observed,after in training:
        if observed==prefix:
            clocks[group].append(after)
    answer.update(layouts=len(clocks),sources=sum(map(len,clocks.values())),charge=fee)
    if len(clocks)<minimum:
        return dict(answer,why="insufficient-support")
    estimates={}
    for mode in MODES:
        per=[mean(price(x,mode,fee=fee)["gain"] for x in group) for group in clocks.values()]
        estimates[mode]=(sum(per)-max(per))/(len(per)-1)
    best=max(MODES,key=estimates.get)
    if estimates[best]>margin:
        return dict(answer,selected=best,why="conditional-clock",estimates=estimates)
    return dict(answer,why="no-margin",estimates=estimates)
