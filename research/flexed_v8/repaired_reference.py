"""Use observed clocks from an interrupted reference only as a downside stress.

An additional witness on an unpaired layout cannot alter the paired data,
the count of supporting layouts or the live receiver. A missed submission,
a changed source, a conflicting correction or a different context gives no
witness. The physical verifier retains all the original failed services.
"""
from dataclasses import dataclass
from hashlib import sha256
from json import dumps
from math import isfinite

from .mobile_baselines import read_instruction


def signature(schema):
    return sha256(read_instruction(schema).encode()).hexdigest()


def canonical(v):
    return sha256(dumps(v,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


@dataclass(frozen=True)
class Reference:
    block: str
    field: str
    instruction: str
    order: tuple
    prefix: str
    first: tuple
    resolved: tuple
    clocks: tuple
    writes: tuple
    sources: tuple
    readings: tuple
    extra: tuple
    original_calls: int


def bound(row,index,schema,plan,limit):
    w=row.get("recovered_reference",{}).get(index)
    if (not isinstance(w,Reference) or row["together"] or row["disagreement"]
            or w.block!=row["block"] or w.field!=row["field"] or w.instruction!=signature(schema)
            or w.order!=plan.order or not plan.finish or plan.named
            or len(w.order)!=4 or len(set(w.order))!=4 or w.field!=schema.name(w.order[0])
            or not all(k.startswith("S") for k in w.order) or index>=len(row["each"])
            or index<0):
        return None
    s=row["each"][index]
    size=len(s["duration"])
    if (s["status"]!="unresolved" or s["scope"]!="instrument" or not 1<=size<=4
            or len(s["observations"])!=size or len(s["write_s"])!=size or s["values"]
            or w.prefix!=canonical(s)
            or any(len(x)!=4 for x in (w.first,w.resolved,w.clocks,w.writes,w.sources,w.readings))
            or w.clocks[:size]!=tuple(s["duration"]) or w.writes[:size]!=tuple(s["write_s"])
            or not w.extra or any(type(t) not in (int,float) or not isfinite(t) or t<=0 for t in w.extra)
            or w.first[0]!=2 or w.original_calls!=4+len(w.extra)
            or len(set(w.sources))!=4 or not all(type(k) is str and len(k)==64 and
               all(c in "0123456789abcdef" for c in k) for k in w.sources)
            or any(type(t) not in (int,float) or not isfinite(t) for t in w.writes+w.clocks)
            or any(not 0<=u<t<=limit for u,t in zip(w.writes,w.clocks))
            or any(type(j) is not int for j in w.first+w.resolved)
            or any(not i<=j<end for i,j,end in zip(w.first,w.resolved,w.first[1:]+(w.original_calls+2,)))
            or any((i==size-1)!=(j>k) for i,(k,j) in enumerate(zip(w.first,w.resolved)))):
        return None
    for i,q in enumerate(s["observations"]):
        if q["scope"]!="instrument":
            return None
        if i==size-1:
            if q["status"]!="unresolved" or q["outcome"]:
                return None
        elif q["status"]!="complete" or canonical(q["outcome"])!=canonical([w.readings[i]]):
            return None
    if (w.field=="reading" and not all(type(v) is bool for v in w.readings)
            or w.field!="reading" and not all(schema.valid(w.field,x) for x in w.readings)):
        return None
    # This object is deliberately NOT a valid_shape(...). It may be used
    # for only the additional unpaired, downside-only stress.
    return dict(status="reference-bound",duration=w.clocks,write_s=w.writes,values=w.readings,
                recovered_s=sum(w.extra))
