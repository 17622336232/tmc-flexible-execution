"""Continuation after an actual reply, V8 IV–V. No evaluator or model import.

Limited to a qualified deterministic event instrument. The assumptions for
partial primary groups have NOT been established on a live GPT camera.
"""
from collections import Counter
from dataclasses import dataclass,replace
from math import isfinite
from statistics import median
from time import perf_counter

from research.flexed_v8.conditional_choice import Calendar,reserve
from research.flexed_v8.experience import Price,Sample,windows,choose
from research.flexed_v8.panel_timing import typed,valid_shape

SIM_CERT="ideal-primary-1-to-4-no-omission-v1"


@dataclass(frozen=True)
class Receipt:
    site: str
    image: str
    start: float
    written: float
    answered: float

    def visible(self,at,book):
        return (bool(self.image) and self.site in book.facts and self.site in book.rows
                and book.rows[self.site].get("evidence_image_id")==self.image and
                all(isfinite(v) for v in (self.start,self.written,self.answered,at))
                and 0<=self.start<=self.written<=self.answered<=at)


@dataclass(frozen=True)
class Bank:
    blocks: tuple
    single_write: float
    single_residual: float
    without_pair: int


def calibration(series):
    """Estimate only timing from intact instrument series. Preserve block weights."""
    seen=set()
    blocks=[]
    writes=[]
    returns=[]
    for record in series:
        name=record["block"]
        if name in seen:
            raise ValueError("Repeated historical layout")
        seen.add(name)
        left=[s for s in record["each"] if typed(s)]
        right=[s for s in record["together"] if typed(s)]
        if not left or not right or record["disagreement"]:
            continue
        if (any(not valid_shape(x,4,48.) for x in left) or any(not valid_shape(y,1,48.) for y in right)
            or any(x["values"]!=y["values"] for x in left for y in right)):
            continue
        d=[]
        for x in left:
            segments=tuple((u,t-u) for t,u in zip(x["duration"],x["write_s"]))
            for y in right:
                w=y["write_s"][0]
                d.append((segments,(w,y["duration"][0]-w)))
        blocks.append((name,tuple(d)))
        writes.append(median(w for item,h in d for w,r in item))
        returns.append(median(r for item,h in d for w,r in item))
    return Bank(tuple(blocks),median(writes) if writes else 0.,median(returns) if returns else 0.,
                len(seen)-len(blocks))


def score(bank,receipts,legs,settings,*,mode="responsive",instrument=None):
    """Known primary prefix, same mandatory poses and proved common tail.

    On the controlled instrument the final paired observation has zero
    extra failure probability. Without that contract the joint cost and
    quality are unknown; a smaller clock cannot override that veto.
    """
    minimum=settings["min_rows"]
    if (instrument!=SIM_CERT or not receipts or len(receipts) not in (1,2)
        or len(receipts)+len(legs)!=3 or not all(0<d and isfinite(d) for d in legs)
        or len(bank.blocks)<max(minimum,4) or len(set(k for k,v in bank.blocks))!=len(bank.blocks)
        or min(bank.single_write,bank.single_residual)<=0 or mode not in ("responsive","frozen","always")):
        return {"selected":"keep","why":"unqualified","scores":{}}
    if mode=="always":
        return {"selected":"join","why":"intervention-only","scores":{}}
    # Re-evaluate elapsed work as two physical phases. A lengthy upload is
    # nonoverlappable. A long post-write interval may hide the next leg.
    u=median(v.written-v.start for v in receipts)/bank.single_write
    r=median(v.answered-v.written for v in receipts)/bank.single_residual
    if not (isfinite(u) and isfinite(r) and min(u,r)>=0):
        return {"selected":"keep","why":"invalid-phase","scores":{}}
    histories={}
    for alpha in ((0.,) if mode=="frozen" else (.5,1.)):
        wu,wr=1+alpha*(u-1),1+alpha*(r-1)
        bag=[]
        for name,pairs in bank.blocks:
            for index,(measurements,group) in enumerate(pairs):
                def span(times):
                    a,b=times
                    return wu*a+wr*b
                rest=measurements[len(receipts):]
                single=span(rest[-1])+sum(span(q)-min(leg,wr*q[1]) for q,leg in zip(rest[:-1],legs))
                joint=span(group)
                if max(joint,*[span(v) for v in rest])>=settings["service_bound"]:
                    return {"selected":"keep","why":"unknown-tail","scores":{}}
                key="%s/%s/%s"%(alpha,name,index)
                bag.append(Sample(key,name,max(single,joint),(single,joint),weight=1./len(pairs)))
        groups=windows(bag,n=settings["resamples"],minimum=minimum)
        groups["slow-joint"]=sorted(bag,key=lambda x:-x.outcome[1])[:(len(bag)+3)//4]
        histories.update({str(alpha)+k:v for k,v in groups.items()})
    def price(which,x):
        cost=x.outcome[int(which=="join")]
        return Price(cost,cost)
    choice=choose("keep",("join",),histories,price,margin=settings["margin"],
                  overhead=settings["compute_ms"]*.001)
    return dict(choice,write_ratio=u,residual_ratio=r)


def equal_suffix(base,alternative,facts,delayed,group):
    """Show that no release, question, follow-up order or terminal is lost."""
    a,b=set(),set()
    for w in base.active_bits(facts):
        old=base.route(facts,w,delayed)
        new=alternative.route(facts,w,delayed)
        n=len(group)
        if old[:n]!=tuple((k,) for k in group) or new!=(group,)+old[n:]:
            return None
        a.add(old)
        b.add(new)
    return (a,b) if a and b else None


def consider(work,seen,bank,mode,instrument,now):
    """The ordinary loop rechecks permissions, poses, exposure and return."""
    start=perf_counter()
    if instrument!=SIM_CERT or not seen or len(seen)>2:
        return None
    loop,r,b=work.loop,work.robot,work.book
    opt=loop.options
    scope=r.timing_scope
    if (not scope or not scope.combine or not scope.defer or not scope.parallel
        or not work.plan or not work.valid() or not scope.applies(work.bound_task,r)
        or not work.priced or loop.method!="flexed" or not opt.get("typed_camera")
        or opt.get("disable_grouping") or opt.get("disable_experience") or opt.get("disable_defer")
        or work.saved or work.historical or work.attached_group or loop.releases or work.question_order
        or b.conflict or b.violations or r.pending_confirmation):
        return None
    p=work.plan
    before=dict(b.facts)
    here=work.frame()
    confirmed=tuple(v.site for v in seen)
    remaining=p.order[len(seen):]
    if (p.batch or p.priority or p.immediate_follow or p.split_at or p.named or not p.finish
        or not p.width_implicit or len(p.order)!=4 or p.combine_follow or not p.delay
        or not all(k.startswith("S") for k in p.order)
        or confirmed!=p.order[:len(seen)] or set(confirmed)!=set(before)
        or set(confirmed)!=set(b.rows) or len({s.image for s in seen})!=len(seen)
        or not all(v.visible(now,b) for v in seen)
        or any(s.answered>t.start for s,t in zip(seen,seen[1:]))
        or not set(remaining)<={v.name for v in b.outstanding}
        or not all(b.permits(k) and r.may_capture(k) for k in remaining)
        or here.pending or here.at!=remaining[0] or p.next(before,work.delayed)!=(here.at,)):
        return None
    limit=start+opt["compute_ms"]*.001
    alternate=replace(p,batch=True)
    suffix=equal_suffix(p,alternate,before,work.delayed,remaining)
    if not suffix:
        return None
    room=replace(here,seconds=here.seconds-opt["compute_ms"]*.001)
    edges={}
    guards=[reserve(t,room,r.flight.goals,opt,legs=edges,until=limit) for t in suffix]
    if not all(g["ok"] for g in guards):
        return {"selected":"keep","why":"joint-limit"}
    cal=Calendar(p,b.schema,here,r.costs,opt,0.)
    legs=tuple(cal.move(a,c)+cal.shot for a,c in zip(remaining,remaining[1:]))
    pick=score(bank,seen,legs,opt,mode=mode,instrument=instrument)
    if perf_counter()>=limit:
        pick.update(selected="keep",why="calculation-limit")
    if pick["selected"]=="join":
        current=work.frame()
        if (not work.valid() or work.plan!=p or dict(b.facts)!=before or current.pending
            or current.at!=here.at or current.motion!=here.motion or current.sends!=here.sends
            or current.repair_available!=here.repair_available
            or current.seconds<=max(g["seconds"] for g in guards)
            or not all(b.permits(k) and r.may_capture(k) for k in remaining)
            or alternate.next(before,work.delayed)!=remaining or perf_counter()>=limit):
            pick.update(selected="keep",why="changed-or-late")
        else:
            work.plan=alternate
    return dict(pick,issued=remaining,reference=guards[0],proof=guards[1],
                visible=confirmed,legs=legs,layout_count=len(bank.blocks))
