"""Two complete, contingent programs quoted against the same original GPT work.

The public policy API accepts no job id, scoring mask, phase or future event.
A table is usable ONLY on the deterministic sensor model it was fitted on.
"""
from dataclasses import dataclass,replace
from hashlib import sha256
from json import dumps
from math import isfinite,fsum
from time import perf_counter
from research.flexed_v8 import panel_timing as pt
from research.flexed_v8.experience import Sample,Price,windows,choose

INSTRUMENT="event-camera-v8-correct-primary-single-or-four"
ARMS=("stream","survey")


@dataclass(frozen=True)
class Profile:
    contract: str
    scope: str
    gains: tuple
    source_count: int
    clock_count: int


def binding(p,scope,opt,goals):
    job=tuple(sorted((k,str(v)) for k,v in vars(p).items() if k!="epoch"))
    body=[(k,repr(v)) for k,v in sorted(goals.items())]
    caps=tuple(str(getattr(scope,k)) for k in ("instruction_hash","parallel","combine","defer",
                                              "independent_follow","reusable","camera"))
    knobs=tuple((k,opt.get(k)) for k in ("compute_ms","min_rows","margin","move_bound","photo_bound",
                 "service_bound","home_bound","check_bound","return_sweep","frame_rejoin",
                 "require_write","disable_forward","disable_material","disable_defer"))
    return sha256(dumps([job,caps,body,knobs],sort_keys=True,allow_nan=False).encode()).hexdigest()


def rate(samples,minimum,resamples):
    """Equal-mass historical clusters. Crosses are never additional votes."""
    if len(samples)<minimum or len({s.block for s in samples})!=len(samples):
        return {}
    groups=windows(samples,n=resamples,minimum=minimum)
    groups["slow-survey"]=sorted(samples,key=lambda x:-x.outcome[1].upper)[:(len(samples)+3)//4]
    return groups


def fit(contract,paired,*,minimum=4,resamples=16):
    """Fit on paired costs from complete historical programs.

    Each tuple holds a historical duty source, a clock source and two
    complete event-camera costs (including the cap on failures).
    """
    grid={}
    for row,clock,a,b in paired:
        if (row,clock) in grid or not all(isinstance(x,Price) for x in (a,b)):
            raise ValueError("Repeated or unsupported calibration cell")
        grid[row,clock]=(a,b)
    rows=sorted({i for i,j in grid})
    clocks=sorted({j for i,j in grid})
    if (not contract or minimum<4 or min(len(rows),len(clocks))<minimum or
            len(grid)!=len(rows)*len(clocks)):
        return None
    def marginal(tag,keys,values):
        data=[]
        for k in keys:
            samples=values(k)
            q=tuple(average(z[h] for z in samples) for h in range(2))
            token=tag+str(k)
            data.append(Sample(token,token,max(p.upper for p in q),q))
        return {tag+t:v for t,v in rate(data,minimum,resamples).items()}
    g=marginal("duty",rows,lambda i:[grid[i,j] for j in clocks])
    g.update(marginal("clock",clocks,lambda j:[grid[i,j] for i in rows]))
    estimates=tuple((k,average(x.outcome[0] for x in samples),average(x.outcome[1] for x in samples))
                    for k,samples in sorted(g.items()))
    return Profile(contract,INSTRUMENT,estimates,len(rows),len(clocks))


def average(values):
    items=list(values)
    if not items:
        raise ValueError("Empty block")
    return Price(*(fsum(getattr(x,key) for x in items)/len(items)
                   for key in ("lower","upper","failure_low","failure_high")))


def vote(profile,tag,opt,*,instrument=None):
    conservative={"selected":"stream","why":"no-matched-costs","scores":{}}
    if (instrument!=INSTRUMENT or not isinstance(profile,Profile) or profile.scope!=instrument
        or profile.contract!=tag or min(profile.source_count,profile.clock_count)<max(opt["min_rows"],4)
        or not profile.gains or not {k[:4] for k,a,b in profile.gains}>={"duty","cloc"}):
        return conservative
    bag={k:[Sample(k,k,max(a.upper,b.upper),(a,b))] for k,a,b in profile.gains}
    if len(bag)!=len(profile.gains):
        return conservative
    return choose("stream",("survey",),bag,lambda mode,s:s.outcome[ARMS.index(mode)],
                  margin=opt["margin"],overhead=opt["compute_ms"]*.001)


def quote(p,f,s,c,o,scope,*,delayed=False,profile=None,intervention=None,instrument=None):
    """A cost comparison alone never authorizes taking or reading a photo."""
    start=perf_counter()
    slack=o["compute_ms"]*.001
    deadline=start+slack
    q=dict(preferred="together" if p.batch else "each",selected="together" if p.batch else "each",
           changed=False,estimator="paired-end-to-end")
    def finish(why):
        q.update(why=why,compute_s=perf_counter()-start)
        if perf_counter()>=deadline:
            q.update(changed=False,selected=q["preferred"],why="calculation-limit")
            q.pop("return_order",None)
        return q
    if (instrument!=INSTRUMENT or not scope or scope.camera!=s or not p.width_implicit
        or not p.advance or not p.delay or not scope.independent_follow or delayed or p.batch
        or p.priority or p.combine_follow or p.named or p.immediate_follow or p.split_at
        or not scope.parallel or not scope.defer or not scope.combine or not o.get("require_write")
        or o.get("disable_experience") or o.get("disable_grouping") or o.get("disable_defer")
        or not pt.checks(p,s,o,scope,f) or not c.shots or not 0<slack<=.040 or o["min_rows"]<4
        or o["margin"]<.25):
        return finish("preserve")
    tag=binding(p,scope,o,c.goals)
    q["signature"]=tag
    if intervention is not None and intervention not in ARMS:
        raise ValueError("Unsupported intervention")
    # Both can follow the same original delegation. No outcome restriction
    # is inferred from the empirical distribution or the presence of ties.
    worlds=list(p.active_bits({}))
    room=replace(f,seconds=f.seconds-slack)
    edges={}
    cal=pt.Calendar(p,s,f,c,o,0.)
    try:
        sweep,proof=pt.order_for_both(p,cal,worlds,room,edges,deadline)
        other=replace(sweep,batch=True)
        plain=set()
        delayed_routes=set()
        all_at_once=set()
        for w in worlds:
            left=p.route({},w,False)
            merged,stream=pt.common_phase(sweep,other,w,cal)
            if sorted(left)!=sorted(stream):
                return finish("changed-duties")
            plain.add(left)
            delayed_routes.add(stream)
            all_at_once.add(merged)
        guards=[pt.reserve(t,room,c.goals,o,until=deadline,legs=edges)
                for t in (plain,delayed_routes,all_at_once)]
    except (ValueError,TimeoutError):
        return finish("missing-proof")
    q.update(reference=guards[0],stream=guards[1],proof=guards[2],branches=len(worlds))
    if not all(x["ok"] for x in guards):
        return finish("joint-limit")
    if intervention:
        result={"selected":intervention,"why":"paired-control","scores":{}}
    else:
        result=vote(profile,tag,o,instrument=instrument)
    q.update(scores=result["scores"],program=result["selected"])
    if result["selected"]=="survey":
        q.update(selected="together",changed=True)
        if sweep.follow!=p.follow:
            if not proof.get("dominates") or not proof["proof"]["ok"] or not p.follow_open:
                raise ValueError("Unproved change in visit order")
            q["return_order"]=sweep.follow
    return finish(result["why"])
