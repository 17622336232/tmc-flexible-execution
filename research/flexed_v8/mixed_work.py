"""Join outstanding primary observations to *already released* work.

A photo at the same physical object is eligible before its primary
answer only when the observation contract explicitly permits both roles
independently. Every certificate is calculated on the original state.
"""
from dataclasses import dataclass,fields,replace
from hashlib import sha256
from json import dumps
from math import isfinite
from time import perf_counter

from .conditional_choice import reserve
from .dual_sensor import PairLedger,TwoViews,opposite
from .inspection import Inspection
from .observed_work import ObservedPlan


@dataclass(frozen=True)
class MixedPlan(ObservedPlan):
    bundle: tuple=()
    visible: tuple=()
    when_delayed: bool=False

    def next(self,facts,delayed=False):
        primary=super().next(facts,delayed)
        if (self.bundle and delayed==self.when_delayed and primary==self.bundle[:1]
                and tuple(sorted(facts.items()))==self.visible):
            return self.bundle
        return primary


def group_plan(plan,facts,delayed,group):
    base={f.name:getattr(plan,f.name) for f in fields(ObservedPlan) if hasattr(plan,f.name)}
    return MixedPlan(**base,bundle=group,visible=tuple(sorted(facts.items())),when_delayed=delayed)


def discover(plan,book,scope,here,delayed,*,remaining=False):
    """Enumerate ordinary leading actions, not a preselected positive site."""
    schema=book.schema
    known=book.facts
    if (not scope or not scope.combine or not scope.defer or not scope.independent_follow
            or scope.camera!=schema or not plan or not plan.finish or not plan.delay
            or plan.batch or plan.combine_follow or plan.split_at or plan.priority
            or plan.immediate_follow or not plan.width_implicit or not plan.follow_open
            or plan.collective or plan.epoch!=book.epoch or book.conflict or book.violations
            or plan.next(known,delayed)!=(here,) or here in known
            or len(plan.order)!=len(plan.follow) or not set(plan.order)
            or len(set(plan.order))!=len(plan.order) or not set(plan.order)<=set(book.sites)
            or set(map(opposite,plan.order))!=set(plan.follow)
            or any(not k.startswith("S") for k in plan.order)):
        return ()
    free=isinstance(schema,TwoViews) and isinstance(book,PairLedger) and not plan.gated
    gated=(isinstance(schema,Inspection) and not isinstance(book,PairLedger) and plan.gated
           and not plan.named and not schema.collective)
    if not (free or gated):
        return ()
    ids=set()
    for key,row in book.rows.items():
        token=row.get("evidence_image_id")
        parsed=schema.fields(row,book.sites)
        if (type(token) is not str or not token or token in ids or len(parsed)!=1
                or parsed[0][0]!=key or key not in known):
            return ()
        ids.add(token)
        if gated and key.startswith("S") and known[key] is True:
            t=book.released.get(key)
            if type(t) not in (int,float) or not isfinite(t) or t<0:
                return ()
    initial=tuple(k for k in plan.order if k not in known and book.permits(k))
    active={q.name for q in book.outstanding}
    required=tuple(k for k in plan.follow if k not in known and k in active
                   and known.get(opposite(k)) is True and book.permits(k))
    options=[]
    if (remaining and not plan.named and known and here in initial
            and initial[0]==here and set(initial)<=active):
        # Once an answer has actually arrived, preserve the completed
        # prefix and consider shortening the *remaining* critical path.
        for end in range(2,min(4,len(initial))+1):
            options.append(initial[:end])
    if free and here in initial and opposite(here) not in known and book.permits(opposite(here)):
        # A real search can miss. Only this unresolved station's partner,
        # never a speculative second identity, is offered in the same read.
        options.append((here,opposite(here)))
    if not plan.named and required and initial:
        # Honor the user's first operation. Other already granted jobs
        # can follow the physical sweep without unasked guesses. Include
        # both the shortest cross-role pair and every longer legal prefix.
        for count in range(1,min(3,len(initial))+1):
            for extra in range(1,min(4-count,len(required))+1):
                a,b=initial[:count],required[:extra]
                seq=b+a if here in required else a+b
                if seq[0]==here:
                    options.append(seq)
    return tuple(dict.fromkeys(options))


def identity(plan,book,scope,group,delayed,*,held=False):
    """Index by *ordered* role, template, visible stage and physical position."""
    schema=book.schema
    roles=tuple((q[0],schema.name(q),"live" if q==group[-1] else "stored") for q in group)
    before=sha256(dumps(book.measurements,sort_keys=True,allow_nan=False).encode()).hexdigest()
    from .mobile_baselines import read_instruction
    prompt=sha256(read_instruction(schema).encode()).hexdigest()
    return (scope.instruction_hash,prompt,roles,tuple(group),before,plan.order,plan.follow,
            bool(delayed),plan.named,bool(scope.parallel),bool(held),plan.advance,
            plan.filters,plan.gated,scope.camera,scope.reusable)


def changes(plan,facts,delayed,group,one,other,independent):
    """For each outcome prove identical duties, except one lawful search photo."""
    for a,b in zip(one,other):
        if b[0]!=group:
            return False
        existing=[v for t in a for v in t]
        actual=[v for t in b for v in t]
        add=set(actual)-set(existing)
        if (len(actual)!=len(set(actual)) or set(existing)-set(actual)
                or add and (not independent or group!=(group[0],opposite(group[0]))
                            or add!={group[1]})):
            return False
    return True


def execution_key(work,plan,group):
    """Both arms matter, including the instrument a singleton would use."""
    r,loop=work.robot,work.loop
    core=identity(plan,work.book,r.timing_scope,group,work.delayed,held=bool(loop.held))
    options=tuple((k,repr(v)) for k,v in sorted(loop.options.items()))
    geometry=sha256(dumps(r.flight.goals,sort_keys=True,allow_nan=False).encode()).hexdigest()
    sensor=(r.dual_reader,r.typed_camera,r.scalar_camera,tuple(r.scalar_shapes or ()),r.camera_order)
    return core+("suffix-v2",geometry,loop.method,sensor,options)


def alternatives(work,frame,until):
    book,p,loop=work.book,work.plan,work.loop
    r=work.robot
    scope=r.timing_scope
    facts=dict(book.facts)
    groups=discover(p,book,scope,r.active(),work.delayed,
                    remaining=loop.options.get("pack_remaining",False))
    if not groups:
        return {},{}
    worlds=list(p.active_bits(facts))
    original=[p.route(facts,b,work.delayed) for b in worlds]
    settings=loop.options
    frame=replace(frame,seconds=frame.seconds-settings["compute_ms"]*.001)
    edges={}
    def proof(tours):
        return reserve(set(tours),frame,r.flight.goals,settings,until=until,legs=edges)
    reference=proof(original)
    if not reference["ok"]:
        return {},reference
    results={}
    for g in groups:
        if perf_counter()>=until:
            break
        if not all(r.may_capture(k) and book.permits(k) for k in g):
            continue
        changed=group_plan(p,facts,work.delayed,g)
        tours=[changed.route(facts,w,work.delayed) for w in worlds]
        if not changes(p,facts,work.delayed,g,original,tours,isinstance(book,PairLedger)):
            continue
        certificate=proof(tours)
        if certificate["ok"]:
            results[g]=(changed,certificate,execution_key(work,p,g))
    return results,reference


def select(work,options):
    """No scalar or pure multi-primary history is valid for mixed material."""
    from .mixed_price import quote
    return quote(work,options)


def at_receipt(work):
    """Called immediately before ordinary collection, not in a second controller."""
    start=perf_counter()
    loop=work.loop
    opt=loop.options
    r=work.robot
    p=work.plan
    if (not p or not work.valid() or not opt.get("typed_camera") or not r.dual_reader
            or loop.method!="flexed"
            or opt.get("disable_grouping") or opt.get("disable_defer")
            or opt.get("disable_experience") or work.saved or work.historical
            or work.attached_group or loop.releases or work.question_order
            or not work.book.facts and not p.named and not work.priced
            or not r.timing_scope or not r.timing_scope.applies(work.bound_task,r)):
        r.log("selection",stage="bundle-check",step=loop.step+1,selected=(),
              why="unavailable",compute_s=perf_counter()-start)
        return
    limit=start+opt["compute_ms"]*.001
    here=work.frame()
    seen=dict(work.book.facts)
    choices,reference=alternatives(work,here,limit)
    if not choices and not reference:
        r.log("selection",stage="bundle-check",step=loop.step+1,selected=(),
              why="no-released-group",compute_s=perf_counter()-start)
        return
    group,why,prices=select(work,choices) if choices else ((),"no-certified-bundle",{})
    if group and group not in choices:
        raise ValueError("Uncertified mixed service")
    if group:
        alt,witness,contract=choices[group]
        current=work.frame()
        if (not work.valid() or p!=work.plan or seen!=work.book.facts
                or current.at!=here.at or current.motion!=here.motion or current.sends!=here.sends
                or current.repair_available!=here.repair_available
                or current.seconds<=max(witness["seconds"],reference["seconds"])
                or not all(work.book.permits(k) and r.may_capture(k) for k in group)
                or contract!=execution_key(work,p,group)
                or group not in discover(p,work.book,r.timing_scope,current.at,work.delayed,
                                         remaining=opt.get("pack_remaining",False))
                or alt.next(seen,work.delayed)!=group):
            group,why=(),"state-moved"
    if perf_counter()>=limit:
        group,why=(),"calculation-limit"
    if group:
        work.plan=alt
        work.priced=True
    r.log("selection",stage="mixed-offer",step=loop.step+1,selected=group,why=why,at=here.at,
          alternatives=list(choices),scores=prices,reference=reference,
          proof=choices[group][1] if group else None,visible=sorted(seen),
          compute_s=perf_counter()-start)
