"""Rebuild the last two open camera readings before dispatch.

Works on accepted offers and real onboard exposures only. The motion
client is an absolute, metered camera. It must support a bounded correction
at either pose. This is also useful after the first exposure was revoked.
"""
from math import isfinite
from statistics import median
from time import perf_counter
from .evidence import HEADINGS
from .experience import Sample,Price,choose,windows
from .proof import Load,Segment,Limits,certify
from .room_policy import physical_prices


def discover(book,current,now,remaining):
    if not book or book.unbound or book.conflict or not book.receipts:
        return None
    todo=book.contract.remaining(book.facts)
    if (len(todo)!=2 or set(todo)!=set(book.active()) or
            any(q.view not in HEADINGS or q.gate!=q.report_gate or
                not all(q.permits(k,book.facts) for k in ("read","photo","move","report"))
                for q in todo) or todo[0].view==todo[1].view):
        return None
    source=book.photos.get(current)
    if not source or source.expires<now+remaining:
        return None
    for q in book.contract.work:
        if q.name in book.facts and (q.name not in book.sources or
               not book.usable(book.photos.get(book.sources[q.name][0]),q,now+remaining)):
            return None
    first,second=sorted(todo,key=lambda q:q.view!=source.view)
    if (not book.usable(source,first,now) or not second.allow_early
            or book.contract.finish not in (first.view,second.view)
            or any(book.usable(p,second,now) for p in book.photos.values())):
        return None
    return first,second


def certify_pair(a,b,finish,mode,state,opts,until):
    """Price the destination, either omitted item and the final measured turn.

    The non-overlap envelope also covers a response arriving during movement.
    Re-check authority on a new external change. The continuation is for the
    current revision, not an assumption about unlimited future notifications.
    """
    outcomes=("complete","missing-first","missing-next")
    table={}
    for y in outcomes:
        extra=int(y!="complete")
        sends=(1 if mode=="defer" else 2)+extra
        route=[a,b]
        if y=="missing-first":
            route+=[a]
            if mode=="advance":
                # A missed first answer may force a rejoin at the
                # original pose before the pending second read.
                route+=[b]
        route+=[finish]
        work=sum(abs(HEADINGS[x]-HEADINGS[z])*opts["turn_limit"] for x,z in zip(route,route[1:]))
        shots=1+extra+int(y=="missing-first" and mode=="advance")
        cost=work+shots*opts["shutter_limit"]+sends*opts["service_limit"]
        cost+=(len(route)+sends+shots)*opts["check_limit"]
        table[y,]=Load(cost,sends=sends,exit=finish)
    seg=Segment("remaining-pair",("receipt",),table,entry=a,exit=finish)
    return certify((seg,),{"receipt":outcomes},{"receipt":0.},Limits(
        state["remaining"],sends=state["sends"],origin=a,destination=finish),
        prefix=Load(opts["check_limit"],exit=a),until=until)


def assess(book,current,now,state,opts,history,recent,mode):
    """Choose between one read now, an overlapping turn, or a deferred read."""
    until=perf_counter()+opts["compute_ms"]*.001
    keep=dict(selected="wait",why="ordinary")
    pair=discover(book,current,now,state["remaining"])
    if not pair or state.get("elapsed") or mode not in ("adaptive","eager","always-join"):
        return keep
    first,second=pair
    a,b,finish=first.view,second.view,book.contract.finish
    keep.update(items=[first.name,second.name],origin=a,destination=b,source=current,
                digest=book.photos[current].digest,generation=book.generation,
                tail=dict(target=b,return_only=False))
    proofs={}
    for kind in ("wait","advance","defer"):
        p=certify_pair(a,b,finish,kind,state,opts,until)
        proofs[kind]=dict(admitted=p.admitted,reason=p.reason,bound=p.bound if isfinite(p.bound) else None)
    keep["proof"]=proofs
    can=[k for k,v in proofs.items() if v["admitted"]]
    if mode in ("eager","always-join"):
        requested="advance" if mode=="eager" else "defer"
        return dict(keep,selected=requested if requested in can else "wait",why="fixed-feasible")
    if not any(x in can for x in ("defer","advance")):
        return dict(keep,why="no-certified-change")
    n=state["images"]
    next_n=min(n+1,4)
    # Unsupported or failed dual-side requests do not inherit accuracy
    # from a front-plus-side workload. A timing record alone is not quality.
    groups=[r for r in history["joint_history"] if r["n"]==next_n
            and sorted(r["views"])==sorted([a,b])]
    def single(m):
        return [r for r in history["medium"] if r["phase"]=="continuation" and r["n"]==m]
    rows,other=single(n),single(next_n)
    dual_ok=(len({x["block"] for x in groups})>=opts["min_pair"] and
             all(x["complete"] and 0<x["seconds"]<=opts["service_limit"] for x in groups))
    keep.update(samples=[len(rows),len(other),len(groups)],supported_pair=dual_ok)
    if (history["archival_motion"]["fail"] or any(len(r)<opts["min_medium"] or
            len({x["block"] for x in r})<2 or not all(x["ok"] and
            0<x["duration"]<=opts["service_limit"] for x in r) for r in (rows,other))):
        return dict(keep,why="unpriced-followup")
    motion,shutter=physical_prices(history,recent)
    trips=history.get("repeat_samples",{})
    def go(x,y):
        if x==y:
            return 0.
        if any(p.view==y for p in book.photos.values()) and trips.get(x+y):
            return median(trips[x+y])
        return motion[x+y]
    move=go(a,b)+shutter
    end=go(b,finish)
    keep.update(travel_photo=move,return_s=end)
    samples=[Sample(str(i),r["block"],r["duration"],()) for i,r in enumerate(rows)]
    batches=windows(samples,n=opts["resamples"],minimum=opts["min_medium"])
    if not batches:
        return dict(keep,why="insufficient-cohort")
    later=median(r["duration"] for r in other)
    joint=median(x["seconds"] for x in groups) if dual_ok else None
    batches["quick-separate"]=[Sample("fast","stress",min(x.duration for x in samples),("fast",))]
    batches["pair-missing"]=[Sample("normal","stress",median(x.duration for x in samples),(),weight=.9),
                Sample("omitted","stress",median(x.duration for x in samples),("omit",),weight=.1)]
    def cost(k,s):
        last=min(x["duration"] for x in other) if s.outcome==("fast",) else later
        if k=="wait":
            seconds=s.duration+move+last+end
        elif k=="advance":
            # Give the eager competitor full overlap even before its write.
            seconds=max(s.duration,move)+last+end
        else:
            if not dual_ok:
                return Price.unknown(state["remaining"])
            seconds=move+joint+end
            if s.outcome==("fast",):
                seconds+=max(x["seconds"] for x in groups)*opts["pair_inflation"]-joint
            if s.outcome==("omit",):
                seconds+=go(b,a)+go(a,b)+shutter+later
        failed=float(seconds>state["remaining"])
        value=min(state["remaining"],seconds)
        return Price(value,value,failed,failed)
    def compare(ref,choices):
        return choose(ref,choices,batches,cost,quality={"advance":True,"defer":dual_ok},
                margin=opts["margin"],max_risk=opts["risk"],overhead=opts["compute_ms"]*.001)
    choice=compare("wait",can)
    if choice["selected"]=="defer" and "advance" in can:
        against=compare("advance",["defer"])
        keep["versus_advance"]=against["scores"]
        if against["selected"]!="defer":
            choice=compare("wait",["advance"])
    if perf_counter()>=until:
        return dict(keep,why="calculation-limit")
    return dict(keep,**choice)


def bind_group(intent,book,current,bound,now):
    """A prior proposed merge is not a read permit. Verify again at issue."""
    if (not bound or book.unbound or book.conflict or intent["generation"]!=book.generation
            or len(set(intent["items"]))!=2 or current==intent["source"] or
            set(book.active())!=set(book.contract.remaining(book.facts))
            or set(intent["items"])!={q.name for q in book.active()}):
        return None
    out=[]
    for key,pic,view in zip(intent["items"],(intent["source"],current),
                            (intent["origin"],intent["destination"])):
        q=book.contract.fields.get(key)
        if (not q or q.view!=view or pic not in bound["attachments"] or key not in bound["allowed"]
                or not q.permits("read",book.facts)
                or not book.usable(book.photos.get(pic),q,now,bound["attachments"][pic])
                or pic==intent["source"] and bound["attachments"][pic]!=intent["digest"]):
            return None
        out.append(dict(name=key,image_id=pic,view=view))
    return out
