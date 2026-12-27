"""An observed field changed during a read. Quote a single lawful new exposure.

This special case requires an explicit stationary remainder with a bounded
camera recovery. Without support for that continuation no early action
is authorized. The original ordinary observation/action loop remains live.
"""
from math import isfinite
from statistics import median
from time import perf_counter

from .evidence import HEADINGS
from .experience import Price,Sample,choose,windows,survival
from .proof import Load,Segment,Limits,certify
from .room_policy import physical_prices
from .field_changes import Recovery,LostTask


def target(ledger,here,issued):
    if (not ledger or ledger.unbound or ledger.conflict or here not in HEADINGS
            or not ledger.receipts or not ledger.after or not isfinite(issued)):
        return None
    todo=ledger.contract.remaining(ledger.facts)
    if not 1<=len(todo)<=2 or set(todo)!=set(ledger.active()):
        return None
    fresh=[q for q in todo if ledger.after.get(q.name,-1.)>=issued]
    if len(fresh)!=1:
        return None
    item,=fresh
    if (not item.allow_early or not all(item.permits(p,ledger.facts) for p in ("move","photo","read"))
            or any(q.gate!=q.report_gate or q.view not in HEADINGS or
                   not q.permits("read",ledger.facts) or (q!=item and q.view!=here) for q in todo)
            or any(q.gate and q.gate[0] in {a.name for a in todo} for q in ledger.contract.work)):
        return None
    return item


def bound(ledger,item,here,state,limits,until):
    # One outstanding service. One new read, one permitted repair, and
    # an explicit final controller slot if the bounded client requires it.
    finish=ledger.contract.finish
    def move(a,b):
        return abs(HEADINGS[a]-HEADINGS[b])*limits["turn_limit"]
    table={}
    for result in ("received","retry-current","retry-target"):
        route=(here,item.view)
        if result=="retry-current":
            route+=(here,)
        route+=(finish,)
        camera=1+int(result!="received")
        services=int(not state.get("received",False))+camera+int(state["submit_slot"])
        travel=sum(move(a,b) for a,b in zip(route,route[1:]))
        charges=travel+camera*limits["shutter_limit"]+services*limits["service_limit"]
        table[(result,)]=Load(charges+(services+len(route))*limits["check_limit"],sends=services,exit=finish)
    segment=Segment("issued-through-refresh",("outcome",),table,entry=here,exit=finish)
    return certify((segment,),{"outcome":tuple(k[0] for k in table)},{"outcome":0.},
                   Limits(state["remaining"],sends=state["sends"],origin=here,destination=finish),
                   prefix=Load(limits["check_limit"],exit=here),until=until)


def select_refresh(ledger,here,history,recent,state,opts,*,eager=False):
    start=perf_counter()
    until=start+opts["compute_ms"]*.001
    keep={"selected":"W","why":"unverified-work"}
    item=target(ledger,here,state["sent"])
    if (not item or not state.get("controlled_rejoin") or
            not 0<=state["sent"]<=state["written"]<=state["now"] or
            not all(isfinite(state[k]) for k in ("sent","now","written","remaining"))):
        return keep
    check=bound(ledger,item,here,state,opts,until)
    decision=dict(keep,target=item.view,field=item.name,generation=ledger.generation,proof=check.admitted)
    if not check.admitted:
        return dict(decision,why="joint-limit")
    decision["bound"]=check.bound
    if eager:
        return dict(decision,why="eager",selected="G" if here!=item.view else "P")
    rows=[Sample(v["key"],v["block"],v["duration"],(),status="complete" if v["ok"] else "censored")
          for v in history["medium"] if v.get("phase")=="continuation" and v["n"]==state["images"]]
    elapsed=state["now"]-state["sent"]
    surviving,unknown=survival(rows,elapsed)
    if (unknown or len({v.block for v in surviving})<opts["min_medium"]
            or not history.get("captures") or (here!=item.view and not history["motions"].get(here+item.view))):
        return dict(decision,why="missing-supported-history")
    groups=windows(surviving,n=opts["resamples"],minimum=opts["min_medium"])
    motion,shutter=physical_prices(history,recent)
    travel=motion[here+item.view]
    visited=any(p.view==item.view for p in ledger.photos.values())
    if visited and here!=item.view:
        times=history.get("repeat_samples",{}).get(here+item.view,[])
        if len(times)<opts["min_medium"] or not all(0<t<=2*opts["turn_limit"] for t in times):
            return dict(decision,why="missing-return-edges")
        travel=median(times)
    work=travel+shutter
    # With the stationary continuation, same new photograph obligations,
    # equal number and order of reads, same pose and reserved deadline,
    # both continuations have the same suffix, including a bounded retry.
    def price(mode,sample):
        if sample.status!="complete" or sample.duration>opts["service_limit"]:
            return Price.unknown(state["remaining"])
        wait=sample.duration-elapsed
        elapsed_work=wait+work if mode=="W" else max(wait,work)
        return Price(elapsed_work,elapsed_work)
    action="G" if here!=item.view else "P"
    gain=choose("W",[action],groups,price,margin=opts["margin"],max_risk=opts["risk"],
                overhead=opts["compute_ms"]*.001)
    if perf_counter()>=until:
        return dict(decision,why="calculation-limit")
    return dict(decision,**gain,support=len(surviving),elapsed=elapsed,work_s=work)


def reconsider(controller,model,future,signal,here,images,clock,wait):
    """Observe notifications without peeking at the pending answer or end."""
    c=controller
    if (not c.settings.get("notice_advance") or c.disabled or c.stop_scheduling or c.renewal
            or c.held or not getattr(c.backend,"stationary_refresh",False)):
        return future.result()
    generation=c.issued_generation
    while not future.done() and clock()<model.deadline_monotonic:
        current=c.update()
        if current==generation:
            wait([future],timeout=max(0.,min(.025,model.deadline_monotonic-clock())))
            continue
        if future.done() or c.location()!=here:
            break
        if c.settings.get("observe_notice_only"):
            break
        start=perf_counter()
        now=clock()
        state=c.state(model,images,max(0.,now-signal.sent_at))
        state.update(sent=signal.sent_at,written=signal.written_at,now=now,
                     controlled_rejoin=True,submit_slot=c.contract.finish!=here)
        choice=select_refresh(c.ledger,here,c.history,c.prices,state,c.settings,
                              eager=c.settings.get("immediate_refresh",False)
                                    or c.settings.get("turn_if_needed",False))
        if c.settings.get("turn_if_needed") and choice["selected"]=="P":
            choice.update(selected="W",why="same-pose")
        elapsed=perf_counter()-start
        expired=elapsed>=c.settings["compute_ms"]*.001
        if expired:
            choice.update(selected="W",why="calculation-limit")
        c.log("refresh-price",service=model.calls,setup=signal.written_at-signal.sent_at,
              at=here,compute_ms=elapsed*1000,**choice)
        if (choice["selected"]=="W" or c.update()!=current or c.location()!=here or future.done()
                or clock()+choice["bound"]>model.deadline_monotonic
                or perf_counter()-start>=c.settings["compute_ms"]*.001):
            break
        q=target(c.ledger,here,signal.sent_at)
        if (not q or q.view!=choice["target"] or q.name!=choice["field"] or
                state["sends"]!=model.request_budget.limit-model.calls+1 or future.done()):
            break
        if not c.travel(q.view) or c.disabled or future.done():
            break
        if (c.update()!=current or not q.permits("photo",c.ledger.facts) or future.done()
                or c.location()!=q.view):
            break
        t=clock()
        obs,geo=c.backend.observe()
        c.exposure_begins[obs["ros_stamp"]]=t
        c.prices["photo"].append(clock()-t)
        c.held=(obs,geo,c.version())
        if (clock()-t>c.settings["shutter_limit"] or c.at(obs)!=q.view or
                c.update()!=current or not c.ledger.after[q.name]<t<=obs["ros_stamp"]<=clock()):
            c.save_unused()
            break
        c.log("renewed-photo",service=model.calls,topic=q.name,view=q.view,
              began=t,at=obs["ros_stamp"],complete_during_wait=not future.done())
        break
    return future.result()


def rejoin(c,reply,accepted,prior,actual,step,model):
    """Use an ordinary offer to restore a known duty. Never infer its answer."""
    report=reply.get("report")
    act=reply.get("action") or {}
    if (c.ledger.unbound or c.ledger.conflict or not isinstance(act,dict)
            or act.get("immediate") or act.get("type") in ("stop","cancel","abort")
            or report and (not isinstance(report,dict) or report.get("outcome")!="accepted")):
        c.save_unused()
        return dict(action=dict(type="submit"),report=dict(outcome="incomplete",records=[],
                    summary="Renewal cancelled or evidence conflicted.")),None
    decisions=c.contract.remaining(c.ledger.facts)
    output=dict(action=dict(type="observe"),records=c.watch.rows(accepted),memory="")
    note=dict(ok=False,note="A public observation changed. Check the remaining evidence.",
              unresolved=[x.name for x in decisions])
    continuous=getattr(c.backend,"continuous_camera",False)
    if (getattr(c.backend,"stationary_refresh",False) and getattr(c.backend,"renew_once",False)
            and not c.disabled and (not c.stop_scheduling or continuous)):
        if c.renewal:
            c.renewal=c.renewal.accept(c.ledger)
            if not c.renewal.due:
                c.renewal=None
                return None
        else:
            # The final inspection may have been issued at the previous
            # pose before an authorized concurrent move.
            observed={q.name for q in c.contract.work if q.view in c.issued_views}
            if continuous:
                observed.update(name for r in c.ledger.receipts for name in r["accepted"])
            exercised=c.preexisting|observed
            pending=[q for q in decisions if q.name not in exercised]
            if continuous and len(decisions)==2 and len(pending)==1:
                # One new reading has not been asked. Recover just the old
                # instruction, then allow the ordinary program to continue.
                from .field_changes import one_missing
                required=one_missing(c.ledger,exercised)
                if (required and required.name in c.ledger.after and
                        actual in HEADINGS and not required.gate and not required.report_gate):
                    current=c.ledger.generation
                    limits=c.state(model,0)
                    if (actual!=c.location() or current!=c.update() or
                            not Recovery(current,(required,pending[0]),0).admits(
                                c.ledger,actual,limits["sends"],limits["remaining"],c.settings)):
                        raise LostTask("No budget to rejoin the ordinary instruction")
                    if required.view!=actual:
                        c.save_unused()
                        output["action"]=dict(type="move",goal=c.goal(required.view))
                        note=None
                    c.log("renew-instruction",step=step,target=required.view)
                    return output,note
            c.renewal=Recovery.begin(c.ledger,exercised|{q.name for q in prior})
        if c.renewal:
            now=c.state(model,0)
            if (c.update()!=c.renewal.generation or c.location()!=actual or not c.renewal.admits(
                    c.ledger,actual,now["sends"],now["remaining"],c.settings)):
                raise LostTask("Cannot reserve all remaining observations")
            next_view=c.renewal.due[0].view
            if next_view!=actual:
                c.save_unused()
                output["action"]=dict(type="move",goal=c.goal(next_view))
                note=None
            c.log("renewal-handoff",step=step,mode=output["action"]["type"],remaining=len(decisions),
                  at=actual,target=next_view,retries=c.renewal.retries)
            return output,note
    if (getattr(c.backend,"stationary_refresh",False) and not c.disabled and not c.stop_scheduling
            and len(decisions)==1 and decisions[0].name in c.ledger.after
            and decisions[0] in prior
            and all(decisions[0].permits(p,c.ledger.facts) for p in ("move","photo","read"))
            and decisions[0].view!=actual and actual in HEADINGS and c.location()==actual):
        state=c.state(model,0)
        state.update(received=True,submit_slot=decisions[0].view!=c.contract.finish)
        # The reported packet has already returned. This shared handoff
        # includes one retry and takes no credit for the previous service.
        same=c.update()
        certificate=bound(c.ledger,decisions[0],actual,state,c.settings,
                          perf_counter()+c.settings["compute_ms"]*.001)
        if (certificate.admitted and c.update()==same and c.location()==actual
                and model.request_budget.limit-model.calls==state["sends"]):
            c.save_unused()
            output["action"]=dict(type="move",goal=c.goal(decisions[0].view))
            note=None
    c.log("renewal-handoff",step=step,mode=output["action"]["type"],remaining=len(decisions),at=actual)
    return output,note
