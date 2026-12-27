"""Receipt custody in the actual dispatch loop. Forced choices are controls only."""
from dataclasses import replace
from functools import lru_cache
from time import perf_counter
from unittest.mock import patch
from research.flexed_v8 import material_execution as material
from research.flexed_v8.conditional_choice import candidates,Prefix,reserve,select,local_order
from research.flexed_v8.dual_sensor import opposite
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts import flexed_v8_live_slots as live
from scripts.flexed_v8_material_protocol import trial,controls,mission_costs
from scripts.flexed_v8_stage_control import prior,verified_exposures
from scripts.flexed_v8_program_control import entry
from scripts.flexed_v8_bundle_control import sensor
from scripts.flexed_v8_choice_history import snapshots
from scripts.flexed_v8_handoff_clocks import augmented
from scripts.flexed_v8_retained_record import root,SELECTED,EXTRA

ARMS=("recorded","wait","known","known-first","local","ordered","advance","retain")
CASES=tuple(sorted(SELECTED+(EXTRA,)))


@lru_cache(None)
def setup(n):
    if n not in CASES:
        raise ValueError("Not a selected commission")
    cfg=live.study(n) if n>=81 else trial(n)
    if n>=81:
        return live.sources(n,next(iter(snapshots()))[1],augmented())
    # Earlier controllers use their original registered cost panels. No
    # new history or later layouts are available to their selector.
    old=mission_costs(cfg,prior(n,dict(series=[])))
    return cfg,old,entry(n,"flexed",protocol=trial),augmented()


def visible(n):
    episode=root(n)/"flexed"
    path="private/robot/scheduler.jsonl"
    if digest(episode/path)!=read(episode/"digests.json")[path]:
        raise ValueError("Changed state")
    t=next(e for e in lines(episode/path) if e.get("stage")=="pending" and e.get("at")=="S4"
           and e.get("incumbent",{}).get("group")==["S4"])
    actual=t["incumbent"]
    if not actual["delayed"] or actual["batch"] or not t.get("checks"):
        raise ValueError("No eligible work")
    s=actual["order"][:-1]
    if set(actual["visible"])!=set(s):
        raise ValueError("Unexpected prefix")
    return "".join(str(int(actual["visible"][k])) for k in s)


def pending(p,f,l,frame,stored,remote):
    if (not frame.pending or not l or not p.advance or not p.delay or not p.finish
            or p.named or p.priority or p.collective or p.batch or p.combine_follow
            or p.split_at or remote is not None or set(f)!=set(p.order[:-1])
            or p.next(f,l)!=p.order[-1:]):
        return False
    local=opposite(p.order[-1])
    return ((not stored and frame.at==p.order[-1]) or
            (stored==(local,) and frame.at==local)) and any(
               f.get(opposite(k)) is True for k in p.follow)


def force(arm):
    """Ablation after ordinary delegation. The same in-flight gate is still active."""
    def choose(p,f,l,frame,schema,costs,opt,age,allowed,*,stored=(),until=None,remote=None):
        if arm=="recorded" or not pending(p,f,l,frame,stored,remote):
            return select(p,f,l,frame,schema,costs,opt,age,allowed,
                          stored=stored,until=until,remote=remote)
        group=p.next(f,l)
        worlds=tuple(p.active_bits(f))
        paths={p.route(f,w,l) for w in worlds}
        baseline=reserve(paths,frame,costs.goals,opt,stored=stored,until=until)
        result=dict(selected="W",why="controlled-wait",delayed=l,proof=baseline,
                    alternatives=[],elapsed=age,checks={"W":baseline})
        if not baseline["ok"] or arm=="wait" or stored and arm not in ("advance","retain"):
            return result
        mode="G" if stored or arm in ("known","known-first") else "P"
        # Reopen a local photo only within the explicit capture authority.
        pool=candidates(p,group,f,paths,allowed,frame.at,l,stored,
                        dict(opt,reopen_local=True))
        options=[x for x in pool if x.mode==mode and not x.follow and x.later and len(x.visits)==1]
        if arm=="known-first":
            reordered=[x for x in pool if x.mode=="G" and x.released_first and len(x.visits)==1]
            if reordered:
                options=reordered
        result.update(alternatives=[k.label for k in pool])
        if len(options)!=1:
            return dict(result,why="not-unique-or-unavailable")
        action,=options
        dest,=action.visits
        if mode=="G" and (f.get(opposite(dest)) is not True or
                            not all((dest,) in route[1:] for route in paths)):
            return dict(result,why="no-common-job")
        new=p if stored or arm in ("ordered","advance","retain") else local_order(p,group,action,opt)
        routes={new.route(f,w,l) for w in worlds}
        if {tuple(sorted(z)) for z in routes}!={tuple(sorted(z)) for z in paths}:
            raise ValueError("Changed obligations")
        proof=reserve(routes,frame,costs.goals,opt,action,stored,until=until)
        result["checks"][action.label]=proof
        if stored:
            fallback=reserve(routes,frame,costs.goals,opt,action,(),historical=True,
                             restore_at=group[-1],until=until)
            result["checks"]["fallback"]=fallback
            if not fallback["ok"]:
                return dict(result,why="no-fallback")
        if not proof["ok"] or perf_counter()>=until:
            return dict(result,why="failed-reserve")
        return dict(result,selected=action.label,target=dest,visits=action.visits,proof=proof,
                    why="controlled-confirmed-branch",return_order=action.follow)
    return choose


def configure(arm,observe=None):
    def apply(stack,robot):
        if arm!="recorded":
            stack.enter_context(patch.object(material,"select",force(arm)))
        if arm in ("ordered","advance","retain"):
            def same_order(p,group,proposal,opt):
                if (proposal.mode=="P" and group==p.order[-1:] and proposal.later
                    and not p.batch and not p.named and not p.combine_follow):
                    return p
                return local_order(p,group,proposal,opt)
            stack.enter_context(patch.object(material,"local_order",same_order))
        if observe:
            observe(stack,robot)
    return apply


def summarize(body,cam,report,events,record):
    delivered={v["object_id"]:v["evidence_image_id"] for v in report["records"]}
    exposures=verified_exposures(body,delivered,cam.asked)
    ordered=[k for k,token in cam.asked]
    linked=[]
    for v in events:
        if v["event"]!="consumed-material":
            continue
        old,k=v["exposure"],v["site"]
        seen=[x for x in events if x.get("event")=="advance-photo" and x["exposure"]==old]
        if (len(seen)!=1 or old!=exposures[k] or delivered[k]!=v["photo"]
                or k in ordered[:ordered.index(opposite(k))]):
            raise ValueError("Unissued or wrong source adopted")
        q,=seen
        step=q["step"]
        if (q["received"]>cam.starts[v["step"]] or step>=v["step"] or
                cam.ends[step]>cam.starts[v["step"]]):
            raise ValueError("A material was used before an actual grant")
        linked.append(dict(site=k,early=q["received"]<cam.ends[step],issued=step,
                     read=v["step"],intervening=v["step"]-step-1,pose=v.get("at")))
    rows=[q for q in events if q.get("stage") in ("pending","after-shutter") and
          q["incumbent"]["group"]==["S4"]]
    decisions=[v for v in events if v.get("why")=="released-after-fixed-job"]
    departed=[e for e in events if e["event"]=="advance" and e["step"] in {q["step"] for q in rows}]
    return dict(choices=[q["selected"] for q in rows],reasons=[q["why"] for q in rows],
                moves=[v["site"] for v in departed],
                attempts=[dict(instant=v["t"],at=v["at"],available=v.get("preserved",[]),
                               conditions=v["incumbent"]["visible"],
                               proof=v.get("proof",{}),checked=v.get("checks",{})) for v in rows],
                status=[q["incumbent"] for q in rows],kept=len(decisions),sources=linked,
                lost=[v["why"] for v in events if v["event"]=="unused-material"],
                exposures=len(set(exposures.values())),goals=ordered,
                handoff_ms=sum(1000*x["compute_s"] for x in decisions),
                motions=[k for _,_,op,k in body.spans if op=="move"])


def execute(n,sign,phase,arm,*,observe=None,inspect=None,forecast=None):
    if arm not in ARMS or sign not in (0,1) or phase not in live.PHASES:
        raise ValueError("Unknown development control")
    cfg,h,offer,clocks=setup(n)
    flags=dict(keep_single=arm=="retain")
    if forecast is not None:
        if arm!="recorded":
            raise ValueError("Do not force an action while testing inference")
        h=dict(h,last_reading=forecast)
        flags.update(last_reading=True)
    mask=visible(n)+str(sign)
    other="0111" if cfg["transfer"]["scene"]=="campus" else ""
    state={}
    def audit(body,cam,report,events,record):
        state.update(summarize(body,cam,report,events,record))
        if inspect:
            inspect(body,cam,report,events,record)
    with patch.object(live,"controls",controls if n<81 else live.controls):
        outcome=live.mission(cfg,h,offer,clocks,mask,phase,
              flags=flags,
              setup_control=configure(arm,observe),
              calendar_class=sensor(live.Camera,mask,other,state),inspect=audit)
    if not state["reviewed"] or outcome["fields"]!=state["exposures"]:
        raise ValueError("Not all final fields align")
    return dict(outcome,**state,task=n,sign=sign,arm=arm,actual_requests=0)
