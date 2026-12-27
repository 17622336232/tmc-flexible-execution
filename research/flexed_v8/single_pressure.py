"""Second opinion on a purely optional last departure, without a second model call.

The broad historical pool proposes an action. A separate, exact question
protocol must support the *same* optional action at the same instant. This
can only veto P. Pending, required, mixed and already held work keep their
existing treatment. All cutoffs and sources are fixed before the flight.
"""
from copy import copy
from dataclasses import dataclass,replace
from hashlib import sha256
from math import isfinite
from time import perf_counter

from .conditional_choice import post_write,role,select
from .dual_sensor import opposite
from .mobile_baselines import read_instruction
from .phase_history import camera_rows


@dataclass(frozen=True)
class CameraHistory:
    instruction: str
    primary: str
    rows: tuple
    model: str
    effort: str


def identity(schema):
    return sha256(read_instruction(schema).encode()).hexdigest()


def bind(bank,schema,approved,model,effort):
    """The loader verifies a dated bank and the originating instruction hashes."""
    first=schema.name("S1")
    if (getattr(schema,"single_target",False) or approved.get(first)!=identity(schema)
            or (model,effort)!=("gpt-6.1-terra","medium")):
        return None
    rows=tuple(v for v in camera_rows(bank,schema) if v["n"]==1)
    if any(not v["block"] or not isfinite(v["duration"]) or not 0<v["duration"]<=48.
           or v["status"]=="complete" and (post_write(v) is None or len(v["outcome"])!=1)
           or v["write_s"] is not None and post_write(v) is None for v in rows):
        return None
    return CameraHistory(approved[first],first,rows,model,effort)


def exact(costs,schema,field):
    panel=costs.prior.get("exact_primary")
    if (not isinstance(panel,CameraHistory) or not panel.rows or panel.instruction!=identity(schema)
            or panel.primary!=schema.name("S1") or getattr(schema,"single_target",False)
            or (panel.model,panel.effort)!=("gpt-6.1-terra","medium")
            or any(v["n"]!=1 or v["field"]!=field for v in panel.rows)):
        return None
    other=copy(costs)
    other.cache=dict(costs.cache)
    other.read_cache={}
    other.front_cache=dict(costs.front_cache)
    other.role_centers=dict(costs.role_centers)
    base=[v for v in costs.prior["two_views"] if (v["n"],v["field"])!=(1,field)]
    other.prior=dict(costs.prior,two_views=base+list(panel.rows))
    return other


def supported(plan,visible,group,here,incumbent):
    if (not plan or plan.named or plan.collective or plan.batch or plan.split_at or
            plan.combine_follow or len(group)!=1 or group!=(here,) or here not in plan.order
            or not here.startswith("S") or set(plan.order)-set(visible)!={here}
            or any(visible.get(opposite(k)) is True and k not in visible for k in plan.follow)):
        return False
    name=incumbent.get("selected")
    return (name in ("P","P-defer") and incumbent.get("target")==opposite(here)
            and incumbent.get("why")=="paired-bound" and not incumbent.get("return_order")
            and incumbent.get("alternatives")==[name]
            and incumbent.get("scores",{}).get(name,{}).get("accepted") is True
            and incumbent.get("proof",{}).get("ok") is True)


def opinion(plan,visible,later,frame,schema,costs,opt,age,allowed,until):
    field=role(plan,schema,plan.next(visible,later))
    pool=exact(costs,schema,field)
    if pool is None or type(age) not in (int,float) or not isfinite(age) or age<0:
        return dict(selected="W",why="no-exact-camera-history")
    options=dict(opt,use_older_clocks=False)
    options.pop("current_samples",None)
    return select(plan,visible,later,frame,schema,pool,options,age,allowed,until=until)


def check(work,result,visible,frame,signal):
    """No credit from changing the age origin, risk tolerance, or permission."""
    p=work.plan
    group=work.group
    opt=work.loop.options
    r=work.robot
    if (not opt.get("require_write") or not opt.get("typed_camera")
            or opt.get("disable_experience") or work.loop.method!="flexed"
            or work.historical or work.attached_group or work.saved
            or not supported(p,visible,group,r.active(),result)):
        return result
    start=perf_counter()
    def finish(choice,reason,**info):
        elapsed=perf_counter()-start
        result["compute_s"]+=elapsed
        result["exact_test"]=dict(recommendation=choice,reason=reason,prior=result["selected"],
                                  seconds=elapsed,**info)
        if (result["compute_s"]>=opt["compute_ms"]*.001 or not work.valid()
                or work.book.facts!=visible or r.active()!=frame.at):
            result.update(selected="W",why="calculation-limit" if result["compute_s"]>=opt["compute_ms"]*.001
                          else "changed-or-unavailable",delayed=work.delayed)
        elif choice!=result["selected"]:
            result.update(selected="W",why="single-experience-veto",delayed=work.delayed)
        return result
    stamp=getattr(signal,"written_at",None)
    sent=getattr(signal,"sent_at",None)
    basis=result.get("age_from")
    if (type(stamp) not in (float,int) or type(sent) not in (float,int)
            or not 0<=sent<=stamp or abs(stamp-sent-result["setup_s"])>1e-6
            or basis not in ("local-write","reservation")):
        return finish("W","unbound-write")
    age=result["elapsed"]-(stamp-sent if basis=="reservation" else 0.)
    live=replace(work.frame(pending=True),sends=frame.sends)
    available=tuple(k for k in r.flight.goals if k!="H" and r.may_capture(k))
    margin=max(0.,opt["compute_ms"]*.001-result["compute_s"])
    second=opinion(p,visible,work.delayed,live,work.book.schema,r.costs,opt,age,available,start+margin)
    name=result["selected"]
    ok=(second.get("selected")==name and second.get("target")==result["target"]
        and second.get("age_from")=="local-write" and second["checks"].get(name)==result["proof"]
        and second.get("scores",{}).get(name,{}).get("accepted") is True)
    return finish(name if ok else "W",second["why"],age=age,layouts=second.get("blocks",0),
                  anchor=result["scores"][name]["gain_s"],paired=second.get("scores",{}).get(name,{}).get("gain_s"))
