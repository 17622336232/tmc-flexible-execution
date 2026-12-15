"""Find an already photographed pair in the current, ordinary observation.

This optional public binding never changes the number of attachments, cashes
out evidence, or releases a fact. Once dispatched, price *waiting* against a
proposed flight to one of the submitted subjects. All repairs are separate
from this decision. A plain historical attachment without an explicit paired
request receives no reliability credit from paired reading calibrations.
"""
from hashlib import sha256
import json
from math import isfinite
from time import monotonic,perf_counter

from .arrival import matches
from .detail_pair import bundle,NOTICE
from .inbound import hops
from .mobile import State,distance,shell


def reserve(s,opt,*,paid=False):
    """One outstanding paired reading, three fresh repairs, home and confirmation.

    The first repair may need the earlier place. Every later repair may switch
    place again. The already issued read consumes only residual time.
    """
    jobs=tuple(s.work())
    if (len(jobs)!=2 or s.at not in jobs or not s.shutter or len(set(jobs))!=2
            or any(not k.startswith("D") or s.facts.get(shell(k)) is not True for k in jobs)
            or any(type(s.facts.get(k)) is not bool for k in s.order)
            or any(not isfinite(v) or v<0 for v in (s.age,s.sends,s.motion_left,s.remaining))):
        return dict(ok=False,why="ineligible")
    m,p,a,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    if not all(isfinite(v) and v>0 for v in (m,p,a,h,c)) or s.age>=a or not paid and s.age!=0:
        return dict(ok=False,why="invalid")
    steps=3*max(hops(*jobs),hops(*reversed(jobs)))
    sends=5-int(paid)
    flight=m*steps+h
    seconds=(a-s.age)+steps*(m+c)+4*(p+a+c*2)+h+3*c
    why=("requests" if s.sends<sends else "motion" if s.motion_left<=flight else
         "deadline" if s.remaining<=seconds else "covered")
    return dict(ok=why=="covered",why=why,sends=sends,seconds=seconds,motion=flight,
                due=jobs,repairs=3,extra_confirmation=True)


def bound(r,name,item):
    """A metadata entry alone cannot nominate a pose or a replacement image."""
    if not isinstance(name,str) or not name.startswith("onboard_") or not name[8:].isalnum():
        return None
    frame=json.loads((r.root/(name+".json")).read_text())
    exposure=frame.get("exposure")
    issued=r.flight.frames.get(exposure)
    if (not issued or not isinstance(exposure,str) or not exposure.startswith("onboard_")
            or not exposure[8:].isalnum() or frame["image_id"]!=name or frame["epoch"]!=r.epoch
            or any(issued[k]!=frame[k] for k in ("key","epoch","received","camera_begin",
                  "ros_stamp","position","yaw","sha256","after"))
            or frame["sha256"]!=sha256(item["data"]).hexdigest()
            or not matches(frame,r.flight.goals[frame["key"]])):
        return None
    return frame


def fields(r,data,images,now):
    from .mobile_execution import shown_ids
    ledger=r.ledger
    ids=shown_ids(data)
    if (len(ids)!=3 or len(images)!=3 or len(set(ids))!=3 or not r.fresh()
            or ledger.offer!=r.intent.order or not ledger.offer
            or ledger.conflict or ledger.violations or not r.intent.on_owed or not r.intent.on_order
            or any(data.get(k) for k in ("pending_details","pending_surveys","pending_recheck"))
            or data["scene_conditions"]!=r.scene["catalog"]["scene_conditions"]
            or data["scene_conditions"].get("dynamic") is not False):
        return None
    frames=[bound(r,k,v) for k,v in zip(ids,images)]
    if not all(frames) or len({p["exposure"] for p in frames})!=3:
        return None
    current=frames[-1]
    old=[v for v in frames[:-1] if v["key"].startswith("D")]
    home=[v for v in frames[:-1] if v["key"]=="H"]
    if len(old)!=1 or len(home)!=1:
        return None
    prev=old[0]
    one,two=prev["key"],current["key"]
    todo=[v.name for v in ledger.outstanding]
    views={v["image_id"]:v for v in data["view_history"]}
    if (r.active()!=two or data["geometry"]["station"]!=two or not matches(r.snapshot(),r.flight.goals[two])
            or set(todo)!={one,two} or len(todo)!=2 or not r.ledger.permits(two) or not r.ledger.permits(one)
            or prev["received"]>=current["camera_begin"] or current["received"]>now
            or not data["view_history"] or data["view_history"][0]["image_id"]!=home[0]["image_id"]
            or data["view_history"][-1]["image_id"]!=current["image_id"]
            or len(views)!=len(data["view_history"])
            or any(views[v["image_id"]]["position"]!=v["position"] or
                   views[v["image_id"]]["yaw"]!=v["yaw"] or
                   views[v["image_id"]]["capture_ros"]!=v["ros_stamp"] for v in frames)):
        return None
    # Check the usual explicit pair contract. Keep the actual current command,
    # last feedback, historical ordering, original camera bytes and timestamp.
    before=dict(data,geometry=dict(station=one,position=prev["position"],yaw=prev["yaw"]),
                current_image_id=prev["image_id"],view_history=data["view_history"][:-1])
    panel=bundle(before,prev,current,data["geometry"],ledger.offer,todo,
                 ledger.released,0.,data["view_history"][0],schema=getattr(ledger,"schema",None))
    return dict(pair=panel["pending_details"],target=one,at=two,
                exposures=[prev["exposure"],current["exposure"]])


def prepare(loop,model,data,images,prompt):
    """A common, opt-in question format, independent of the flight policy."""
    r=loop.robot
    if loop.options.get("guarded_detail_route") and not r.intent.on_pair:
        return data,images,prompt,None
    if (not loop.options.get("bind_attached_pair") or not loop.options.get("pair_details")
            or not r.active().startswith("D") or loop.ids.active or loop.ids.book or loop.ids.blocked
            or loop.ids.debt or loop.recovery_due or loop.ask_held or loop.retained or loop.sweep
            or loop.repair_front or loop.packet_tail or loop.front_repairs or loop.held or loop.standby):
        return data,images,prompt,None
    start=perf_counter()
    try:
        info=fields(r,data,images,monotonic())
    except (KeyError,ValueError,TypeError,OSError,IndexError):
        info=None
    if not info:
        r.log("attached-scan",step=loop.step,why="no-supported-pair",compute_s=perf_counter()-start)
        return data,images,prompt,None
    now=monotonic()
    s=State(r.ledger.offer,r.ledger.facts,r.active(),0.,r.execution_deadline_monotonic-now,
            model.request_budget.limit-model.calls,len(images),r.motion_limit-r.flight.motion)
    proof=reserve(s,loop.options)
    dt=perf_counter()-start
    accept=(proof["ok"] and r.fresh() and dt<loop.options["compute_ms"]/1000.
           and proof["seconds"]<r.execution_deadline_monotonic-monotonic())
    r.log("attached-scan",step=loop.step,why="bound" if accept else "preserve",
          proof=proof,compute_s=dt,**info)
    if not accept:
        return data,images,prompt,None
    from .mobile_execution import shown_ids
    by_name=dict(zip(shown_ids(data),images))
    old=info["pair"][0]["image_id"]
    # The existing two-ID request class uses H, historical D, current D.
    # This is a permutation of the exact three attached images.
    recent=sorted(data["recent_images"],key=lambda v:v["image_id"]==old)
    amended=dict(data,recent_images=recent,pending_details=info["pair"])
    ordered=[by_name[k] for k in shown_ids(amended)]
    return amended,ordered,prompt+NOTICE,info


def price(s,k,costs,opt):
    """Paired timing only. Never estimate an implicit reading from these rows.

    Stress with one earlier source removed and a complete omission added,
    and no saved cost for a missing current field. Every supported timeout
    remains in the common shock. No credit for a change in correctness.
    """
    h=costs.prior
    routes=h.get("release_routes",{}).get(str(len(s.order)),{})
    current=routes.get(s.at+">H")
    away=routes.get(k+">H")
    if (not current or not away or any(x.get("failed") or x.get("groups",0)<2
           or not all(isfinite(x[v]) and x[v]>0 for v in ("min","max"))
           or x["max"]<x["min"] for x in (current,away))
           or routes.get(s.at+">"+k,{}).get("failed")):
        return dict(why="no-home-price")
    meters=distance(costs.goals[s.at],costs.goals[k])
    legs=[r["seconds"] for r in h.get("legs",()) if not r["returning"] and abs(r["meters"]-meters)<=.20]
    shots=h.get("photos",())
    minimum=opt["min_rows"]
    if (minimum<2 or len(legs)<minimum or len(shots)<minimum or meters>opt["leg_span"]
            or any(not isfinite(v) or v<=0 for v in list(legs)+list(shots))):
        return dict(why="no-flight-price")
    source=h.get("released_detail_pairs",())
    if (len({v["group"] for v in source})!=len(source)
            or any(type(v["ok"]) is not bool or not isfinite(v["duration"])
                   or v["duration"]<=0 for v in source)):
        return dict(why="invalid-pair-class")
    live=[v for v in source if v["duration"]>s.age]
    if len(live)<minimum:
        return dict(why="insufficient-live-pairs")
    shock=h.get("entry_outage",1.)
    delta=opt.get("attached_extra_risk",0.)
    if not all(isfinite(v) and 0<=v<=1 for v in (shock,delta)):
        return dict(why="invalid-risk")
    hit=max(0,sum(v["ok"] for v in live)-1)/len(live)
    saving=away["min"]-current["max"]
    # Charge a full repeat after an omission even if it would have been
    # partly visible. No assumed support for direct reachability elsewhere.
    recovery=max(legs)+max(shots)+2*opt["check_bound"]
    fee=opt["compute_ms"]/1000.
    gain=(1-shock)*(hit*saving-(1-hit)*recovery)-fee-delta*s.remaining
    return dict(why="priced",gain_s=gain,hit_stress=hit,live=len(live),age=s.age,
            home_difference_s=saving,loss_s=recovery,common_outage=shock,extra_risk=delta,
            assumption="Explicit released pair. If usable, go home. Otherwise pay the entire local reacquisition. "
                       "Same transport risk and no extra response. Development sensitivity only.")


def consider(loop,s,selection,prior,future,info):
    """Suppress only a proposed duplicate. No new move or permission."""
    if not info or selection.get("selected")=="wait" or info["target"]!=selection.get("target"):
        return selection
    r=loop.robot
    opt=loop.options
    if (r.intent!=prior or r.active()!=s.at or not s.shutter or not r.fresh() or future.done()
            or r.ledger.facts!=s.facts or not r.ledger.permits(info["target"]) or s.at!=info["at"]
            or r.ledger.violations or r.ledger.conflict or selection.get("inserted")
            or not opt.get("price_attached_pair")):
        return selection
    t=perf_counter()
    proof=reserve(s,opt,paid=True)
    method=loop.policy_method
    value={}
    hold=False
    if proof["ok"] and method=="flexed":
        value=price(s,info["target"],r.costs,opt)
        hold=value.get("why")=="priced" and value["gain_s"]>opt["margin"]
    if proof["ok"] and method=="without-history":
        hold=True
    dt=selection["compute_s"]+perf_counter()-t
    result=dict(selection,compute_s=dt,attached=dict(prior=selection["selected"],target=info["target"],
                proof=proof,price=value))
    if dt>opt["compute_ms"]/1000.:
        return dict(result,selected="wait",target=None,why="calculation-limit")
    if hold and not future.done() and r.fresh() and r.intent==prior and r.ledger.facts==s.facts:
        result.update(selected="wait",target=None,why="await-attached-fields")
    return result
