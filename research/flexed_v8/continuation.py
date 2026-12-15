"""Independent authority for collection, inference, deferral and return.

The initial model action remains an ordinary move. A later sensor result
can only execute the finite, explicitly commissioned continuation. These
checks never construct a missing plan, read a scene key or infer intent
from free-form reasoning.
"""
from dataclasses import dataclass
from time import perf_counter

from .attachments import shown_ids
from .mobile import detail
from .inspection import Inspection
from .commission import FilterSurvey


def first_prompt(prompt,sensor):
    if isinstance(sensor,FilterSurvey):
        # One enumerated operation describes the incumbent and its exact
        # delegation. The permission to change the grouping is separate.
        prefix,sep,tail=prompt.partition("第六项 on_read 须由你决定。")
        _,start,tests=tail.partition("若选择 follow，请在 work 另附 tests")
        if not sep or not start:
            raise ValueError("No camera extension")
        return prefix+"""第六项 on_read 必须是一个字符串。按你本来会执行的计划写以下三个值之一，不写理由或 basis。
"each" 表示逐处拍摄判读，"together" 表示全部拍好再一次判读，"cancel" 表示不委托，继续普通决策。
前两种均由同一 GPT 依实拍核查，并要求 on_finish 为 return_verified。每项完整且符合 tests 才续行或返航，未决交回普通决策。
on_survey 为 group 才允许合问和按代价切换。未授权时不得合问。
若选择 each 或 together，请在 work 另附 tests"""+tests.replace("取消单图委托","取消委托")
    if isinstance(sensor,Inspection) and sensor.max_surveys==4:
        return prompt+"""
首答请在正常 action 之外明确给出 work。无法可靠安排或不授权可写 null。若提供 work，除上述检查顺序和条件外，
请明确写出 on_survey、on_owed、after_survey、on_finish 和 on_read。不允许的项写 "cancel"。
on_read 由你选择一项 "each"、"together" 或 "cancel"。前两种委托同一 GPT 只做判图，未决或异常时交回普通决策。
"each" 表示常规逐处判读，逐处触发时先完成该处复核再继续，整排比较则查齐后按 after_survey 依次复核。
"together" 表示先拍齐常规照片一起判读，另须 on_survey 为 group，确认后按 after_survey 依次复核。
这两种都要明确给出 after_survey 顺序和 on_finish 为 return_verified。只有已实际放行的复核可执行，全部核实才返航提交。
允许常规合问与允许把已经触发的复核推迟相互独立。若允许在等待复核判读时按原顺序去下一已放行复核点，另写 on_pair_leg 为 released_leg，否则不提前去。未授权判图写 "cancel"，照常决定动作。"""
    return prompt


def sensor_only(reply,sites):
    """A read-only result cannot move the robot or extend any permission.

    Separate simple navigation proposals with optional descriptive metadata
    from actual evidence. The metadata and proposed destination are discarded.
    Unknown operations, multiple instructions, stops and work changes stay
    in the packet and cause handback via the ordinary validator.
    """
    if not isinstance(reply,dict) or "records" not in reply:
        return reply
    # The camera returns measurements. Explanatory text is never a
    # permission, motion, condition or report. Reject structured changes,
    # interruptions and undeclared fields before projecting the envelope.
    narrative={"status","reason","purpose","description","note","explanation"}
    if any(type(reply[k]) is not str for k in set(reply)&narrative):
        return reply
    extra=set(reply)-{"records"}-narrative
    if extra in ({"pending"},{"next_action"}) and type(reply[next(iter(extra))]) is str:
        # Pure commentary on the read endpoint, never a structured work
        # update. The indicated sites cannot choose any subsequent action.
        return {"records":reply["records"]}
    if not extra:
        return {"records":reply["records"]} if len(reply)>1 else reply
    if extra not in ({"action"},{"next_action"}):
        return reply
    a=reply[next(iter(extra))]
    if not isinstance(a,dict):
        return reply
    targets=set(a)&{"move_to","move","goal"}
    labels=narrative
    if (len(targets)!=1 or not set(a)<=targets|labels|{"type","op","immediate"}
            or a.get("immediate",False) is not False or len(set(a)&{"op","type"})>1
            or a.get("type",a.get("op","move")) not in ("move","v","g")
            or any(type(a[k]) is not str for k in labels&set(a))):
        return reply
    target=a[next(iter(targets))]
    if type(target) is not str or target not in set(sites)|{detail(k) for k in sites}|{"H"}:
        return reply
    return {"records":reply["records"]}


def plan_references(reply,sites):
    """Normalize a complete permutation of known recheck names to its keys.

    Each published station has exactly one recheck pose. No missing source
    or unspecified order may be filled in by this conversion. Use only on
    the first response to a public one-to-one, two-stage instrument.
    """
    if not isinstance(reply,dict) or not isinstance(reply.get("work"),dict):
        return reply
    w=reply["work"]
    order=w.get("after_survey")
    if (not sites or not isinstance(order,list) or len(order)!=len(sites)
            or any(type(k) is not str for k in order)
            or w.get("on_read") not in ("each","together")):
        return reply
    index={detail(k):k for k in sites}
    if len(index)!=len(sites) or set(order)!=set(index) or set(index)&set(sites):
        return reply
    return dict(reply,work=dict(w,after_survey=[index[k] for k in order]))


def camera_choice(reply,robot,*,first):
    """A malformed or missing *optional* preference cannot grant a probe.

    Keep only the separately confirmed permissions. An immediate command,
    refusal or new work must still pass the original strict validator.
    Never translate a free-text preference into an action or read authority.
    """
    if not first or not getattr(robot,"separate_grants",False) or not isinstance(robot.ledger.schema,FilterSurvey):
        return reply
    w=reply.get("work") if isinstance(reply,dict) else None
    if not isinstance(w,dict):
        return reply
    mode=w.get("on_read")
    # Never import a grant from a different protocol version. Old sealed
    # runs use their original validator because separate_grants is false.
    core={k:v for k,v in w.items() if k not in ("basis","on_read")}
    if mode in ("each","together") and "basis" not in w and w.get("on_finish")=="return_verified":
        if w.get("on_survey")=="group":
            return dict(reply,work=dict(core,on_read="probe",basis=mode))
        if mode=="each" and w.get("on_survey")=="cancel":
            return dict(reply,work=dict(core,on_read="follow"))
    if mode=="cancel" and "basis" not in w:
        return reply
    robot.log("read-preference-unavailable",reason="missing-or-inconsistent",probe=False)
    return dict(reply,work=dict(core,on_read="cancel"))


@dataclass(frozen=True)
class Program:
    mode: str
    order: tuple
    details: tuple
    epoch: object
    fixed_next_leg: bool=False


def authorize(robot,reply,*,first):
    """Opt-in, static, complete, four-site, condition-gated tasks only."""
    if not getattr(robot,"separate_grants",False) or not isinstance(robot.ledger.schema,Inspection):
        return
    if not isinstance(reply,dict) or not first:
        if not isinstance(reply,dict) or "work" in reply:
            robot.stage_plan=None
        return
    b=robot.ledger
    g=robot.intent
    w=reply.get("work")
    act=reply.get("action")
    robot.stage_plan=None
    if (not isinstance(w,dict) or w.get("on_read") not in ("each","together")
            or not isinstance(act,dict) or act.get("type")!="move" or act.get("immediate",False) is not False
            or not g.order or robot.resolve(act.get("goal"))!=g.order[0] or b.rows or b.violations or b.conflict
            or not g.on_finish or b.schema.max_surveys!=4 or set(g.order)!=set(b.sites) or len(b.sites)!=4
            or set(g.after_survey)!=set(b.sites) or reply.get("report") is not None or reply.get("records")
            or w.get("on_read")=="together" and not g.on_survey or not robot.fresh()
            or robot.scene["catalog"]["scene_conditions"].get("dynamic") is not False):
        return
    # This independent grant never reorders, delays or groups any detail.
    # The existing paired-route planner still checks its own joint rights.
    robot.stage_plan=Program(w["on_read"],g.order,g.after_survey,robot.epoch,
                             fixed_next_leg=w.get("on_pair_leg")=="released_leg")
    robot.log("stage-plan",incumbent=w["on_read"],order=g.order,details=g.after_survey)


def valid(robot):
    plan=robot.stage_plan
    b=robot.ledger
    return bool(plan and robot.fresh() and plan.epoch==robot.epoch
                and robot.scene["catalog"]["scene_conditions"].get("dynamic") is False
                and not b.conflict and not b.violations and robot.intent.on_finish
                and b.offer==plan.order==robot.intent.order and robot.intent.after_survey==plan.details
                and (plan.mode=="each" or robot.intent.on_survey))


def protected_tail(s,options,after):
    """Cover the *declared* successful tour as well as the repair policy.

    The usual reverse-order witness handles a lost survey and fallback.
    In normal operation the model can request a different detail order.
    Bound that tour without credit for any future service overlap.
    """
    from itertools import product
    from .frontier_batches import continuation
    from .inbound import hops
    tail=continuation(s,options)
    if not tail or set(s.order)!=set(after) or len(after)!=len(s.order):
        return None
    m,p,a,h,c=[options[k+"_bound"] for k in ("move","photo","service","home","check")]
    possible=s.collective_tails or tuple(tuple(k for k,hit in zip(s.order,t) if hit)
                               for t in product((False,True),repeat=len(s.order)))
    for outcome in possible:
        selected=[detail(k) for k in after if k in outcome]
        steps=sum(hops(i,j) for i,j in zip([s.order[-1]]+selected,selected))
        # Spare retries and one handback, charged even if never needed.
        count=len(selected)+3+1
        tail.update(motion=max(tail["motion"],steps*m+h),sends=max(tail["sends"],count),
                    seconds=max(tail["seconds"],steps*(m+c)+count*(p+a+2*c)+h))
    return dict(tail,declared_cases=len(possible),declared_order=list(after))


def controller_choice(s,costs,opt,intent,method):
    """Price a controller turn when there is no commissioned camera.

    Use prior four-step controller series with the same context shape. Use
    this task's current motion costs and the originally requested detail
    order. Do not substitute either series for a picture-only question.
    """
    from math import isfinite
    from statistics import median
    from .frontier_batches import shape,scope
    from .role_timing import robust
    start=perf_counter()
    result=dict(selected="single",at=s.at,proof={"ok":False})
    def done(why):
        result.update(why=why,compute_s=perf_counter()-start)
        if result["compute_s"]>opt["compute_ms"]/1000.:
            result.update(selected="single",why="calculation-limit")
        return result
    if (method not in ("flexed","without-history") or not intent.on_survey or not opt.get("stage_controls")
            or not scope(s,opt) or s.order!=intent.order or s.facts or s.at!=s.order[0] or len(s.order)!=4):
        return done("no-survey-authorization")
    if not intent.after_survey or not intent.on_finish or not s.verified_finish:
        return done("unpriced-record-continuation")
    proof=shape(s,opt,(4,),protected_tail(s,opt,intent.after_survey),whole=True)
    proof.update(whole=True)
    result.update(proof=proof,target=s.order[1])
    if not proof["ok"]:
        return done("joint-"+proof["why"])
    if method=="without-history":
        result.update(selected="combine")
        return done("authorized-without-price")
    minimum=max(opt["min_rows"],4)
    records=costs.prior.get("whole_surveys",())
    def clock(t):
        return type(t) in (int,float) and isfinite(t) and 0<t<=opt["service_bound"]
    if (len(records)<minimum or any(r.get("valid") is not True or r.get("usable") is not True
            or not clock(r.get("seconds")) for r in records) or len({r["group"] for r in records})!=len(records)):
        return done("no-complete-history")
    rows=costs.prior.get("stage_controls")
    if (not isinstance(rows,list) or len(rows)<minimum or
            any(not isinstance(row,dict) or set(row)!={"group","duration","valid"}
                or row["valid"] is not True or not isinstance(row["group"],str)
                or not isinstance(row["duration"],list) or len(row["duration"])!=len(s.order)
                or any(not clock(t) for t in row["duration"]) for row in rows)
            or len({r["group"] for r in rows})!=len(rows)):
        return done("no-matched-stage-controller")
    if not costs.shots:
        return done("no-shutter-clock")
    shot=median(costs.shots)
    legs=[costs.front_duration(a,b,minimum)+shot for a,b in zip(s.order,s.order[1:])]
    if not 0<shot<=opt["photo_bound"] or any(not shot<t<=opt["move_bound"]+shot for t in legs):
        return done("unpriced-movement")
    # Optimistically let singles overlap their next move. A collective
    # gate forces the whole last service to remain on the critical path.
    def value(series):
        return sum(max(a,b) for a,b in zip(series,legs))+(series[-1] if s.collective_tails else 0.)
    lower=robust({row["group"]:[value(row["duration"])] for row in rows})
    hold=sum(legs)+3*shot
    upper=max(r["seconds"] for r in records)
    gain=lower-hold-upper-opt["compute_ms"]/1000
    result.update(ordered_layouts=len(rows),service_history="observed-stage-controller",
                  single_reference_s=lower,motion_and_spares_s=hold,measured_upper_s=upper,
                  group_layouts=len(records),gain_s=gain,prior_layouts=len(rows))
    if gain>opt["margin"]:
        result.update(selected="combine")
        return done("supported-whole")
    return done("keep-overlapped-singles")


def whole_choice(s,costs,opt,robot,method):
    """A GPT program remains the actual reference if its joint check passes.

    The survey stages cannot postpone an existing detail obligation. A
    confirmed finding from the new joint reply has no effect before receipt.
    Do not mistake missing comparable service histories for a preference
    against a plan GPT already supplied.
    """
    from .frontier_batches import scope,shape
    start=perf_counter()
    if (method!="flexed" or not valid(robot) or robot.stage_plan.mode!="together" or s.facts
            or s.order!=robot.stage_plan.order or s.at!=s.order[0] or len(s.order)!=4
            or not s.verified_finish or not scope(s,opt) or not robot.intent.on_survey
            or any(k.startswith("D") for k in s.work())):
        return None
    proof=shape(s,opt,(4,),protected_tail(s,opt,robot.stage_plan.details),whole=True)
    proof.update(whole=True,stage_probe=True)
    elapsed=perf_counter()-start
    if elapsed>opt["compute_ms"]/1000 or not proof["ok"]:
        return dict(selected="single",at=s.at,why="stage-budget" if not proof["ok"] else "calculation-limit",
                    proof=proof,compute_s=elapsed)
    return dict(selected="combine",at=s.at,why="preserve-authorized-stage-plan",target=s.order[1],
                proof=proof,compute_s=elapsed,price_changed=False)


def next_site(robot):
    """Select only work named in the authorized program and confirmed ledger."""
    if not valid(robot):
        return None
    b=robot.ledger
    plan=robot.stage_plan
    remaining=[k for k in plan.order if k not in b.facts]
    due=[detail(k) for k in plan.details if b.permits(detail(k)) and detail(k) not in b.facts]
    if remaining:
        if plan.mode=="together":
            return None
        return due[0] if due else remaining[0]
    return due[0] if due else ("H" if b.permits("H") else None)

def stop(robot,why):
    from .intent import Intention
    robot.stage_plan=None
    if why in ("invalid-sensor-response","changed-obligations","outside-commission","no-full-packet"):
        robot.intent=Intention()
        robot.ledger.offer=()
    robot.log("stage-control-returned",why=why)


def request(loop,data,images,paired):
    """Use the same Probe instruction and fields on exactly the issued RGBs."""
    from .mobile_baselines import read_instruction,probe_questions
    robot=loop.robot
    b=robot.ledger
    if not valid(robot):
        return None
    order=robot.stage_plan.order
    here=robot.active()
    feedback=data.get("last_tool_feedback")
    if (robot.last_return or {}).get("stop") or isinstance(feedback,dict) and feedback.get("ok") is False:
        stop(robot,"changed-obligations")
        return None
    if (data["geometry"]["station"]!=here or not images or here in b.facts or not b.permits(here)
            or here=="H" or data.get("pending_recheck") or data.get("pending_details")
            or loop.ids.active or loop.front_repairs or loop.repair_front):
        stop(robot,"changed-obligations")
        return None
    if paired:
        views=tuple(paired[:-1])
        if (not loop.sweep or not loop.sweep.proof.get("stage_probe") or views!=order or b.facts
                or here!=views[-1] or robot.stage_plan.mode!="together" or len(images)!=len(views)
                or tuple(r["station"] for r in data.get("pending_surveys",[]))!=views
                or [r["image_id"] for r in data["pending_surveys"]]!=shown_ids(data)):
            stop(robot,"no-full-packet")
            return None
        ids=shown_ids(data)
        photos=images
    else:
        if here!=next_site(robot) or data.get("pending_surveys"):
            stop(robot,"outside-commission")
            return None
        views=(here,)
        ids=[data["current_image_id"]]
        photos=[images[-1]]
    payload={k:v for k,v in data.items() if k not in ("pending_surveys","memory")}
    if not paired:
        payload.update(recent_images=[])
    payload["question_photos"]=probe_questions(views,ids)
    robot.log("stage-request",step=loop.step,sites=views,ids=ids)
    return dict(stage=robot.stage_plan,views=views,ids=ids,
                request=(read_instruction(b.schema),payload,photos))


def checked(robot,reply,data,shown):
    """Admit only a literal sensor packet. No unsolicited instruction executes."""
    from .commission import reader_shape
    q=data.get("question_photos") or []
    if (not valid(robot) or not isinstance(reply,dict) or not q or len(q)!=len(shown)
            or [v["image_id"] for v in q]!=shown_ids(data)
            or not isinstance(reply.get("records"),list) or len(reply["records"])>len(q)
            or (set(reply)!={"records"} and not (len(q)==1 and reader_shape(reply,q[0]["image_id"])))):
        return False
    b=robot.ledger
    seen=set()
    for row in reply["records"]:
        if not isinstance(row,dict):
            return False
        values=b.schema.fields(row,b.sites)
        pic=row.get("evidence_image_id")
        if (not isinstance(pic,str) or pic not in shown or pic in seen or len(values)!=1
                or values[0][0]!=shown[pic]["key"] or not b.permits(values[0][0])
                or not any(v["image_id"]==pic and v["view"]==values[0][0] for v in q)):
            return False
        seen.add(pic)
    return True


def follow(robot,program,reply):
    """No second planning round can be omitted until actual evidence arrives."""
    b=robot.ledger
    if (not valid(robot) or robot.stage_plan!=program["stage"] or
            any(b.rows.get(k,{}).get("evidence_image_id")!=pic
                for k,pic in zip(program["views"],program["ids"]))):
        accepted=[b.rows[k] for k,pic in zip(program["views"],program["ids"])
                  if b.rows.get(k,{}).get("evidence_image_id")==pic and k not in b.conflict]
        if robot.stage_plan:
            stop(robot,"missing-or-unconfirmed")
        return dict(records=accepted,action=dict(type="record"),memory="判读未完整，请依据现有证据核实剩余工作。")
    goal=next_site(robot)
    if not goal or not b.permits(goal):
        stop(robot,"no-legal-successor")
        return dict(records=reply["records"],action=dict(type="record"))
    robot.log("stage-follow",views=program["views"],goal=goal)
    return dict(records=reply["records"],action=dict(type="move",goal=goal))


def protect_order(s,plan,target,proof,opt):
    """Also cover the program's exact continuation when advance is accepted.

    The fallback witness uses its own (usually reverse) order. Reserve
    the larger requirement in each resource, with one repair, a final
    check and an unoverlapped declared suffix. Do not credit later moves.
    """
    from .inbound import hops
    if not proof.get("ok"):
        return proof
    m,p,a,h,c=[opt[k+"_bound"] for k in ("move","photo","service","home","check")]
    retry=max(2,proof["retry_legs"])
    open_fronts=[k for k in plan.order if k not in s.facts and k not in (s.at,target)]
    options=s.collective_tails if s.at.startswith("S") else (
        tuple(k for k in plan.order if s.facts.get(k) is True),)
    if not options:
        return dict(proof,ok=False,why="unknown-outcome")
    result=dict(proof)
    for branch in options:
        tail=open_fronts+[detail(k) for k in plan.details if k in branch
                          and detail(k) not in s.facts and detail(k) not in (s.at,target)]
        legs=sum(hops(i,j) for i,j in zip([target]+tail,tail))
        motion=m*(1+legs+retry)+h
        sends=len(tail)+3
        sec=(max(a-s.age,m+c+p)+c+a+c+legs*(m+c)+len(tail)*(p+a+2*c)
             +retry*(m+c)+2*p+a+2*c+h+p+a+2*c)
        result.update(motion=max(motion,result["motion"]),seconds=max(sec,result["seconds"]),
                      sends=max(sends,result["sends"]))
    if result["motion"]>=s.motion_left or result["seconds"]>=s.remaining or result["sends"]>s.sends:
        return dict(result,ok=False,why="declared-order-limit")
    return dict(result,program_outcomes=len(options))


def pending(state,robot,options,method):
    """Only advance when both outcomes retain the same next obligation.

    The time until the decision returns matters even with fixed next work.
    Keep the existing joint recovery certificate and the complete suffix.
    A single role clock is not a multi-view control history.
    """
    from .mobile import certificate
    from .experience import Sample,Price,windows,survival,choose
    from statistics import median
    t=perf_counter()
    r=dict(selected="wait",why="no-fixed-next",at=state.at,pending=state.work(),age=state.age)
    def result():
        r["compute_s"]=perf_counter()-t
        if r["compute_s"]>options["compute_ms"]/1000:
            r.update(selected="wait",why="calculation-limit")
        return r
    if not valid(robot) or method!="flexed" or state.images!=1:
        return result()
    plan=robot.stage_plan
    if state.at.startswith("S") and robot.ledger.collective:
        order=plan.order
    elif state.at.startswith("D") and set(plan.order)<=set(state.facts):
        if not plan.fixed_next_leg:
            r.update(why="no-released-leg-permission")
            return result()
        order=tuple(detail(k) for k in plan.details if state.facts.get(k) is True)
    else:
        return result()
    remaining=[k for k in order if k not in state.facts]
    if len(remaining)<2 or remaining[0]!=state.at or state.work()[:2]!=remaining[:2]:
        return result()
    target=remaining[1]
    if not robot.ledger.permits(target) or not robot.single_leg(target):
        return result()
    costs=robot.costs
    proof=protect_order(state,plan,target,certificate(state,target,costs,options),options)
    r.update(target=target,proof=proof)
    if not proof.get("ok"):
        r.update(why="joint-"+proof["why"])
        return result()
    rows=[]
    for i,v in enumerate(costs.prior.get("stage_clock",())):
        if v["role"]!=state.at[0] or v["n"]!=1:
            continue
        if (v["status"] not in ("complete","timeout","network_error")
                or not 0<v["duration"]<=options["service_bound"]):
            r.update(why="unsupported-role")
            return result()
        rows.append(Sample(str(i),v["block"],v["duration"],(),status=v["status"]))
    current,ambiguous=survival(rows,state.age)
    minimum=max(4,options["min_rows"])
    if (ambiguous or not costs.shots or len({q.block for q in current if q.status=="complete"})<minimum):
        r.update(why="no-matched-stage-clock")
        return result()
    motion=costs.front_duration(state.at,target,minimum)
    shutter=median(costs.shots)
    if not (0<motion<=options["move_bound"] and 0<shutter<=options["photo_bound"]):
        r.update(why="outside-measured-leg")
        return result()
    # The already issued read has the same terminal outcome in either
    # plan. If it fails, charge the entire deadline to both alternatives.
    # Both estimates must fit with the same certified recovery suffix.
    suffix=proof["seconds"]-max(options["service_bound"]-state.age,
                               options["move_bound"]+options["check_bound"]+options["photo_bound"])
    if suffix<0:
        r.update(why="unpriced-suffix")
        return result()
    mode="advance-survey" if state.at.startswith("S") else "backtrack"
    def evaluate(m,q):
        if q.status!="complete":
            return Price(state.remaining,state.remaining,1,1)
        delay=q.duration-state.age
        leg=motion+shutter
        finish=suffix+(delay+leg if m=="wait" else max(delay,leg))
        if finish>=state.remaining:
            return Price.unknown(state.remaining)
        return Price(finish,finish)
    groups=windows(current,n=options["resamples"],minimum=minimum)
    answer=choose("wait",[mode],groups,evaluate,margin=options["margin"],
                  overhead=options["compute_ms"]/1000,max_risk=0.)
    r.update(answer,matched_stage=len(current),committed_next=True)
    return result()
