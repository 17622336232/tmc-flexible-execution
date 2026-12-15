"""Preserve GPT's proposed continuation, independently of its permissions.

One complete, independent survey can use the same evidence-only role as
the program interpreters. There is no result-dependent authority here.
A proof or a cost comparison alone cannot commission a reader.
"""
from math import isfinite
from time import perf_counter

from .attachments import shown_ids
from .experience import Sample,Price,windows,choose


def offer(prompt,sensor):
    """Only expose this interface where reading cannot release another job."""
    from .commission import FilterSurvey
    if not isinstance(sensor,FilterSurvey) or sensor.single_target:
        return prompt
    header,sep,body=prompt.partition("第六项 on_read 须由你决定。")
    _,key,tests=body.partition("若选择 follow，请在 work 另附 tests")
    if not sep or not key:
        raise ValueError("Missing decision interface")
    return header+"""第六项 on_read 由你选择。cancel 表示普通决策，follow 只委托同一 GPT 逐处读图，确认后按你所列顺序继续。
probe 委托同一 GPT 仅核查图像，允许逐处或合问。选 probe 时要另写 basis，明确你自己原本将执行的安排，
each 表示逐处拍摄判读，together 表示拍完再合问。按任务选择，不预设优先项。获准后可按实际代价在两种安排间调整。
委托必须同时允许 on_finish 为 return_verified，probe 还必须允许 on_survey 为 group。未授权请写 cancel。
每处须有独立实拍记录，全部核实才返航提交，未决或异常交回普通决策。等待中取证不代表该处已查明。
若选择 follow 或 probe，请在 work 另附 tests"""+tests.replace("取消单图委托","取消委托")


def authorized(robot):
    from .commission import FilterSurvey
    b=robot.ledger
    order=robot.camera_order
    return bool(getattr(robot,"probe_basis",None) in ("each","together")
                and getattr(robot,"plan_access",False) and robot.read_access
                and isinstance(b.schema,FilterSurvey) and not b.schema.single_target
                and robot.read_filter and robot.intent.on_finish and robot.intent.on_survey
                and robot.intent.order==order==b.offer and set(order)==set(b.sites)
                and len(order)==len(b.sites)==4 and robot.fresh()
                and robot.scene["catalog"]["scene_conditions"].get("dynamic") is False
                and not b.conflict and not b.violations)


def price(priced,state,costs,options,basis):
    """V8 §V. Compare fixed continuations before learning a site's result.

    Reuse the existing conservative lower bound for overlapping singles.
    Bound ordinary sequential singles by giving them no overlap. No credit
    for a later check or a movement not yet decided. Both end at the same
    last pose and have the same verified home instruction. A whole read
    still pays the three independent pre-departure spare exposures.
    """
    start=perf_counter()
    if (basis not in ("each","together") or options.get("single_target")
            or not options.get("commissioned") or not options.get("match_field_demand")
            or not priced.get("finish_after_all") or not priced.get("proof",{}).get("whole")
            or not priced["proof"].get("ok") or not state.verified_finish or state.facts
            or len(state.order)!=4 or state.at!=state.order[0] or state.collective_tails!=((),)
            or priced.get("camera_history")!="all attributes" or "before_role_adjustment" not in priced):
        return priced
    out=dict(priced)
    def finish(chosen,why,report):
        out.update(selected=chosen,why=why,comparison=dict(basis=basis,
                   prior_choice=priced["selected"],prior_gain_s=priced["gain_s"],**report))
        out["compute_s"]+=perf_counter()-start
        if out["compute_s"]>options["compute_ms"]/1000:
            out.update(selected="single",why="calculation-limit")
        return out
    blocks=costs.prior.get("probe_blocks")
    def decline():
        return finish("single","no-qualified-probe-support",dict(supported=False))
    if not isinstance(blocks,list) or len(blocks)<max(options["min_rows"],4):
        return decline()
    samples=[]
    for i,block in enumerate(blocks):
        if not isinstance(block,list) or not block:
            return decline()
        for j,row in enumerate(block):
            if (not isinstance(row,dict) or set(row)!={"seconds","valid"} or row["valid"] is not True
                    or type(row["seconds"]) not in (float,int)
                    or not 0<row["seconds"]<=options["service_bound"]):
                # Do not discard errors or impute a successful completion.
                return decline()
            samples.append(Sample("%d.%d"%(i,j),str(i),row["seconds"],(),weight=1/len(block)))
    from .decision_clocks import camera_samples
    from statistics import median
    readings=camera_samples(costs.prior,options)
    if len(readings)!=4 or not costs.shots:
        return decline()
    exposure=median(costs.shots)
    home=costs.travel(state.order[-1],"H")
    hold=priced["motion_and_spares_s"]
    lower=priced["delegated_single_s"]
    upper=hold-3*exposure+sum(r["duration"] for r in readings)
    if (not 0<home<=options["home_bound"] or not isfinite(upper)
            or not 0<lower<=upper or not 0<3*exposure<hold
            or max(upper,hold+max(s.duration for s in samples))+home+
               options["compute_ms"]/1000>=state.remaining):
        return decline()
    groups=windows(samples,n=options["resamples"],minimum=options["min_rows"])
    def estimate(mode,s):
        if mode=="each":
            return Price(lower+home,upper+home)
        return Price(hold+s.duration+home,hold+s.duration+home)
    def compare(incumbent):
        other="each" if incumbent=="together" else "together"
        return choose(incumbent,[other],groups,estimate,margin=options["margin"],
                      overhead=options["compute_ms"]/1000,max_risk=0.)
    # Both directions are logged. Only the actual first answer sets rho.
    runs={k:compare(k) for k in ("each","together")}
    chosen=runs[basis]["selected"]
    alternative="together" if basis=="each" else "each"
    difference=runs[basis]["scores"][alternative]["gain_s"]
    report=dict(supported=True,incumbent=basis,alternative=alternative,alternative_gain_s=difference,
                each_to_together_gain_s=runs["each"]["scores"]["together"]["gain_s"],
                blocks=len(blocks),requests=len(samples),overlapped_lower_s=lower,
                serial_upper_s=upper,home_s=home,options=runs,same_as_plan=basis==chosen,
                range_s=[min(s.duration for s in samples),max(s.duration for s in samples)])
    out.update(probe=True,source="prior-four-view-probe",
               risk_note="Conditional on compatible measured readings. Any observed loss blocks delegation. No rare-event guarantee.",
               gain_s=difference,
               measured_upper_s=max(s.duration for s in samples),single_reference_s=lower,
               latest_profitable_group_s=lower-hold-options["compute_ms"]/1000-options["margin"])
    return finish("combine" if chosen=="together" else "single",
                  "keep-gpt-plan" if chosen==basis else "change-gpt-plan",report)


def request(loop,data,images,paired):
    """Convert a fully checked sweep to the common camera question only."""
    robot=loop.robot
    if (not paired or len(paired)!=5 or paired[-1] is not None or not loop.sweep
            or not loop.sweep.proof.get("whole") or not loop.sweep.proof.get("probe")
            or not authorized(robot) or robot.ledger.facts or robot.active()!=robot.camera_order[-1]
            or tuple(paired[:-1])!=robot.camera_order or len(images)!=4
            or data.get("records") or data.get("pending_recheck") or data.get("pending_details")
            or data.get("geometry",{}).get("station")!=robot.active()):
        return None
    fields=data.get("pending_surveys") or []
    ids=shown_ids(data)
    if (len(set(ids))!=4 or len(ids)!=4 or [r.get("image_id") for r in fields]!=ids
            or tuple(r.get("station") for r in fields)!=robot.camera_order):
        return None
    from .mobile_baselines import read_instruction,probe_questions
    payload={k:v for k,v in data.items() if k not in ("pending_surveys","memory")}
    payload["question_photos"]=probe_questions(robot.camera_order,ids)
    robot.log("commissioned-group",step=loop.step,order=robot.camera_order,images=ids,basis=robot.probe_basis)
    return read_instruction(robot.ledger.schema),payload,images


def validate(robot,reply,data,shown):
    """Only unambiguous readings of bound exposures can enter the ledger.

    No response may authorize motion. Partial valid evidence can be kept
    for recovery. An interruption or conflicting answer revokes follow-up.
    """
    from .commission import agrees
    q=data.get("question_photos",[])
    if (not authorized(robot) or robot.ledger.facts or robot.active()!=robot.camera_order[-1]
            or not isinstance(reply,dict) or set(reply)!={"records"}
            or not isinstance(reply["records"],list) or not 0<len(reply["records"])<=4
            or len(shown)!=4 or len(q)!=4 or tuple(p["view"] for p in q)!=robot.camera_order
            or [p.get("image_id") for p in q]!=shown_ids(data)
            or any(shown.get(p["image_id"],{}).get("key")!=p["view"] for p in q)):
        return False
    sensor=robot.ledger.schema
    used=set()
    identifiers=set()
    for row in reply["records"]:
        if not isinstance(row,dict):
            return False
        pic=row.get("evidence_image_id")
        if (not isinstance(pic,str) or pic not in shown or pic in used
                or not agrees(robot.read_filter,dict(records=[row]),pic)):
            return False
        fields=sensor.fields(sensor.source_row(row,shown),robot.ledger.sites)
        if len(fields)!=1 or fields[0][0]!=shown[pic]["key"]:
            return False
        key=fields[0][1]["asset_id"]
        if key in identifiers:
            return False
        identifiers.add(key)
        used.add(pic)
    return True


def received(robot,reply):
    """The authenticated first reply is the sole source of the continuation."""
    b=robot.ledger
    if (authorized(robot) and b.permits("H") and set(b.rows)==set(robot.camera_order)
            and len({v["asset_id"] for v in b.measurements.values()})==len(robot.camera_order)):
        robot.log("commissioned-group-complete",basis=robot.probe_basis,count=len(b.rows))
        return dict(records=reply["records"],action=dict(type="record"))
    robot.log("commissioned-group-incomplete",confirmed=len(b.rows))
    return dict(records=[],action=dict(type="record"),memory="尚未获得全部有效证据，未完成项交回现场检查。")
