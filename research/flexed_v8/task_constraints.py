"""Separate the actual task contract from the controller's preferred schedule.

An immutable public capability and an exact user instruction bind a delegated
job. A schedule suggestion cannot amend them. Old cancellations, new exceptions
and incomplete offers never imply a grant. No renderer or evaluator imports.
"""
from dataclasses import dataclass,replace
from hashlib import sha256
from time import monotonic

from .dual_sensor import opposite


@dataclass(frozen=True)
class TimingScope:
    instruction_hash: str
    camera: object
    parallel: bool
    combine: bool
    defer: bool
    independent_follow: bool=False
    reusable: bool=False

    @classmethod
    def issued(cls,instruction,camera,*,parallel,combine,defer,independent_follow=False,reusable=False):
        if not isinstance(instruction,str) or not instruction.strip() or any(
                type(value) is not bool for value in (parallel,combine,defer,independent_follow,reusable)):
            raise ValueError("Unspecified task authority")
        return cls(sha256(instruction.encode()).hexdigest(),camera,parallel,combine,defer,independent_follow,reusable)

    def applies(self,task,robot):
        return (isinstance(task,str) and sha256(task.encode()).hexdigest()==self.instruction_hash
                and self.camera==robot.inspection and robot.ledger.schema==self.camera
                and robot.fresh() and robot.scene["catalog"]["scene_conditions"].get("dynamic") is False)

    def capability(self):
        options=[]
        if self.reusable:
            options.append("同一照片同一字段已有合格读数时复用，明确复判必须重新判读，可用 p('fresh:S1') 或 Probe name='fresh:S1' 请求")
        if self.parallel:
            options.append("在已发判读尚未返回时前往另一个已许可点并拍照")
        if self.combine:
            options.append("一次判断最多四张已获准实拍")
        if self.defer:
            options.append("将已确认的复查留到后程，返航前做完")
        return ("\n平台可调节的范围为"+("、".join(options) or "无")+
                "。所有现场限制、前置判断、复查、用户报告和终点要求照常生效。只有已返回的观测才能放行依赖项。"
                "专门判图工具在本趟中可就漏答的原照片补问一次，占用同一服务和预算。")


def plan_prompt(schema):
    first=("首批可以是全 S 或全 D，另一面只检查还需要的点。"
           if getattr(schema,"pair_sources",False) else
           "按照任务从 S 开始，复查只有在真实判读达到 "+schema.rule+" 时才放行，之前不去该 D 位。")
    extra=("可选 keep_if 只供估时。仅当用户对可直接观察的布尔属性有明确要求，才填写该属性及要保留的真或假值。不要用推导出的筛选标记，拿不准请省略。"
           if getattr(schema,"pair_sources",False) else
           "detail_if 写用户要求的复核条件，使用平台给出的条件表达式。")
    return f"""仍然决定正常 action。若已有完整的条件计划，可在首答中同时给出 work，交由工具在公开权限和任务限制内执行。
{first} sweep 写你偏好的首批四个工位顺序，首项与本次 move 一致；after_survey 写另一面的四个工位顺序。
on_read 与 on_follow 分别写首批和复查的判读偏好，each 表示逐处判读，together 表示拍齐这批后判读。
逐处判读时，若当场可以复查，默认先复查本处。{extra} finish 写 H。
偏好不限制平台已许可的等待利用或组合。若任务另有必须遵守的时序、信息冲突或无法确定范围，
不要委托，work 写 null，保留普通 action。工具只在证据完整并回到 H 后提交核验记录，未决时交回普通控制。
正常决策也可把当次记录和下一动作一起给出，已核验齐全时可在返回 H 的同时用 report 中的 outcome 为 accepted、include_verified 为 true 授权到位提交。"""


def compile_plan(robot,reply,task,*,continuation=False,anchor=None):
    """Compile only explicit proposals under a previously issued job scope.

    Even a legacy cancellation that happens to occur in this new dialect
    vetoes automatic translation. No instruction, permission or cue is
    inferred from untrusted prose or a plan's choice of grouping.
    """
    from .paired_choice import Plan
    scope=robot.timing_scope
    book=robot.ledger
    if (not scope or not scope.applies(task,robot) or not isinstance(reply,dict)
            or set(reply)-{"work","action","memory","reason","records","report"}
            or (reply.get("records") and not continuation) or reply.get("report") is not None
            or (not continuation and (book.rows or robot.active()!="H")) or book.conflict or book.violations):
        return None
    act=reply.get("action")
    work=reply.get("work")
    if (not isinstance(work,dict) or not isinstance(act,dict) or act.get("type")!="move"
            or set(act)-{"type","goal","immediate"}
            or act.get("immediate",False) is not False or work.get("finish")!="H"):
        return None
    if continuation:
        actual=robot.resolve(act.get("goal"))
        if (not book.rows or actual not in robot.flight.goals or actual=="H"
                or actual in book.rows or not book.permits(actual)
                or anchor not in (actual,opposite(actual))
                or (anchor!=actual and anchor not in book.rows)):
            return None
    dual=getattr(book.schema,"pair_sources",False)
    keys={"sweep","after_survey","finish","on_read","on_follow","keep_if" if dual else "detail_if"}
    if (set(work)-keys or work.get("on_read") not in ("each","together")
            or work.get("on_follow") not in ("each","together")
            or (not scope.combine and "together" in (work["on_read"],work["on_follow"]))):
        return None
    if not dual and work.get("detail_if")!=book.schema.rule:
        return None
    a,b=work.get("sweep"),work.get("after_survey")
    size=len(book.sites)
    if size!=4:
        # Only the explicitly registered capacity-aware executor can
        # handle a delegation spanning several bounded camera packets.
        staged=getattr(robot,"staged",None)
        if (not staged or continuation or dual or staged.scope!=scope
                or not 2<=staged.width<=4 or not staged.width<size<=2*staged.width
                or set(staged.sites)!=set(book.sites)):
            return None
    if any(type(v) is not list or len(v)!=size or any(type(k) is not str for k in v)
           or len(set(v))!=len(v) for v in (a,b)):
        return None
    start=set(book.sites)
    if (set(a)!=start and not (dual and set(a)=={opposite(k) for k in start})
            or set(b)!={opposite(k) for k in a} or (anchor if continuation else robot.resolve(act.get("goal")))!=a[0]):
        return None
    hints=work.get("keep_if",{})
    if not isinstance(hints,dict):
        return None
    # A restatement of a public target conveys neither the location of
    # that target nor an attribute prior. Conflicting targets are vetoes.
    if dual and "asset_id" in hints:
        if (not book.schema.single_target or type(hints["asset_id"]) is not str
                or hints["asset_id"]!=book.schema.target):
            return None
        hints={k:v for k,v in hints.items() if k!="asset_id"}
    if any(type(k) is not str or type(v) is not bool for k,v in hints.items()):
        return None
    # A read-only eligibility mark is a legitimate camera output, but
    # not an observation with a reusable prior. In particular it does not
    # tell us which physical value the user requested. With no comparable
    # attribute we keep BOTH possible effects for each observed duration.
    if dual and not set(hints)<=set(book.schema.properties):
        if not set(hints)<=set(book.schema.properties)|{book.schema.rule}:
            return None
        hints={}
    return Plan(tuple(a),tuple(b),work["on_read"]=="together",work["on_follow"]=="together",
                scope.parallel,scope.defer,True,bool(getattr(book.schema,"single_target",False)),
                tuple(sorted(hints.items())),robot.epoch,collective=book.collective,gated=not dual)

def pending_images(book,questions):
    return [q for q in questions if book.rows.get(q["view"],{}).get("evidence_image_id")!=q["image_id"]]


# Names already admitted for structured, station-level pending lists.
# Normalize the list scope once, never infer an omission from free text.
PENDING_LISTS=frozenset(("incomplete","missing","pending","unresolved","未完成"))


def terminal_reminder(need,book,only,questions,shown):
    """Recognize a *standalone* platform terminal operation in a status list.

    No free-text extraction. A named return with optional heading restoration
    is inert only when a private copy of the exact checked sensor rows would
    leave NO observations outstanding. The real controller must still reach
    the terminal pose, restore the heading and deliver the real evidence.
    """
    from copy import deepcopy
    from math import isfinite
    if len(need)!=1 or book.finish!="H":
        return False
    label="".join(need[0].split())
    valid=(label=="H" or any(
        label==verb+origin+"H"+heading
        for verb in ("返回","回到") for origin in ("","原点","起点","出发点","原位")
        for heading in ("","并恢复原朝向","并恢复原始朝向","并恢复起始朝向")))
    if not valid:
        return False
    timestamps=[s.get("received") for s in shown.values()]
    if not timestamps or not all(type(t) in (float,int) and isfinite(t) and t>=0 for t in timestamps):
        return False
    shadow=deepcopy(book)
    accepted=shadow.accept(only,shown,max(timestamps))
    return (len(accepted)==len(questions) and set(accepted)=={v["view"] for v in questions}
            and not shadow.outstanding and not shadow.conflict and not shadow.violations
            and shadow.permits(shadow.finish))


def scoped_measurements(reply,questions,book,shown):
    """Separate a mission reminder from the actual attached read.

    The sensor is never an authority on the remaining mission. Retain
    exact other observations or a terminal reminder on a closed ledger.
    Its presence cannot release, erase or create a field, even if the
    observation now triggers a further obligation. All actual attachments
    still have to pass the receiver twice (here and on normal ingestion).
    """
    from .dual_sensor import PairLedger
    if type(reply) is not dict:
        return reply
    tags=set(reply)&PENDING_LISTS
    if (len(tags)!=1 or set(reply)-{"records"}-tags
            or type(reply.get("records")) is not list or not questions
            or book.violations or book.conflict):
        return reply
    need=reply[next(iter(tags))]
    if (type(need) is not list or not need or any(type(k) is not str for k in need)
            or len(need)!=len(set(need))):
        return reply
    asked={q["view"] for q in questions}
    before={k.name for k in book.outstanding}
    if (not asked<=before
            or any(q["field"]!=book.schema.name(q["view"]) or not book.permits(q["view"])
                   for q in questions)):
        return reply
    for r in reply["records"]:
        if (type(r) is not dict or set(r)!={"object_id","evidence_image_id","facts"}
                or type(r.get("facts")) is not dict):
            return reply
    only={"records":reply["records"]}
    if (PairLedger.matches_question(book,only,questions,shown)
            and (set(need)==before-asked or terminal_reminder(need,book,only,questions,shown))):
        return only
    return reply


def safe_observations(reply,questions,book,shown):
    """Keep the unambiguous readings of a dedicated request.

    Any dispute is resolved BEFORE ledger ingestion. A free-form caveat
    has no typed scope and cannot be certified by a substring test. Only
    the ordinary one-shot repair may fill such gaps. Explicit instructions,
    malformed envelopes and stops must keep the normal handback instead.
    """
    if not isinstance(reply,dict) or not isinstance(reply.get("records"),list):
        return reply
    requested={q["view"]:q["image_id"] for q in questions}
    known={v.name for v in book.outstanding}|set(requested)
    unknown=[]
    uncertain=set()
    lists=PENDING_LISTS
    for key in lists:
        if key not in reply:
            continue
        names=reply[key]
        if (type(names) is not list or any(type(v) is not str for v in names)
                or len(set(names))!=len(names) or not set(names)<=known):
            unknown.append(key)
        else:
            uncertain.update(names)
    # The one lossless form states which *other* observations are
    # missing, without qualifying any of the facts just returned.
    pure=scoped_measurements(reply,questions,book,shown)
    if pure is not reply:
        return pure
    prose={"note","reason","explanation","description","comment","confidence","status","uncertain"}
    if unknown or any(k in reply and reply[k]!="" for k in prose):
        uncertain.update(requested)
    # Nonstandard structured data must not turn a valid-looking fact
    # into a permit. Keep explicit control tags so repair cannot execute
    # through a revoked offer.
    commands={"action","next_action"}&set(reply)
    if commands:
        # Never strip an unscoped caveat nested inside an action. The
        # older projection also discards *all* strings in next_action.
        # Only an exact, inert move suggestion is known to be independent
        # of the read. Unchecked suffixes must not reach partial ingestion
        # or automatically trigger a paid correction after a possible stop.
        from .continuation import sensor_only
        command=reply[next(iter(commands))]
        if (len(commands)!=1 or type(command) is not dict
                or not set(command)<={"goal","move","move_to","type","op","immediate"}
                or sensor_only(reply,book.sites) is reply):
            return dict(reply,records=[],unverified_advice=True)
    unexpected=set(reply)-set(lists)-prose-{"records","action","next_action"}
    if unexpected:
        uncertain.update(requested)
    # A second claim or caveat on the same source cannot be hidden by
    # projecting away an invalid duplicate. Keep unrelated fields intact.
    seen=set()
    by_image={v:k for k,v in requested.items()}
    for item in reply["records"]:
        if type(item) is not dict:
            continue
        key=item.get("object_id")
        pic=item.get("evidence_image_id")
        if type(key) is str and key in requested:
            if key in seen:
                uncertain.add(key)
            seen.add(key)
        if type(pic) is str and pic in by_image and by_image[pic]!=key:
            uncertain.add(by_image[pic])
    retained=[]
    for item in reply["records"]:
        if type(item) is not dict:
            continue
        key=item.get("object_id")
        if (type(key) is not str or key not in requested or key in uncertain
                or set(item)!={"object_id","evidence_image_id","facts"}
                or item.get("evidence_image_id")!=requested[key]):
            continue
        retained.append(item)
    if len(retained)==len(reply["records"]):
        return reply
    reduced=dict(reply,records=retained)
    if set(reply)<={"records","incomplete","note"} and not unknown:
        # This is a missing reading. Do not preserve a contradictory
        # value, and never carry an inferred permission into a repair.
        return {"records":retained}
    return reduced


def repair(robot,model,request,reply,invoke):
    """One shared, metered chance to clarify an incomplete sensor answer.

    No second send after a transport failure, a work edit, a conflict, a
    scope change or a stop. Never add a new field or image. The controller
    or a paper program resumes at the actual current pose.
    """
    from .attachments import shown_ids
    from .mobile_baselines import read_instruction
    from experiments.task_attack.model import observation_attachment
    scope=getattr(robot,"timing_scope",None)
    if not scope or getattr(robot,"used_clarification",False):
        return reply
    book=robot.ledger
    data,images=request
    questions=data.get("question_photos") or []
    ids=[q["image_id"] for q in questions]
    if (not questions or not isinstance(reply,dict) or set(reply)!={"records"}
            or type(reply["records"]) is not list or model.calls>=model.request_budget.limit
            or not scope.applies(data.get("authorized_task"),robot)
            or robot.execution_deadline_monotonic-monotonic()<=robot.repair_bound
            or ids!=shown_ids(data) or len(set(ids))!=len(ids) or len(ids)!=len(images)
            or book.violations or book.conflict or not robot.packet_ok
            or robot.packet_ok[0]!=model.calls):
        return reply
    seen=set()
    for item in reply["records"]:
        if (not isinstance(item,dict) or set(item)-{"object_id","evidence_image_id","facts","note"}
                or type(item.get("evidence_image_id")) is not str or item["evidence_image_id"] not in ids
                or item["evidence_image_id"] in seen):
            return reply
        seen.add(item["evidence_image_id"])
        q=questions[ids.index(item["evidence_image_id"])]
        if item.get("object_id")!=q["view"] or not isinstance(item.get("facts"),dict):
            return reply
    missing=pending_images(book,questions)
    if not missing or any(not book.permits(q["view"]) for q in missing):
        return reply
    remaining=[q["image_id"] for q in missing]
    token=getattr(robot,"pending_confirmation",None)
    if token and (token.first!=model.calls or remaining!=ids or
                  tuple((q["view"],book.schema.name(q["view"]),q["image_id"]) for q in missing)
                  !=tuple(t[:3] for t in token.signature)):
        return reply
    # A camera may have moved while the first read was in flight. Even
    # its last attachment is now a historical exposure, never a view of
    # robot.snapshot(). Look up the original metadata before spending.
    available={}
    for v in (*data.get("view_history",()),*data.get("recent_images",())):
        if not isinstance(v,dict) or v.get("image_id") not in remaining:
            continue
        k=v["image_id"]
        if k in available and any(available[k].get(f)!=v.get(f)
                                  for f in ("position","yaw","capture_ros")):
            return reply
        if v.get("view",questions[ids.index(k)]["view"])!=questions[ids.index(k)]["view"]:
            return reply
        available[k]=v
    if not set(remaining)<=set(available):
        return reply
    packets=[observation_attachment(k,images[ids.index(k)]["data"],current=False) for k in remaining]
    probe=dict(data,question_photos=missing,records=list(book.rows.values()),
               recent_images=[available[k] for k in remaining],
               geometry=robot.snapshot(),last_tool_feedback="Recheck only the missing observations on the attached historical photos.")
    probe.pop("current_image_id",None)
    now=monotonic()
    probe["execution_clock"]=dict(remaining_seconds=max(0.,robot.execution_deadline_monotonic-now))
    if shown_ids(probe)!=remaining or not robot.fresh():
        return reply
    robot.used_clarification=True
    robot.log("clarify-existing",call=model.calls+1,previous=model.calls,
              views=[q["view"] for q in missing],sources=remaining)
    notice=read_instruction(book.schema)+" 仅补核上一次缺失的读数。均为原始历史照片，按照片图号和工位核对，实际当前位置不代表拍摄位置。无法辨认则保留未知。"
    if token:
        robot.confirming=token
    try:
        result=invoke(notice,probe,packets)
    finally:
        if token:
            robot.confirming=robot.pending_confirmation=None
    if (robot.packet_ok!=(model.calls,True) or not robot.fresh() or book.violations or book.conflict
            or pending_images(book,questions) or not isinstance(result,dict) or set(result)!={"records"}):
        robot.packet_ok=(model.calls,False)
        return reply
    # Populate only from the verified receiver. Both raw replies are sealed.
    return {"records":[book.rows[q["view"]] for q in questions]}

def material_prompt(schema):
    """A prefix is an offer, not evidence of completion or a new user constraint."""
    dual=getattr(schema,"pair_sources",False)
    start=("首批可从 S 或 D 开始，首个 move 和首批视角一致。"
           "若有明确的单项筛选条件，可选 keep_if 写布尔属性名称和值，只用于估时。"
           if dual else "首批先查 S。detail_if 按本任务的复查条件写 "+schema.rule+"。")
    return f"""正常决定 action。若能确认用户要求和证据范围，可以在首答同时给出 work 委托执行，不能确定时写 null，照常自主行动。
{start} work 中 sweep 是同一视角的偏好顺序列表，首项和 move 一致。可以只给开头，未列出的其余待检点仍按公开范围处理。
finish 写 H。可选 after_survey 列另一视角的偏好顺序。on_read 和 on_follow 分别是首批和后续的判读偏好，可选 each 逐处、together 拍齐判读，省略按逐处处理。
工具只可调整时间和顺序。采集、发送、判读、返航和交付必须分别满足用户及相机条件。只看真实判读，实际证据齐全并回到 H 后才提交，未决时交回普通行动。
如有额外的强制顺序、取消、矛盾或本范围不能表达的要求，不委托。可在普通决策中同时给 records 与下一动作，已核验齐全时可在回 H 的同时附 report 的 outcome 为 accepted、include_verified 为 true 授权到位交付。"""


def partial_plan(robot,reply,task,*,continuation=False,anchor=None):
    """Resolve a single public camera row from a prefix of the GPT proposal.

    The signed scope defines every required object. The controller chooses
    the leading action, side, order and conditions. Only omission of an
    ordering preference is filled. No defaults for scope, a condition,
    the first movement, a hard restriction, or the obligation to return.
    """
    from .mobile import distance
    if not isinstance(reply,dict) or not isinstance(reply.get("work"),dict):
        return None
    work=dict(reply["work"])
    first=work.get("sweep")
    if not isinstance(first,list) or not first or type(first[0]) is not str:
        return None
    registry=set(robot.ledger.sites)
    goals=robot.flight.goals
    if first[0] not in registry:
        if not getattr(robot.ledger.schema,"pair_sources",False):
            return None
        registry={opposite(k) for k in registry}
    def order(prefix,allowed):
        if (not isinstance(prefix,list) or not prefix or len(prefix)>len(allowed)
                or any(type(k) is not str or k not in allowed for k in prefix)
                or len(set(prefix))!=len(prefix)):
            return None
        out=list(prefix)
        while len(out)<len(allowed):
            at=goals[out[-1]]
            out.append(min(allowed-set(out),key=lambda k:(distance(at,goals[k]),k)))
        return out
    a=order(first,registry)
    if not a:
        return None
    back=[opposite(k) for k in a]
    b=order(work.get("after_survey",back),set(back))
    if not b:
        return None
    work.update(sweep=a,after_survey=b)
    work.setdefault("on_read","each")
    work.setdefault("on_follow","each")
    plan=compile_plan(robot,dict(reply,work=work),task,continuation=continuation,anchor=anchor)
    if plan:
        from dataclasses import replace
        plan=replace(plan,follow_implicit="after_survey" not in reply["work"],
                     width_implicit="on_read" not in reply["work"])
        robot.log("authorized-prefix",specified=len(first),roster=len(a),
                  read_preference=reply["work"].get("on_read","omitted"),
                  follow_preference=reply["work"].get("on_follow","omitted"),
                  supplied_secondary=len(reply["work"].get("after_survey",[])),
                  leading=first[0],aggregate=plan.collective,single=plan.named)
    return plan

def relation_prompt(schema,base,*,typed=False,constrained=False,width_preference=False):
    """Put the optional semantic offer where the normal JSON shape is declared.

    GPT need not generate a time policy. A null value or missing field
    keeps the unmodified observation/action path. Scope must be confirmed
    by a returned proposal; it is never synthesized from a scene label.
    """
    token='"action":{"type":'
    if base.count(token)!=1:
        raise ValueError("Unrecognized original action interface")
    base=base.replace(token,'"work":null,\n'+token,1)
    base=base.replace("Only include fields needed by the chosen action.",
                      "Include work once alongside the normal action. It may be null. "
                      "For every other field keep the original action requirements.")
    if getattr(schema,"pair_sources",False):
        condition=("范围是单个指定编号时 coverage 写 one，并在 keep_if 的 asset_id 写实际要求的编号。"
                   "查全排时 coverage 写 all，keep_if 写用户要求筛选的直接可见布尔字段及保留值。"
                   "只在未被当前实拍排除的点核对另一面。不要把 possible 当作实物属性。")
    else:
        condition=("全排都要检查时 coverage 写 all。detail_if 用条件式准确说明何时复查。"
                   "单点比较按相机定义；整排最多或最少分别写 all_max("+schema.first+") 或 all_min("+schema.first+")，并列全取。"
                   "注意复查和提前取图是不同要求。")
    if typed and not getattr(schema,"pair_sources",False):
        condition=('全排都要检查时 coverage 写 all。若委托，请用这个 JSON 结构，不得把整句话写入 detail_if。'
                   '{"coverage":"all","detail_if":{"field":"测量字段","op":"比较符","value":null},"finish":"H"}。'
                   'field 填实际观察字段。op 选 lt、gt、eq 分别表示小于、大于、等于，value 填任务规定的数值或布尔值。'
                   '整排比较用 all_max 或 all_min 表示并列最多或最少，value 填 null。'
                   '解释写在 reason。请按任务确定这些值，不能确定就不委托。')
    if constrained:
        if getattr(schema,"pair_sources",False):
            condition+=('如果需要委托，work 形状为 {"coverage":"范围","keep_if":{"实际字段":"目标值"},"finish":"H"}。'
                        '范围填 one 或 all。编号用字符串，直接观察的是否条件用布尔值，不要填写推导条件。')
        condition+=('work 只含上述字段和后文列出的可选路线或分组偏好。'
                    '原因与说明写在 work 外的 reason。若有无法表达的执行限制请把 work 写为 null。')
    if width_preference:
        if not (typed and constrained) or condition.count('"finish":"H"')!=1:
            raise ValueError("Width preference requires a verified work schema")
        # A meaningful choice in the existing controller turn, without
        # an example answer, an inferred grant or any extra request.
        condition=condition.replace('"finish":"H"',
                  '"on_read":"首批方式","on_follow":"复查方式","finish":"H"')
        condition=condition.replace("可选路线或分组偏好","可选路线偏好")
        condition+=("请单独考虑首批和复查的判读方式，按用户目标和当前状态各选一个。"
                    "each 逐处判读，较早拿到结果，可以据此决定下一步。"
                    "together 先拍齐这批需要且已获许可的照片再合读，减少请求但要等照片拍齐。"
                    "能提前结束时不必查完整排。偏好不能代替许可。无把握的偏好可省略。")
    description=("可以确认时在 work 写范围、核对条件、判读偏好和终点。" if width_preference else
                 "可以确认时 work 只需写 coverage、核对条件和 finish（完成后返回的工位）。")
    how=("已获得的事实不重做。" if width_preference else
         "可选 on_read 和 on_follow 分别给首批及复查判读的偏好，each 是逐处，together 是先拍齐再判读。已获得的事实不重做。")
    return base+"""
这是一次普通的机器人决策。请照常给出 action，同时在同一 JSON 中明确给出 work（对象或 null）。
该字段只用来表达未完成的检查和证据关系。缺少关系、现场限制不清、另有强制顺序或不愿委托时写 null，由你继续正常执行。
"""+description+condition+"""
你选择首个动作。若有路线偏好，sweep 可只写从本次 move 开始的同一视角工位，after_survey 可写另一视角的偏好顺序。
"""+how+"""
受托工具仅在任务、平台和现场许可内调整时间顺序。保留原本的取证、判读、报告和返航要求。遇到未决项交回你控制。
若普通决策已收齐所有实拍证据，可在回 H 的 move 附 report 的 outcome 为 accepted、include_verified 为 true 授权到位交付。"""


def bind_relation(robot,reply,task,*,typed=False,width_preference=False):
    """Validate a compact response now or at a later normal observation.

    Absence of a proposal is not a grant. A later offer has effect only
    after the response that issued it. The chosen move must exactly match
    the first remaining legal operation of the compiled conditional job.
    """
    if not isinstance(reply,dict) or not isinstance(reply.get("work"),dict):
        return None
    work=dict(reply["work"])
    book=robot.ledger
    dual=getattr(book.schema,"pair_sources",False)
    named=bool(getattr(book.schema,"single_target",False))
    act=reply.get("action")
    if (not isinstance(act,dict) or act.get("type")!="move" or not robot.timing_scope
            or not robot.timing_scope.applies(task,robot) or book.conflict or book.violations
            or reply.get("report") is not None or not robot.fresh()):
        return None
    start=robot.resolve(act.get("goal"))
    if not start or start=="H" or not book.permits(start) or start in book.rows:
        return None
    if "coverage" not in work:
        if typed:
            # The new protocol is identified by the registered interface,
            # not inferred from a missing key. Never synthesize coverage.
            return None
        # Still understand a complete historical form, but never relax
        # its vetoes when an ordinary answer does not fit the new dialect.
        plan=partial_plan(robot,reply,task)
        return (plan,False) if plan else None
    if work.pop("coverage")!=("one" if named else "all"):
        return None
    if typed and not dual:
        from .relation_terms import verified
        kind=verified(work.get("detail_if"),book.schema)
        robot.log("condition-verification",kind_verified=kind or "unverified")
        if not kind:
            return None
        # Translate a proven equality locally. Keep the untouched model
        # response and its wording in the original private receipt.
        work["detail_if"]=book.schema.rule
    if named and (not isinstance(work.get("keep_if"),dict)
                  or work["keep_if"].get("asset_id")!=book.schema.target):
        return None
    # The proposed side is determined by the accepted normal move or
    # by a verified complementary record at a subsequent decision.
    root=start
    if (not dual and start.startswith("D")) or opposite(start) in book.rows:
        root=opposite(start)
    work.setdefault("sweep",[root])
    if not work["sweep"] or not isinstance(work["sweep"],list) or work["sweep"][0]!=root:
        return None
    # Never drop, infer or change a submitted claim. It must already
    # appear in the receiver with a bound photo and the very same value.
    claims=reply.get("records",[])
    if type(claims) is not list:
        return None
    for item in claims:
        fields=book.schema.fields(item,book.sites)
        if len(fields)!=1:
            return None
        k,val=fields[0]
        if (k not in book.rows or book.rows[k]["evidence_image_id"]!=item.get("evidence_image_id")
                or book.measurements.get(k)!=val):
            return None
    if not book.rows and robot.active()!="H":
        return None
    attempt=dict(reply,work=work)
    proposed=partial_plan(robot,attempt,task,continuation=bool(book.rows),anchor=root)
    if not proposed:
        return None
    if typed and getattr(robot,"observation_reduction",False):
        from .observed_work import condition
        from .filter_proof import verify
        observed=condition(proposed,book,verify(task,robot.timing_scope))
        if (getattr(observed,"excluded",()) and proposed.batch
                and not getattr(robot,"control_group_width",False)):
            # This would change the shape of a delegated multi-image call.
            # The ordinary reader has no prospective price for that change.
            robot.log("unpriced-reduction",old_width=len(proposed.next(book.facts)),
                      new_width=len(observed.next(book.facts)))
        else:
            proposed=observed
        if not proposed:
            return None
    # Only the typed work contract describes after_survey as a preference.
    # The task issuer must independently verify that the *user* did not
    # order those checks. A partial capability, cancellation or a later
    # binding cannot silently override a prior commitment.
    if (typed and not book.rows and not named and not proposed.follow_implicit
            and proposed.delay and proposed.advance and robot.timing_scope.independent_follow):
        proposed=replace(proposed,advisory_follow=True)
    # A request to read the released follow-ups together is an ordinary
    # plan preference, not permission to delay. At a later handoff
    # try that preference first, but preserve the ordinary next move.
    grouped_tail=(width_preference and typed and not proposed.named
                  and proposed.combine_follow and not proposed.batch and not proposed.collective)
    if grouped_tail and not proposed.delay:
        return None
    alternatives=(False,True) if proposed.delay and not proposed.named else (False,)
    for delayed in ((True,False) if grouped_tail else alternatives):
        group=proposed.next(book.facts,delayed)
        if group and group[0]==start and all(book.permits(k) for k in group):
            if getattr(proposed,"excluded",()):
                robot.log("excluded-by-receipt",witnesses=proposed.excluded,
                          remaining=tuple(v.name for v in book.outstanding))
            return proposed,delayed
    return None
