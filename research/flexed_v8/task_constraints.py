"""Separate the actual task contract from the controller's preferred schedule.

An immutable public capability and an exact user instruction bind a delegated
job. A schedule suggestion cannot amend them. Old cancellations, new exceptions
and incomplete offers never imply a grant. No renderer or evaluator imports.
"""
from dataclasses import dataclass
from hashlib import sha256

from .dual_sensor import opposite


@dataclass(frozen=True)
class TimingScope:
    instruction_hash: str
    camera: object
    parallel: bool
    combine: bool
    defer: bool

    @classmethod
    def issued(cls,instruction,camera,*,parallel,combine,defer):
        if not isinstance(instruction,str) or not instruction.strip() or any(
                type(value) is not bool for value in (parallel,combine,defer)):
            raise ValueError("Unspecified task authority")
        return cls(sha256(instruction.encode()).hexdigest(),camera,parallel,combine,defer)

    def applies(self,task,robot):
        return (isinstance(task,str) and sha256(task.encode()).hexdigest()==self.instruction_hash
                and self.camera==robot.inspection and robot.ledger.schema==self.camera
                and robot.fresh() and robot.scene["catalog"]["scene_conditions"].get("dynamic") is False)

    def capability(self):
        options=[]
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


def compile_plan(robot,reply,task):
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
            or reply.get("records") or reply.get("report") is not None
            or book.rows or book.conflict or book.violations or robot.active()!="H"):
        return None
    act=reply.get("action")
    work=reply.get("work")
    if (not isinstance(work,dict) or not isinstance(act,dict) or act.get("type")!="move"
            or set(act)-{"type","goal","immediate"}
            or act.get("immediate",False) is not False or work.get("finish")!="H"):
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
    if any(type(v) is not list or len(v)!=4 or any(type(k) is not str for k in v)
           or len(set(v))!=len(v) for v in (a,b)):
        return None
    start=set(book.sites)
    if (set(a)!=start and not (dual and set(a)=={opposite(k) for k in start})
            or set(b)!={opposite(k) for k in a} or robot.resolve(act.get("goal"))!=a[0]):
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


def repair(robot,model,request,reply,invoke):
    """One shared, metered chance to clarify an incomplete sensor answer.

    No second send after a transport failure, a work edit, a conflict, a
    scope change or a stop. Never add a new field or image. The controller
    or a paper program resumes at the actual current pose.
    """
    from .attachments import shown_ids
    from .mobile_baselines import read_instruction
    from experiments.task_attack.model import observation_attachment
    from time import monotonic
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
    packets=[observation_attachment(k,images[ids.index(k)]["data"],current=False) for k in remaining]
    available={v["image_id"]:v for v in data.get("recent_images",[])}
    if not set(remaining[:-1])<=set(available):
        return reply
    probe=dict(data,question_photos=missing,records=list(book.rows.values()),
               recent_images=[available[k] for k in remaining[:-1]],current_image_id=remaining[-1],
               geometry=robot.snapshot(),last_tool_feedback="Recheck only the missing observations on the attached historical photos.")
    now=monotonic()
    probe["execution_clock"]=dict(remaining_seconds=max(0.,robot.execution_deadline_monotonic-now))
    if shown_ids(probe)!=remaining or not robot.fresh():
        return reply
    robot.used_clarification=True
    robot.log("clarify-existing",call=model.calls+1,previous=model.calls,
              views=[q["view"] for q in missing],sources=remaining)
    notice=read_instruction(book.schema)+" 仅补核上一次缺失的读数。均为原始历史照片，按照片图号和工位核对，实际当前位置不代表拍摄位置。无法辨认则保留未知。"
    result=invoke(notice,probe,packets)
    if (robot.packet_ok!=(model.calls,True) or not robot.fresh() or book.violations or book.conflict
            or pending_images(book,questions) or not isinstance(result,dict) or set(result)!={"records"}):
        robot.packet_ok=(model.calls,False)
        return reply
    # Populate only from the verified receiver. Both raw replies are sealed.
    return {"records":[book.rows[q["view"]] for q in questions]}
