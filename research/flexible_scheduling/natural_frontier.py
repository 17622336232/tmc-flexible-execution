"""Discover a bounded visual-presence workflow from prose on the original GPT path.

The user owns the permission and goal. Text from the model never adds either.
Instructions outside the supported grammar fall back to the original controller.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import radians
import re

from .ordinary_frontier import pose_matches


VIEW_NAMES={"正面":"front","侧面":"side","左侧":"left","右侧":"right"}
TURN = re.compile(r"原地(?P<anchor>从起始朝向)?向(?P<direction>[左右])转(?P<angle>[1-9][0-9]{0,2})度(?:后|的朝向)?(?:是|作为|为)(?P<target>侧面|左侧|右侧)")
SUBJECT = re.compile(
    r"(?P<view>正面|侧面|左侧|右侧)(?:照片)?(?:里|中|上)?(?P<verb>是否(?:能)?(?:看见|看到|有)|能否(?:看见|看到)|"
    r"有没有|有无|未看见|未看到|没有|(?:能)?(?:看见|看到)|有)(?P<name>[^，。,；、：？！?\s]{1,28})"
)
SOURCE_CHOICE = re.compile(
    r"(?:请|再)?从(?P<first>正面|侧面|左侧|右侧)或(?P<second>正面|侧面|左侧|右侧)"
    r"任选一张照片[，,](?P<action>看看|检查|确认|判断|报告|核实)(?:这张照片|该照片|里面|图里)"
    r"(?:里|中|上)?(?P<question>有没有|有无|是否有)(?P<name>[^，。,；、：？！?\s]{1,28})"
    r"(?P<switch>，若这张照片无法判定，可以改用另一处的实拍照片)?"
)
ABSENT = {"没有", "未看见", "未看到"}
PRESENT = {"有", "看见", "看到", "能看见", "能看到"}
ASK = re.compile(r"^(?:请)?(?:也|再|分别)?(?P<action>看看|检查|确认|判断|判读|报告|核实)")
EARLY = re.compile(r"(?P<denial>不)?(?:可以|允许|准许)(?:在等待结果时|在等待时|提前|先)(?:提前)?(?:采集|拍摄|保存)(?P<target>侧面|左侧|右侧)(?:原图|照片)")
READ_AHEAD = re.compile(r"(?P<permission>不可以|不允许|不得|禁止|不准|可以|允许|准许)"
                        r"(?:在等待结果时|在等待时|提前|先)(?:提前)?(?P<request>.+)")
FINISH = re.compile(r"(?:最后|结束时)停在(正面|侧面|左侧|右侧)")
REPORT = re.compile(r"(?:请)?(?:报告每项的实际照片来源|每项附实拍照片|看不清就说无法判定|分别报告各项结果|用物品名称作记录标识，布尔字段用 visible)")
UNCONDITIONAL = ((),)


@dataclass(frozen=True)
class VisionField:
    name: str
    view: str | tuple[str, ...]
    any_of: tuple  # OR of AND clauses containing prior (field index, expected Boolean) pairs.
    switch_on_uncertainty: bool = False
    report_if: tuple | None = None

    @property
    def views(self):
        return (self.view,) if isinstance(self.view, str) else self.view

    @property
    def required_if(self):
        return self.any_of if self.report_if is None else self.report_if

    @property
    def can_read_before_report(self):
        return self.report_if is not None and self.any_of == UNCONDITIONAL


@dataclass(frozen=True)
class NaturalFrontier:
    direction: str
    angle_degrees: int
    finish: str
    early_capture: bool
    fields: tuple
    additional_views: tuple = ()

    @property
    def viewpoints(self):
        if self.additional_views:
            return (("front",0,True),*self.additional_views)
        angle=self.angle_degrees if self.direction=="left" else -self.angle_degrees
        return (("front",0,True),("side",angle,self.early_capture))

    @property
    def views(self):
        return tuple(name for name,_,_ in self.viewpoints)

    def capture_granted(self, view):
        return any(name==view and allowed for name,_,allowed in self.viewpoints)


def _simple_name(name):
    return not any(mark in name for mark in (
        "或者", "且", "以及", "同时", "否则", "并注明", "并记录", "不见", "没有", "未看见", "未看到",
        "不得", "禁止", "不准", "不许", "不可", "不应", "必须", "提前", "除非", "但只有", "之后才"))


def _subject(text):
    value = SUBJECT.fullmatch(text)
    if not value or not _simple_name(value["name"]):
        return None
    return (VIEW_NAMES[value["view"]], value["name"]), value["verb"]


def _field(text):
    subject = _subject(ASK.sub("", text, count=1))
    return subject[0] if subject and subject[1] not in ABSENT else None


def _condition(branch, indices):
    expected = {}
    for condition in branch.split("并且"):
        subject = _subject(condition)
        if subject is None:
            return None
        field, verb = subject
        if field not in indices or verb not in PRESENT | ABSENT:
            return None
        index, found = indices[field], verb in PRESENT
        if expected.setdefault(index, found) is not found:
            return None
    return tuple(sorted(expected.items()))


def discover(instruction):
    """Accept explicit visual conditions in supported wording, otherwise keep native behavior."""
    if not isinstance(instruction, str) or len(instruction)>2200:
        return None
    clauses = [c.strip() for c in re.split(r"[。；！!?？\n]", instruction) if c.strip()]
    finish=None
    turns,grants,read_grants={},{},{}
    fields, indices = [], {}
    for c in clauses:
        if c in ("正面是起始朝向", "正面指起始朝向"):
            continue
        turn=TURN.fullmatch(c)
        if turn:
            name=VIEW_NAMES[turn["target"]]
            if name in turns:
                return None
            turns[name]=turn.groupdict()
            continue
        stop=FINISH.fullmatch(c)
        if stop or c in ("最后恢复起始朝向", "结束时恢复起始朝向"):
            if finish is not None:
                return None
            finish=VIEW_NAMES[stop[1]] if stop else "front"
            continue
        grant=EARLY.fullmatch(c)
        if grant:
            name=VIEW_NAMES[grant["target"]]
            if name in grants:
                return None
            grants[name]=grant["denial"] is None
            continue
        read_grant = READ_AHEAD.fullmatch(c)
        if read_grant:
            request = ASK.match(read_grant["request"])
            target = _field(read_grant["request"]) if request and request["action"]!="报告" else None
            if target is None or target in read_grants:
                return None
            read_grants[target] = read_grant["permission"] in ("可以","允许","准许")
            continue
        if REPORT.fullmatch(c):
            continue
        gate = UNCONDITIONAL
        if c.startswith(("若","如果")):
            condition, comma, c = (c[2:] if c.startswith("如果") else c[1:]).partition("，")
            if not comma:
                return None
            c = c[1:] if c.startswith(("就","则","才")) else c
            rows = [_condition(branch, indices) for branch in condition.split("或者")]
            if any(row is None for row in rows):
                return None
            gate = tuple(sorted(set(rows)))
        choice = SOURCE_CHOICE.fullmatch(c)
        if choice:
            if choice["first"] == choice["second"] or not _simple_name(choice["name"]):
                return None
            report_only = choice["action"] == "报告" and gate != UNCONDITIONAL
            field = VisionField(choice["name"], tuple(VIEW_NAMES[choice[v]] for v in ("first", "second")),
                                UNCONDITIONAL if report_only else gate,
                                switch_on_uncertainty=bool(choice["switch"]), report_if=gate if report_only else None)
        else:
            request = ASK.match(c)
            target = _field(c) if request else None
            if target is None or target in indices:
                return None
            indices[target] = len(fields)
            report_only = request["action"] == "报告" and gate != UNCONDITIONAL
            field = VisionField(target[1], target[0], UNCONDITIONAL if report_only else gate,
                                report_if=gate if report_only else None)
        if any(old.name == field.name and (len(old.views) > 1 or choice) for old in fields):
            return None
        fields.append(field)
    for target, allowed in read_grants.items():
        index = indices.get(target)
        if index is None or fields[index].report_if is None:
            return None
        if not allowed:
            fields[index] = replace(fields[index],any_of=fields[index].report_if)
    names={"front",*turns}
    declared = {view for f in fields for view in f.views}
    report_only_fields = {i for i, field in enumerate(fields) if field.report_if is not None}
    # A report-only result used by another obligation can become mandatory even
    # if its own report is forbidden. Leave such mixed duties to the native path.
    if any(parent in report_only_fields for f in fields for clause in f.required_if for parent,_ in clause):
        return None
    if (not turns or finish not in names or len(fields)<2 or not declared-{"front"}
            or not declared<=names or not set(grants)<=turns.keys()
            or any(not 0<int(t["angle"])<=180 for t in turns.values())
            or (len(turns)>1 and not all(t["anchor"] for t in turns.values()))):
        return None
    views=tuple((name,int(row["angle"])*(1 if row["direction"]=="左" else -1),grants.get(name,False))
                for name,row in turns.items())
    if len({degrees%360 for _,degrees,_ in views})!=len(views):
        return None
    _,angle,first_grant=views[0]
    return NaturalFrontier("left" if angle>0 else "right",abs(angle),finish,first_grant,tuple(fields),
                           () if list(turns)==["side"] else views)


def guard_status(guard, previously_observed):
    undecided = False
    for clause in guard:
        if any(type(previously_observed.get(parent)) is bool and previously_observed[parent] is not wanted
               for parent, wanted in clause):
            continue
        if all(previously_observed.get(parent) is wanted for parent, wanted in clause):
            return True
        undecided = True
    return None if undecided else False


def released(plan, previously_observed):
    return {i for i,field in enumerate(plan.fields) if i not in previously_observed
            and guard_status(field.any_of, previously_observed) is True
            and (field.report_if is None or guard_status(field.report_if, previously_observed) is not False)}


def reportable(plan, previously_observed):
    return {i for i,field in enumerate(plan.fields) if guard_status(field.required_if, previously_observed) is True}


def viewpoint_goals(plan, anchor):
    return {name:{**anchor["position"],"yaw":anchor["yaw"]+radians(degrees)}
            for name,degrees,_ in plan.viewpoints}


def source_map(plan, anchor, supplied):
    goals=viewpoint_goals(plan,anchor)
    result = {}
    for source in supplied:
        pose = {**source["position"],"yaw":source["yaw"]}
        matches = [view for view in goals if pose_matches(pose,goals[view],metres=.10,radians_tol=.10)]
        if len(matches)==1:
            result[source["image_id"]] = matches[0]
    return result


def read_ordinary_records(plan, reply, prior, sources):
    """Accept evidence only from the attached camera bound to that named natural-language field."""
    new, rejected, bound_images = {}, set(), {}
    legal = released(plan, prior)
    rows = reply.get("records")
    if not isinstance(rows,list):
        return {}
    for rec in rows:
        if not isinstance(rec,dict) or not isinstance(rec.get("facts"),dict):
            continue
        name, image_id = rec.get("object_id"), rec.get("evidence_image_id")
        if not isinstance(image_id,str):
            continue
        view = sources.get(image_id)
        value = rec["facts"].get("visible")
        if type(value) is not bool:
            continue
        for i, f in enumerate(plan.fields):
            if f.name!=name or view not in f.views or i not in legal:
                continue
            if i in new and (new[i]!=value or (len(f.views)>1 and bound_images[i]!=image_id)):
                rejected.add(i)
            new[i]=value
            bound_images[i]=image_id
    return {i:v for i,v in new.items() if i not in rejected}
