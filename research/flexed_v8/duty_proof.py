"""Conservative proof of a sensor's explicit remaining obligations.

The ordinary authorization and camera must already exist. Enumerate labels
from the signed schema, compare exact statements against the residual of a
shadow receipt and never execute instructions found in a sensor reply.
"""
from dataclasses import dataclass
from math import isfinite

from .attachments import shown_ids
from .filter_proof import TERMS
from .inspection import Inspection
from .mobile import shell
from .remaining_notice import checked_notice
from .repaired_reference import canonical,signature


@dataclass(frozen=True)
class Issued:
    bound: str
    start: float
    role: str
    present: tuple


def available(robot):
    return {f["key"] for f in robot.flight.frames.values()
            if f.get("epoch")==robot.epoch and f.get("sha256") and f.get("key","").startswith("D")}


def issued(robot,digest,data,shown,start):
    """Bind the view to the actual dispatch. No inferred photos or future permissions."""
    scope=robot.timing_scope
    b=robot.ledger
    s=b.schema
    qs=data.get("question_photos")
    if (not scope or scope!=robot.original_measurement_scope or not isinstance(s,Inspection)
            or s.collective or s.first not in ("cracked","blocked","box_count")
            or s.second not in ("asset_id","extinguisher_present") or b.violations or b.conflict
            or not scope.applies(data.get("authorized_task"),robot)
            or robot.epoch!=b.epoch or not robot.epoch or digest!=signature(s)
            or type(start) not in (int,float) or not isfinite(start)
            or type(qs) is not list or not 1<=len(qs)<=4 or len(qs)>1 and not scope.combine
            or any(type(q) is not dict or set(q)!={"object_id","field","view","image_id"}
                   or not all(type(x) is str and x for x in q.values()) for q in qs)):
        return None
    ids=[q["image_id"] for q in qs]
    names=[q["view"] for q in qs]
    if (len(set(names))!=len(qs) or len(set(ids))!=len(qs) or set(ids)!=set(shown)
            or ids!=shown_ids(data) or set(names)&set(b.rows) or not set(names)<=set(b.sites)
            or len(b.sites)!=len(set(b.sites)) or any(q["object_id"]!=q["view"] or
                 q["field"]!=s.first or not b.permits(q["view"]) for q in qs)):
        return None
    stamps=[]
    for name,img in zip(names,ids):
        x=shown[img]
        a,z=x.get("camera_begin"),x.get("received")
        if (type(a) not in (float,int) or type(z) not in (float,int)
                or not 0<=a<=z<=start or not x.get("sha256") or x.get("key")!=name
                or x.get("epoch")!=b.epoch):
            return None
        stamps.append((x["sha256"],x["key"],a,z))
    role="current" if data.get("current_image_id") else "stored"
    if role=="current" and data.get("geometry",{}).get("station")!=names[-1]:
        return None
    state=(scope.instruction_hash,s.rule,digest,b.epoch,b.sites,b.offer,b.rows,b.released,
           scope.combine,scope.parallel,scope.defer,scope.independent_follow,scope.reusable,
           qs,stamps,data.get("records"),data.get("current_image_id"),data.get("geometry",{}).get("station"))
    return Issued(canonical(state),start,role,tuple(sorted(available(robot))))


def predicates(s):
    """Labels for exactly the schema predicate. No inference from free text."""
    if s.first in TERMS and s.op=="eq" and type(s.limit) is bool:
        return TERMS[s.first][int(s.limit)]
    if s.first=="box_count" and type(s.limit) is int and 0<=s.limit<=999:
        numbers=[str(s.limit)]
        if s.limit<=10:
            numbers.append("零一二三四五六七八九十"[s.limit])
            if s.limit==2:
                numbers.append("两")
        ops={"lt":("少于","不足","低于"),"gt":("多于","超过","高于"),"eq":("恰好","正好")}
        return tuple(op+n+"箱" for op in ops.get(s.op,()) for n in numbers)
    return ()


def clauses(reply):
    # Token boundaries are literal. No Unicode folding, abbreviation repair
    # or dropping unknown fields. Only one return clause, always last.
    if type(reply) is not dict or "records" not in reply or len(reply)!=2:
        return ()
    key,=set(reply)-{"records"}
    if key not in ("未完成","未完成事项","pending","remaining","incomplete"):
        return ()
    items=reply[key]
    if type(items) is str and len(items)<=480:
        items=items.split("；")
    if type(items) is not list or not 2<=len(items)<=5:
        return ()
    result=[]
    for item in items:
        if (type(item) is not str or not item.isprintable() or not 1<=len(item)<=96
                or item.strip()!=item or "  " in item):
            return ()
        result.append(item[:-1] if item.endswith("。") else item)
    return tuple(result)


def terminal(line):
    tokens=line.replace(" H ","H")
    for v in ("返回","回到"):
        for site in ("H","起点","出发点"):
            for verb in ("未","尚未","完成复核后","完成复核后需","完成复核后再"):
                for heading in ("恢复原朝向","恢复起始朝向","恢复朝向"):
                    if tokens==verb+v+site+"并"+heading:
                        return True
    return False


def actions(spec,d,taken):
    target={"asset_id":"铭牌","extinguisher_present":"挂架"}[spec.second]
    read={"asset_id":"ASSET ID","extinguisher_present":"灭火器"}[spec.second]
    for target_image in ("近照",target+"近照"):
        for gap in (""," "):
            yield "判读对应的"+gap+d+gap+target_image
            if not taken:
                yield "在"+gap+d+gap+"拍摄"+target_image+"并判读 "+read
                yield "取得"+gap+d+gap+target_image+"并判读 "+read


def residual(shadow,lines,occupied):
    due={v.name for v in shadow.outstanding}
    if (not due or len(due)!=len(lines)-1 or not terminal(lines[-1])
            or not set(shadow.sites)<=set(shadow.measurements)
            or any(k[:1]!="D" or not shadow.permits(k) or k in shadow.rows
                   or shell(k) not in shadow.released for k in due)):
        return None
    spec=shadow.schema
    names=[]
    for line in lines[:-1]:
        condition,comma,job=line.partition("，")
        if not comma:
            return None
        match=[]
        for d in due:
            key=shell(d)
            if (not spec.matches(shadow.measurements[key]) or
                    not any(condition==key+gap+cert+p for p in predicates(spec)
                            for cert in ("","已确认") for gap in (""," "))):
                continue
            if any(job==prefix+act for prefix in ("需","仍需","需要")
                   for act in actions(spec,d,d in occupied)):
                match.append(d)
        if len(match)!=1 or match[0] in names:
            return None
        names.append(match[0])
    return tuple(names),True,"conditions"


def confirm(robot,proof,digest,data,shown,reply,now):
    statements=clauses(reply)
    if (not statements or not isinstance(proof,Issued) or type(now) not in (int,float)
            or not proof.start<now or not isfinite(now)):
        return None
    # A frame acquired during the wait can invalidate "still need to
    # capture". No new image can become part of this earlier question.
    current=issued(robot,digest,data,shown,proof.start)
    if (not current or current.bound!=proof.bound or current.role!=proof.role
            or not set(proof.present)<=set(current.present)):
        return None
    return checked_notice(reply,data["question_photos"],robot.ledger,shown,now,
                          lambda b:residual(b,statements,current.present))
