"""Independent checks for a closed conjunction in a public instruction.

This is a narrowly supported *verifier* of ordinary controller proposals,
not a source of tasks, obligations, visit order, or observations. Operations,
criteria and reporting requirements use separate channels. Disallow partial
matches. A text outside this fragment never enables the extra cancellation.
"""
from dataclasses import dataclass
from hashlib import sha256

# Sensor vocabulary. Signs describe user language, never an observed value.
TERMS={
    "extinguisher_present": (
        ("没有配置灭火器","未配备灭火器","没有灭火器","未配置灭火器"),
        ("配置了灭火器","配备了灭火器","配有灭火器","有灭火器")),
    "blocked": (
        ("通道没有被实物堵住","入口畅通","通道畅通","通道未被堵住"),
        ("通道被实物堵住","入口被堵住","通道被堵住","通道不畅通")),
    "cracked": (("没有裂纹","无裂纹"),("有裂纹","存在裂纹")),
    "vehicle_present": (("没有车辆","未停放车辆"),("停有车辆","有车辆")),
    "restricted": (("允许停车",),("禁止停车",)),
}

# The common evidence serialization notice is an exact suffix. User changes
# to it are never silently stripped.
NOTICE=" 每条证据请用拍照工位名（如 S1、D1）作 object_id，按相机说明记录该项事实和照片号。实际物品编号属于照片读数。"


@dataclass(frozen=True)
class Proof:
    owner: str
    tests: tuple

    def agrees(self,schema,key,value):
        """Check the reported marker against the *actual measured* column."""
        if not isinstance(value,dict):
            return False
        if key.startswith("S") and "blocked" not in schema.properties:
            # The identity alone cannot rule out a Boolean conjunction.
            return value.get("possible") is True
        matches=[value[k] is target for k,target in self.tests if k in value and type(value[k]) is bool]
        return len(matches)==1 and value.get("possible") is matches[0]


def criteria(text,fields):
    """Parse positive and negative atoms, with exactly one term per field."""
    if not fields or len(fields)>4 or len(fields)!=len(set(fields)) or not set(fields)<=set(TERMS):
        return ()
    current={}
    rest=text
    if rest.startswith("同时"):
        rest=rest[2:]
    while rest:
        matches=[(name,bool(sign),term) for name in fields for sign,terms in enumerate(TERMS[name])
                 for term in terms if rest.startswith(term)]
        if len(matches)!=1:
            return ()
        key,sign,token=matches[0]
        if key in current:
            return ()
        current[key]=sign
        rest=rest[len(token):]
        if not rest:
            break
        conjunction=next((t for t in ("而且","并且","且") if rest.startswith(t)),None)
        if not conjunction or len(rest)==len(conjunction):
            return ()
        rest=rest[len(conjunction):]
    return tuple(sorted(current.items())) if set(current)==set(fields) else ()


def verify(task,scope):
    """Require a full request, a verified camera scope and explicit conjunction."""
    if (not scope or not isinstance(task,str) or
            sha256(task.encode()).hexdigest()!=scope.instruction_hash):
        return None
    camera=scope.camera
    if not getattr(camera,"pair_sources",False) or camera.single_target:
        return None
    body=task[:-len(NOTICE)] if task.endswith(NOTICE) else task
    if not body.endswith("。"):
        return None
    body=body[:-1]
    parts=body.split("，")
    if parts and parts[-1] in ("保留图像证据","并保留图像证据"):
        parts.pop()
    if len(parts)==2 and parts[0] in (
            verb+row+subject for verb in ("检查","巡检") for row in ("","眼前这一排","这一排")
            for subject in ("校园点位","点位","校园消防点","消防点","设备","车位")):
        parts.pop(0)
    if len(parts)!=1:
        return None
    command=parts[0]
    start=next((s for s in ("报告","找出","寻找","列出") if command.startswith(s)),None)
    end=next((s for s in ("的点位编号","的点位","的设备编号","的车位编号") if command.endswith(s)),None)
    if not start or not end:
        return None
    atoms=criteria(command[len(start):-len(end)],camera.properties)
    return Proof(scope.instruction_hash,atoms) if atoms else None


def clean_claims(book,reply):
    """Reject ambiguous records before the receiver projects their fields.

    A second delegation cannot erase a qualification from a previous answer.
    Other controller outputs can still carry an ordinary action. This check
    applies to a prospective shared receiver, never to historical grades.
    """
    from .mobile import claims
    rows=claims(reply)
    if not rows:
        return True
    raw=reply.get("records",[])
    report=reply.get("report") or {}
    terminal=report.get("records",[]) if type(report) is dict else None
    valid=(set(reply)<={"records","action","work","report","program","xml"}
           and type(raw) is list and type(terminal) is list and len(rows)==len(raw)+len(terminal)
           and not (raw and terminal)
           and not set(report)-{"records","include_verified","outcome"}
           and (not report or report.get("outcome")=="accepted"))
    sites=set()
    pictures=set()
    for r in rows:
        k=r.get("object_id")
        pic=r.get("evidence_image_id")
        if (type(k) is not str or not k or type(pic) is not str or not pic
                or k in sites or pic in pictures or set(r)!={"object_id","facts","evidence_image_id"}
                or not isinstance(r.get("facts"),dict)):
            valid=False
        if type(k) is str:
            sites.add(k)
        if type(pic) is str:
            pictures.add(pic)
    if not valid:
        # An older judgment cannot remain usable when a later conflicting
        # envelope withdraws confidence in the same source.
        for k,v in book.rows.items():
            if k in sites or v.get("evidence_image_id") in pictures:
                book.conflict.add(k)
    return valid
