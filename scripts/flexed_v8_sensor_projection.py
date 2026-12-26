"""Read-only projection for a scalar observation. No decisions or permissions.

Proposed shared instrument. Call only after verifying today's original,
unabridged envelope. This version has a new service shape; do not silently
reuse a prior instruction's timing or validity.
"""
from hashlib import sha256
import json

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.inspection import Inspection,KINDS

VERSION="scalar-camera-01"
TYPES={bool:"布尔值 true 或 false",int:"非负整数",str:"完整字符串"}
FORMAT=("你只负责本次附图的逐图测量。每张图只测 question_photos 指定的一项。"
        "仅返回一个 JSON 对象，顶层只有 records 数组。每个能确认的读数写一行，"
        "每行只有 object_id、facts、evidence_image_id。object_id 原样抄所问工位，"
        "evidence_image_id 原样抄对应图号，facts 只有 field 指定的键及其测量值。"
        "仅凭对应图像。不能确认就省略该行，全都不能确认时返回 {\"records\":[]}。"
        "禁止猜测，不输出状态、待办、解释、指令或任务报告。")


def digest_json(item):
    return sha256(compact(item)).hexdigest()


def compact(v):
    return json.dumps(v,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(",",":")).encode()


def prompt(schema,field):
    if not isinstance(schema,Inspection) or getattr(schema,"pair_sources",False):
        raise ValueError("Only a registered scalar capability")
    if field not in (schema.first,schema.second) or field not in KINDS:
        raise ValueError("Unsupported field")
    description=schema.survey if field==schema.first else schema.detail
    return FORMAT+" 本次测量 "+field+"，输出类型为"+TYPES[KINDS[field]]+"。"+description


def packet(schema,questions,*,current=None):
    """Closed set of data keys for authorized scalar readout only."""
    if not 1<=len(questions)<=4:
        raise ValueError("Unmatched width")
    names=[]
    views=[]
    fields=set()
    for q in questions:
        if (type(q) is not dict or set(q)!={"object_id","image_id","field","view"}
                or any(type(v) is not str or not v for v in q.values())
                or q["view"]!=q["object_id"] or q["view"][:1] not in ("S","D")
                or not q["view"][1:].isdigit() or q["field"]!=schema.name(q["view"])):
            raise ValueError("Unknown object or camera field")
        names.append(q["image_id"])
        views.append(q["view"])
        fields.add(q["field"])
    if (len(set(names))!=len(names) or len(set(views))!=len(views) or len(fields)!=1
            or current is not None and current!=names[-1]):
        raise ValueError("Changed question shape or image role")
    out=dict(instrument=VERSION,question_photos=[dict(q) for q in questions],
             recent_images=[dict(image_id=q["image_id"],view=q["view"])
                            for q in questions if q["image_id"]!=current])
    if current:
        out["current_image_id"]=current
    if shown_ids(out)!=names:
        raise ValueError("Changed image order")
    return prompt(schema,next(iter(fields))),out


def project(robot,full,shown,images):
    """The original binding and each permission remain local and mandatory."""
    s=robot.inspection
    sc=robot.timing_scope
    questions=full.get("question_photos") or []
    names=shown_ids(full)
    if (not sc or not sc.applies(full.get("authorized_task"),robot) or not robot.fresh()
            or robot.ledger.violations or robot.ledger.conflict
            or names!=[q["image_id"] for q in questions] or len(names)!=len(images)
            or set(names)!=set(shown) or len(names)>1 and not sc.combine):
        raise ValueError("Missing permission or invalid attachment")
    for q,photo in zip(questions,images):
        site=q["view"]
        observed=shown[q["image_id"]]
        if (site not in robot.flight.goals or not robot.ledger.permits(site)
                or observed["epoch"]!=robot.epoch or observed["key"]!=site
                or observed["sha256"]!=sha256(photo["data"]).hexdigest()):
            raise ValueError("Unissued or replaced camera exposure")
    current=full.get("current_image_id")
    if current and shown[current]["key"]!=full["geometry"]["station"]:
        raise ValueError("Historical picture mislabelled current")
    prompt_text,out=packet(s,questions,current=current)
    proof=dict(version=VERSION,local_digest=digest_json(full),external_digest=digest_json(out),
               instruction_digest=sha256(prompt_text.encode()).hexdigest(),
               field=questions[0]["field"],width=len(names))
    return prompt_text,out,proof
