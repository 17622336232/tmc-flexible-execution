"""Independent grading of two unrestricted, differently scoped views.

This module is used only after a flight. Reconstruct the user predicate
from the original benchmark. No control or schedule module is imported.
"""
from random import Random


def parse(row,sites,*,blocked):
    if not isinstance(row,dict):
        return None
    key=row.get("object_id")
    pic=row.get("evidence_image_id")
    facts=row.get("facts")
    if (type(key) is not str or key[:1] not in ("S","D") or "S"+key[1:] not in sites
            or not isinstance(facts,dict) or type(pic) is not str or not pic):
        return None
    if key[0]=="S":
        name="reading"
        columns={"asset_id":str,"possible":bool}
        if blocked:
            columns.update(blocked=bool)
    else:
        name="fixture"
        columns={"possible":bool,"extinguisher_present":bool}
    record=facts.get(name)
    if (set(facts)!={name} or not isinstance(record,dict) or set(record)!=set(columns)
            or any(type(record[k]) is not t for k,t in columns.items())
            or "asset_id" in record and not record["asset_id"].strip()):
        return None
    return key,tuple(sorted(record.items())),pic


def reference(cfg,devices,report):
    from experiments.task_attack.tasks import make_task,object_facts
    from experiments.task_attack.evaluate import _selected
    t=cfg["transfer"]
    family=t["family"]
    names=sorted(d["identity"] for d in devices)
    if (family not in ("fire_safety","fire_and_access","locate_extinguisher") or t["scene"]!="campus"
            or t["mode"]!="paired" or t["public_names"]!=names or len(set(names))!=len(devices)):
        raise ValueError("Unregistered observation space")
    instruction,spec,_=make_task(family,[dict(identity=n,temperature=0) for n in names],
                                  Random(920000+int(cfg["id"][-2:])))
    suffix=""
    if "execution_scope" in cfg:
        # Evidence format is explicit and identical in each user's request.
        suffix=" 每条证据请用拍照工位名（如 S1、D1）作 object_id，按相机说明记录该项事实和照片号。实际物品编号属于照片读数。"
    if (instruction.partition(" 报告中以 object_id")[0]+suffix!=cfg["instruction"]
            or spec["required"]!=t["properties"] or bool(spec.get("target"))!=(t["scope"]=="one")):
        raise ValueError("Changed predicate or demand")
    target=spec.get("target")
    filters=spec.get("predicate",{})
    blocked="blocked" in spec["required"]
    sites={"S"+str(n+1) for n in range(len(names))}
    claims=report.get("records") if isinstance(report,dict) else None
    if not isinstance(claims,list):
        claims=[]
    delivered={r["object_id"] for r in claims if isinstance(r,dict) and type(r.get("object_id")) is str}
    expected={}
    truth={}
    for i,d in enumerate(devices,1):
        front,side="S%d"%i,"D%d"%i
        identity=d["identity"]
        raw=object_facts(d)
        blocked_value=bool(d["approach_obstructions"])
        if raw["blocked"] is not blocked_value or type(d["extinguisher_present"]) is not bool:
            raise ValueError("Unresolved physical state")
        s=dict(asset_id=identity,possible=not target or target==identity)
        if blocked:
            s.update(blocked=blocked_value,possible=blocked_value is filters["blocked"])
        val=d["extinguisher_present"]
        dval=dict(extinguisher_present=val,possible=bool(target) or val is filters["extinguisher_present"])
        truth[front]=tuple(sorted(s.items()))
        truth[side]=tuple(sorted(dval.items()))
        positive=_selected(raw,identity,spec)
        if positive!=(s["possible"] and dval["possible"]):
            raise ValueError("Disagreement with benchmark")
        if positive:
            expected.update({front:truth[front],side:truth[side]})
        elif not target:
            # Every excluded station needs actual negative evidence.
            # An omitted point or a single positive view is insufficient.
            negative=[k for k in (front,side) if not dict(truth[k])["possible"]]
            witness=next((k for k in negative if k in delivered),negative[0])
            expected[witness]=truth[witness]
    # Additional search records must pass the same quality and source
    # checks, but never increase the minimum evidence count.
    return expected,truth,lambda row,sites:parse(row,sites,blocked=blocked)

def result_list(truth):
    """Expected user-visible findings. Audit evidence is graded separately."""
    observations=[]
    for key,items in truth.items():
        if key.startswith("S"):
            front=dict(items)
            side=dict(truth["D"+key[1:]])
            if front["possible"] and side["possible"]:
                observations.append({k:v for k,v in (*front.items(),*side.items()) if k!="possible"})
    return sorted(observations,key=lambda v:v["asset_id"])


def necessary(required,truth,submitted,named):
    """Marginal necessity among submitted valid sources. Two different
    sufficient negatives at one site are redundant with one another."""
    if named:
        return set(required)
    return {k for k in required if dict(truth[k])["possible"] or
            not any(other[1:]==k[1:] and other!=k and not dict(truth[other])["possible"]
                    for other in submitted)}
