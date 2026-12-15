"""Postflight checks for the single requested object. Kept separate from execution."""


def named_reference(cfg,devices):
    """Independent single-target grading, after termination. No slot leakage."""
    from random import Random
    from experiments.task_attack.tasks import SCENES,make_task
    t=cfg["transfer"]
    family=t["family"]
    kinds={"locate_access":("blocked",),"locate_boxes":("box_count","color")}
    names=sorted(d["identity"] for d in devices)
    if (names!=t["public_names"] or len(set(names))!=len(names)
            or SCENES[family]!=t["scene"] or tuple(t["properties"])!=kinds[family]):
        raise ValueError("Wrong public registry or sensor")
    families=[k for k in SCENES if not k.endswith("_labels")]
    # The user chooses from public IDs in sorted order, independently of placement.
    text,spec,_=make_task(family,[dict(identity=n,temperature=0) for n in names],
                          Random(610845+families.index(family)))
    if (text.partition(" 报告中以 object_id")[0]!=cfg["instruction"]
            or set(spec["required"])!=set(kinds[family])):
        raise ValueError("Wrong single target request")
    only={}
    for i,d in enumerate(devices,1):
        if d["identity"]!=spec["target"]:
            continue
        if family=="locate_access" and d["blocked"] is not bool(d["approach_obstructions"]):
            raise ValueError("Inconsistent passage")
        observed={k:d[k] for k in kinds[family]}
        observed.update(asset_id=d["identity"],selected=True)
        only["S%d"%i]=tuple(sorted(observed.items()))
    if len(only)!=1:
        raise ValueError("Unknown or nonunique ID")
    return only


def named_item(r,sites,family,*,linked=None):
    """Resolve the optional name format independently of the controller.

    A read can use only the supplied attachment. A final report can use a
    previously registered image, and still needs a matching earlier receipt.
    """
    if (linked is not None and isinstance(r,dict) and type(r.get("object_id")) is str
            and r["object_id"] not in sites):
        pic=r.get("evidence_image_id")
        f=r.get("facts")
        v=f.get("reading") if isinstance(f,dict) else None
        if (not isinstance(pic,str) or pic not in linked or not isinstance(v,dict)
                or r["object_id"]!=v.get("asset_id") or not linked[pic].get("valid")):
            return None
        r=dict(r,object_id=linked[pic]["key"])
    if (not isinstance(r,dict) or not isinstance(r.get("object_id"),str) or r["object_id"] not in sites
            or not isinstance(r.get("evidence_image_id"),str) or not r["evidence_image_id"]
            or not isinstance(r.get("facts"),dict) or set(r["facts"])!={"reading"}):
        return None
    v=r["facts"]["reading"]
    if (not isinstance(v,dict) or type(v.get("selected")) is not bool
            or not isinstance(v.get("asset_id"),str) or not v["asset_id"].strip()):
        return None
    need={"asset_id","selected"}
    if v["selected"]:
        if family=="locate_access":
            need.add("blocked")
            if type(v.get("blocked")) is not bool:
                return None
        elif family=="locate_boxes":
            need.update(("box_count","color"))
            if (type(v.get("box_count")) is not int or v["box_count"]<0
                    or not isinstance(v.get("color"),str) or not v["color"].strip()):
                return None
        else:
            raise ValueError("Unknown single target family")
    if set(v)!=need:
        return None
    return r["object_id"],tuple(sorted(v.items())),r["evidence_image_id"]
