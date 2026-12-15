"""Independent postflight checks for the two public camera scopes."""


def reference(cfg,devices):
    from random import Random
    from experiments.task_attack.tasks import SCENES,make_task
    t=cfg["transfer"]
    family=t["family"]
    expected={"locate_order":("one",("box_count","order_count")),"blocked_exit":("all",("blocked",)),
              "shortage":("all",("box_count","order_count")),"overstock":("all",("box_count","order_count")),
              "large_inventory":("all",("box_count",)),"clear_exit":("all",("blocked",))}
    names=sorted(d["identity"] for d in devices)
    counts=t.get("provided_counts",{})
    if (names!=t["public_names"] or len(set(names))!=4 or len(names)!=4
            or SCENES[family]!=t["scene"] or (t["scope"],tuple(t["properties"]))!=expected[family]):
        raise ValueError("Changed sensor or coverage")
    if family in ("shortage","overstock"):
        # Fixed public orders are reconstructed independently of the robot and
        # of the simulator's unobserved defaults. Check the entire user text.
        declared={"row-cross18":(2,4,1,3),"row-cross19":(4,3,2,1)}
        if counts or not t.get("first_turn_filter"):
            raise ValueError("Quantities must originate in the user order")
        counts=dict(zip(names,declared[cfg["id"]]))
    families=[k for k in SCENES if not k.endswith("_labels")]
    # Orders come from the user's text. No placement-dependent generation.
    text,spec,_=make_task(family,[dict(identity=n,temperature=0,order_count=counts.get(n,0)) for n in names],
                          Random(610845+families.index(family)))
    if (text.partition(" 报告中以 object_id")[0]!=cfg["instruction"]
            or tuple(spec["required"])!=expected[family][1]):
        raise ValueError("Different user request")
    required={}
    for i,d in enumerate(devices,1):
        if t["scope"]=="all":
            from experiments.task_attack.evaluate import _selected
            if "blocked" in spec["required"] and d["blocked"] is not bool(d["approach_obstructions"]):
                raise ValueError("Inconsistent obstruction")
            measured={k:counts[d["identity"]] if k=="order_count" else d[k] for k in spec["required"]}
            value=dict(measured,asset_id=d["identity"],selected=_selected(measured,d["identity"],spec))
        elif d["identity"]==spec["target"]:
            value=dict(asset_id=d["identity"],box_count=d["box_count"],order_count=counts[d["identity"]],selected=True)
        else:
            continue
        required["S%d"%i]=tuple(sorted(value.items()))
    if len(required)!=(1 if family=="locate_order" else 4):
        raise ValueError("Ambiguous registry")
    return required


def item(r,sites,family,*,linked):
    if (not isinstance(r,dict) or type(r.get("object_id")) is not str
            or type(r.get("evidence_image_id")) is not str
            or not isinstance(r.get("facts"),dict) or set(r["facts"])!={"reading"}):
        return None
    v=r["facts"]["reading"]
    pic=r["evidence_image_id"]
    frame=linked.get(pic)
    if (not isinstance(v,dict) or type(v.get("selected")) is not bool or type(v.get("asset_id")) is not str
            or not v["asset_id"].strip() or not frame or not frame["valid"] or frame["key"] not in sites
            or r["object_id"] not in (frame["key"],v["asset_id"])):
        return None
    need={"asset_id","selected"}
    if family in ("blocked_exit","clear_exit"):
        need.add("blocked")
        if type(v.get("blocked")) is not bool or (family=="blocked_exit" and v["blocked"] is not v["selected"]):
            return None
    elif family=="large_inventory":
        need.add("box_count")
        if type(v.get("box_count")) is not int or v["box_count"]<0:
            return None
    elif family in ("locate_order","shortage","overstock"):
        if family!="locate_order" or v["selected"]:
            need.update(("box_count","order_count"))
            if any(type(v.get(k)) is not int or v[k]<0 for k in ("box_count","order_count")):
                return None
    else:
        raise ValueError("Unknown camera contract")
    if set(v)!=need:
        return None
    return frame["key"],tuple(sorted(v.items())),pic
