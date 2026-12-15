"""Independent postflight checks for the two public camera scopes."""


def reference(cfg,devices):
    from random import Random
    from experiments.task_attack.tasks import SCENES,make_task
    t=cfg["transfer"]
    family=t["family"]
    expected={"locate_order":("one",("box_count","order_count")),"blocked_exit":("all",("blocked",)),
              "shortage":("all",("box_count","order_count")),"overstock":("all",("box_count","order_count")),
              "large_inventory":("all",("box_count",)),"clear_exit":("all",("blocked",)),
              "locate_access":("one",("blocked",)),"order_check":("all",("box_count","order_count")),
              "parking":("all",("vehicle_present","restricted"))}
    names=sorted(d["identity"] for d in devices)
    counts=t.get("provided_counts",{})
    if (names!=t["public_names"] or len(set(names))!=4 or len(names)!=4
            or SCENES[family]!=t["scene"] or (t["scope"],tuple(t["properties"]))!=expected[family]):
        raise ValueError("Changed sensor or coverage")
    if cfg.get("cohort"):
        if family in ("order_check","shortage","overstock"):
            # Reconstruct public quantities independently of the controller.
            import re
            pairs=re.findall(r"(BAY-[0-9]+)需要([0-9]+)箱",cfg["instruction"])
            if counts or [k for k,_ in pairs]!=names:
                raise ValueError("Incomplete user order")
            counts={k:int(s) for k,s in pairs}
    elif family in ("shortage","overstock"):
        # Fixed public orders are reconstructed independently of the robot and
        # of the simulator's unobserved defaults. Check the entire user text.
        declared={"row-cross18":(2,4,1,3),"row-cross19":(4,3,2,1)}
        if counts or not t.get("first_turn_filter"):
            raise ValueError("Quantities must originate in the user order")
        counts=dict(zip(names,declared[cfg["id"]]))
    families=[k for k in SCENES if not k.endswith("_labels")]
    # Orders come from the user's text. No placement-dependent generation.
    seed=920000+int(cfg["id"][-2:]) if cfg.get("cohort") else 610845+families.index(family)
    text,spec,_=make_task(family,[dict(identity=n,temperature=0,order_count=counts.get(n,0)) for n in names],
                          Random(seed))
    if (text.partition(" 报告中以 object_id")[0]!=cfg["instruction"]
            or tuple(k for k in spec["required"] if k!="color")!=expected[family][1]
            or ("color" in spec["required"])!=(t.get("color_when")=="vehicle_present")):
        raise ValueError("Different user request")
    required={}
    for i,d in enumerate(devices,1):
        if t["scope"]=="all":
            from experiments.task_attack.evaluate import _selected
            if "blocked" in spec["required"] and d["blocked"] is not bool(d["approach_obstructions"]):
                raise ValueError("Inconsistent obstruction")
            measured={k:counts[d["identity"]] if k=="order_count" else d[k] for k in spec["required"]
                      if k!="color" or d["vehicle_present"]}
            value=dict(measured,asset_id=d["identity"],selected=_selected(measured,d["identity"],spec))
        elif d["identity"]==spec["target"]:
            if "blocked" in spec["required"] and d["blocked"] is not bool(d["approach_obstructions"]):
                raise ValueError("Inconsistent obstruction")
            measured={k:counts[d["identity"]] if k=="order_count" else d[k] for k in spec["required"]}
            value=dict(measured,asset_id=d["identity"],selected=True)
        else:
            continue
        required["S%d"%i]=tuple(sorted(value.items()))
    if len(required)!=(1 if t["scope"]=="one" else 4):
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
    elif family=="parking":
        need.update(("vehicle_present","restricted"))
        if any(type(v.get(k)) is not bool for k in ("vehicle_present","restricted")):
            return None
        if v["vehicle_present"]:
            need.add("color")
            color=v.get("color")
            if not isinstance(color,str) or not color.isalpha() or not color.isascii() or not color.islower():
                return None
    elif family=="locate_access":
        if v["selected"]:
            need.add("blocked")
            if type(v.get("blocked")) is not bool:
                return None
    elif family=="large_inventory":
        need.add("box_count")
        if type(v.get("box_count")) is not int or v["box_count"]<0:
            return None
    elif family in ("locate_order","shortage","overstock","order_check"):
        if family!="locate_order" or v["selected"]:
            need.update(("box_count","order_count"))
            if any(type(v.get(k)) is not int or v[k]<0 for k in ("box_count","order_count")):
                return None
    else:
        raise ValueError("Unknown camera contract")
    if set(v)!=need:
        return None
    return frame["key"],tuple(sorted(v.items())),pic
