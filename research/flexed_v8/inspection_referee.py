"""Independent checks for non-equipment tasks. Loaded only by the offline grader.

Never derive a trigger from object presence at runtime. The measurement
and the trigger are checked separately against the sealed contract here.
"""


def expected(config,devices):
    t=config["transfer"]
    fields={}
    if t["family"]=="cracks":
        if t["condition"]!={"op":"eq","value":True} or t["condition"]["value"] is not True:
            raise ValueError("Unverified equipment release")
        for i,d in enumerate(devices,1):
            if type(d.get("cracked")) is not bool:
                raise ValueError("Unknown condition")
            fields["S%d"%i]=d["cracked"]
            if d["cracked"]:
                fields["D%d"%i]=d["identity"]
    elif t["family"]=="shortage":
        op=t.get("condition",{}).get("op","lt")
        if op not in ("lt","all_min","all_max"):
            raise ValueError("Missing reference for requested selection")
        counts=[d["box_count"] for d in devices]
        for i,d in enumerate(devices,1):
            fields["S%d"%i]=d["box_count"]
            if (d["box_count"]<3 if op=="lt" else d["box_count"]==(min(counts) if op=="all_min" else max(counts))):
                fields["D%d"%i]=d["identity"]
    elif t["family"]=="fire_and_access":
        for i,d in enumerate(devices,1):
            # Count either physical obstruction. Do not infer access from
            # a fire-extinguisher model or from plate names.
            blocked=bool(d["approach_obstructions"])
            if d["blocked"] is not blocked:
                raise ValueError("Inconsistent obstruction record")
            fields["S%d"%i]=blocked
            if not blocked:
                fields["D%d"%i]=d["extinguisher_present"]
    else:
        raise ValueError("Unregistered family")
    return fields


def released(family,value):
    if family=="cracks":
        return value is True
    if family=="shortage":
        return type(value) is int and 0<=value<3
    if family=="fire_and_access":
        return value is False
    raise ValueError("Unknown release")


def selected(sites,readings,op):
    """Independent, receipt-level comparison. A missing or disputed count blocks all."""
    if op not in ("all_min","all_max"):
        raise ValueError("Unregistered aggregate")
    if not sites or any(len(readings.get(k,()))!=1 for k in sites):
        return set()
    counts={k:next(iter(readings[k])) for k in sites}
    if any(type(v) is not int or v<0 for v in counts.values()):
        return set()
    return {k for k,v in counts.items() if all(
        v<=other if op=="all_min" else v>=other for other in counts.values())}


def item(r,sites,family):
    if not isinstance(r,dict) or not isinstance(r.get("object_id"),str):
        return None
    k=r["object_id"]
    src=r.get("evidence_image_id")
    f=r.get("facts")
    if (len(k)!=2 or k[0] not in ("S","D") or "S"+k[1:] not in sites
            or not isinstance(src,str) or not src or not isinstance(f,dict) or len(f)!=1):
        return None
    fn,value=next(iter(f.items()))
    name,kind={
        "cracks":{"S":("cracked",bool),"D":("asset_id",str)},
        "shortage":{"S":("box_count",int),"D":("asset_id",str)},
        "fire_and_access":{"S":("blocked",bool),"D":("extinguisher_present",bool)}
    }[family][k[0]]
    if (fn!=name or type(value) is not kind or (kind is str and not value.strip())
            or (kind is int and value<0)):
        return None
    return k,value,src


def visibility(registry,mask,k,d,scene,*,survey=False):
    """Every proof must be from this object's surfaces, including negative claims."""
    import numpy as np
    h,w=mask.shape
    station=scene+"_station_%02d"%int(k[1:])
    sizes={}
    def region(part,pixels,width=1,height=1,center=.5):
        label=registry.get((station,part))
        if label is None:
            return False
        y,x=np.where(mask==label)
        if not len(x):
            return False
        left,top,right,bottom=map(int,(x.min(),y.min(),x.max(),y.max()))
        sizes[part]=[len(x),left,top,right,bottom]
        return (left>0 and right<w-1 and top>0 and bottom<h-1 and len(x)>=pixels
                and right-left+1>=width and bottom-top+1>=height
                and abs((left+right)*.5-w*.5)<=center*w)
    if (w,h)!=(640,360):
        return False,sizes
    if scene=="warehouse":
        if k.startswith("S"):
            # The entire inner rack and every actual box must be identifiable.
            good=all([region("rack_post_"+side,2400,12,205,.21) for side in ("-0.67","0.67")])
            good=all([region("cargo_"+str(i),2400,49,48,.16)
                      for i in range(d["box_count"])]) and good
        else:
            good=region("reference_identity",12000,250,38,.10)
    elif scene=="campus":
        if k.startswith("S"):
            # The two posts and near parking lines rule out an empty patch
            # cropped from the middle of an otherwise occupied entrance.
            good=all([region("exit_post_"+side,440,5,94,.13) for side in ("-0.5","0.5")])
            good=all([region("parking_line_"+side,245,16,48,.20)
                      for side in ("-0.68","0.68")]) and good
            if d["approach_obstructions"]:
                visible=[region(part,1100,40,21,.12) for part in d["approach_obstructions"]]
                good=good and any(visible)
            else:
                good=good and region("parking_back_line",155,80,1,.09)
        elif d["extinguisher_present"]:
            good=region("extinguisher",2100,28,70,.07)
        else:
            good=all([region("extinguisher_bracket",160,2,85,.06),
                      region("extinguisher_mount_-0.43",155,29,3,.07),
                      region("extinguisher_mount_0.2",155,29,3,.07)])
    else:
        raise ValueError("Unregistered camera platform")
    if survey:
        # At each standard full-bay pose, require the actual identity panel
        # independently of the task outcome. A neighboring label is unusable.
        if not k.startswith("S"):
            return False,sizes
        ident=region("reference_identity",1500,88,15,.04)
        if scene=="campus":
            if d["vehicle_present"]:
                visible=region("vehicle",6000,90,55,.06) and region("vehicle_cabin",840,65,25,.06)
            else:
                # An obstruction can hide the back line. Require the line
                # or the full centrally visible nonvehicle obstruction.
                visible=(region("parking_back_line",155,80,1,.09) or
                         region("exit_obstruction",1100,40,21,.12))
            good=good and visible
        good=good and ident
    return bool(good),sizes

def survey_expected(config,devices):
    """Score against the public task generator only after the robot has stopped."""
    from random import Random
    from experiments.task_attack.evaluate import _selected
    from experiments.task_attack.tasks import SCENES,make_task,object_facts
    family=config["transfer"]["family"]
    order=[k for k in SCENES if not k.endswith("_labels")]
    instruction,spec,_=make_task(family,devices,Random(610845+order.index(family)))
    if instruction.partition(" 报告中以 object_id")[0]!=config["instruction"]:
        raise ValueError("Instruction differs from the independently generated request")
    expected={}
    for i,d in enumerate(devices,1):
        r=dict(asset_id=d["identity"],selected=_selected(object_facts(d),d["identity"],spec))
        if family=="parking":
            r.update(restricted=d["restricted"],vehicle_present=d["vehicle_present"])
            if d["vehicle_present"]:
                r["color"]=d["color"]
        elif family=="color_search":
            r["box_count"]=d["box_count"]
            if d["box_count"]>0:
                r["color"]=d["color"]
        else:
            raise ValueError("Unregistered one-pass task")
        expected["S%d"%i]=tuple(sorted(r.items()))
    if len({d["identity"] for d in devices})!=len(devices):
        raise ValueError("Non-unique physical identities")
    return expected


def survey_item(row,sites,family):
    """Use a separate strict field/type check, including false and absent."""
    if (not isinstance(row,dict) or not isinstance(row.get("object_id"),str)
            or row["object_id"] not in sites or not isinstance(row.get("facts"),dict)
            or set(row["facts"])!={"reading"} or not isinstance(row.get("evidence_image_id"),str)
            or not row["evidence_image_id"]):
        return None
    r=row["facts"]["reading"]
    if (not isinstance(r,dict) or not isinstance(r.get("asset_id"),str) or not r["asset_id"].strip()
            or type(r.get("selected")) is not bool):
        return None
    required={"asset_id","selected"}
    if family=="parking":
        if any(type(r.get(k)) is not bool for k in ("vehicle_present","restricted")):
            return None
        required.update(("vehicle_present","restricted"))
        has_color=r["vehicle_present"]
    elif family=="color_search":
        if type(r.get("box_count")) is not int or r["box_count"]<0:
            return None
        required.add("box_count")
        has_color=r["box_count"]>0
    else:
        raise ValueError("Unregistered survey")
    if has_color:
        required.add("color")
        if type(r.get("color")) is not str or not r["color"].strip():
            return None
    if set(r)!=required:
        return None
    return row["object_id"],tuple(sorted(r.items())),row["evidence_image_id"]
