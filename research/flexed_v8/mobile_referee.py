"""Independent post-seal audit of a complete moving inspection.

This module is not imported by any proposal, pricing or action routine.
Score the original sensor bytes, true physical surface, every request and
the delivered evidence separately from the execution controller.
"""
from collections import Counter
from math import dist, atan2, sin, cos
from pathlib import Path
import re

from .history import digest
from .referee import read, lines
from .schedule import metrics


def geometry(ep,robot,*,transfer=None):
    import numpy as np
    from PIL import Image
    from scripts.continuing_crossworld_views import copied_renderer
    from scripts.continuing_sensor_visibility import bodies,camera
    frames={}
    if transfer:
        from .inspection_referee import visibility
        truth=read(ep/"private/truth.json")
        if truth["scene_name"]!=transfer["scene"]:
            raise ValueError("Wrong registered scene")
    with copied_renderer(ep) as (world,r):
        registry=bodies(world,r)
        for src in sorted(robot.glob("onboard_*.json")):
            meta=read(src)
            key=meta["key"]
            photo=src.with_suffix(".jpg")
            rgb,mask=camera(r,meta)
            with Image.open(photo) as pic:
                agreement=float((np.abs(rgb.astype(float)-np.asarray(pic.convert("RGB"),dtype=float)).max(2)<=18).mean())
            frame=dict(agreement=agreement,sha256=digest(photo),valid=False,site=key)
            if re.fullmatch("[SD][1-6]",key):
                if transfer and transfer["scene"]!="equipment":
                    valid,areas=visibility(registry,mask,key,truth["devices"][int(key[1:])-1],transfer["scene"],
                                           survey=(transfer.get("mode")=="survey" or
                                                   transfer.get("mode")=="paired" and key.startswith("S")))
                    frames[src.stem]=dict(frame,areas=areas,valid=bool(valid and agreement>=.90))
                    continue
                station="equipment_station_%02d"%int(key[1:])
                part="door_surface" if key[0]=="S" else "reference_identity"
                y,x=np.where(mask==registry[(station,part)])
                if len(y):
                    w,h=meta["width"],meta["height"]
                    box=[int(x.min()),int(y.min()),int(x.max()),int(y.max())]
                    visible=box[0]>0 and box[1]>0 and box[2]<w-1 and box[3]<h-1
                    center=abs(float(x.mean())-w/2)<.10*w
                    # Calibrated at 640x360 on separate flights. A sliver,
                    # distant door or the top LOCAL SIGN never qualifies.
                    pixels=len(x)
                    quality=(pixels>=35000 and box[3]-box[1]>=290 if key[0]=="S" else
                             pixels>=12000 and box[2]-box[0]>=250)
                    frame.update(pixels=pixels,bounds=box,valid=bool(visible and center and quality and agreement>=.90))
            frames[src.stem]=frame
    return frames


def close(actual,target):
    a=actual.get("position",actual)
    d=actual["yaw"]-target["yaw"]
    return dist([a[i] for i in "xyz"],[target[i] for i in "xyz"])<=.10 and abs(atan2(sin(d),cos(d)))<=.10


def single_record(r,sites):
    if not isinstance(r,dict) or not isinstance(r.get("object_id"),str) or r["object_id"] not in sites:
        return None
    facts=r.get("facts")
    if not isinstance(facts,dict) or len(facts)!=1:
        return None
    k=r["object_id"]
    pic=r.get("evidence_image_id")
    if not isinstance(pic,str):
        return None
    if type(facts.get("cracked")) is bool:
        return k,facts["cracked"],pic
    if isinstance(facts.get("asset_id"),str) and facts["asset_id"].strip():
        return "D"+k[1:],facts["asset_id"],pic
    return None


def arrival_exposure(movement,camera,first,site,*,bounded):
    """A post-interruption revisit cannot make the initial leg productive."""
    end=next((m[0] for m in movement if m[0]>=first[1]),float("inf")) if bounded else float("inf")
    return next((n for n,rec in camera.items() if rec[0]==site and rec[1]>=first[1] and rec[2]<=end),None)


def survey_reference(cfg,devices):
    """Same complete camera packet across tasks. Choose findings independently.

    Use the fixed instrument's schema solely to validate the measured
    attributes. The task generator decides which rows are user findings.
    This function is never called from a robot decision or simulator reset.
    """
    from .inspection_referee import survey_expected
    from experiments.task_attack.tasks import make_task,SCENES,object_facts
    from experiments.task_attack.evaluate import _selected
    from random import Random
    t=cfg["transfer"]
    if not t.get("explicit_choice"):
        return survey_expected(cfg,devices),t["family"]
    family=t["family"]
    instrument={"campus":"parking","warehouse":"color_search"}[t["scene"]]
    if SCENES[family]!=t["scene"]:
        raise ValueError("Unexpected instrument")
    families=[k for k in SCENES if not k.endswith("_labels")]
    declared=t.get("provided_counts")
    source=devices
    if declared is not None:
        if (set(declared)!={d["identity"] for d in devices}
                or any(type(qty) is not int or qty<0 for qty in declared.values())):
            raise ValueError("Non-exhaustive public order")
        source=[dict(identity=name,order_count=qty,temperature=0) for name,qty in declared.items()]
    text,spec,_=make_task(family,source,Random(610845+families.index(family)))
    if text.partition(" 报告中以 object_id")[0]!=cfg["instruction"]:
        raise ValueError("Does not match the user instruction")
    required={}
    for i,d in enumerate(devices,1):
        obs={k:d[k] for k in t["properties"]}
        if obs[t["color_when"]]:
            obs["color"]=d["color"]
        values=object_facts(d)
        if declared is not None:
            # User quantities supersede unobserved default simulator orders.
            values["order_count"]=obs["order_count"]=declared[d["identity"]]
        picked=_selected(values,d["identity"],spec)
        if picked and not set(spec["required"])<=set(obs):
            raise ValueError("Camera cannot verify this finding")
        obs.update(asset_id=d["identity"],selected=picked)
        required["S"+str(i)]=tuple(sorted(obs.items()))
    if len({d["identity"] for d in devices})!=len(devices):
        raise ValueError("Ambiguous physical identities")
    return required,instrument


def survey_entry(row,sites,instrument,supplied):
    from .inspection_referee import survey_item
    if not supplied:
        return survey_item(row,sites,instrument)
    if (not isinstance(row,dict) or not isinstance(row.get("facts"),dict)
            or set(row["facts"])!={"reading"} or not isinstance(row["facts"]["reading"],dict)):
        return None
    packet=dict(row["facts"]["reading"])
    qty=packet.pop("order_count",None)
    if type(qty) is not int or qty<0:
        return None
    item=survey_item(dict(row,facts=dict(reading=packet)),sites,instrument)
    if not item:
        return None
    k,pairs,pic=item
    return k,tuple(sorted(pairs+(("order_count",qty),))),pic


def admitted_time(events,index,site,photo,received):
    """Raw rows alone cannot authorise a later query on another image."""
    matches=[v for v in events if v.get("call")==index and v.get("event")=="receipt"]
    if len(matches)!=1:
        return None
    e=matches[0]
    if (site not in e.get("accepted",()) or photo not in e.get("source_ids",())
            or e.get("violations") or e.get("conflict") or not e.get("t",0.)>=received):
        return None
    return e["t"]


def score(folder,cfg):
    from scripts.flexed_v8_report import check_attempts
    run=read(folder/"result.json")
    robot=folder/"private/robot"
    raw=folder/"private/flight"
    events=lines(raw/"flight.jsonl")
    world=folder/"simulation"
    masks=read(folder/"masks.json")
    devices=read(world/"private/truth.json")["devices"]
    transfer=cfg.get("transfer")
    named=(transfer or {}).get("scope")=="one"
    bind_name=named and transfer.get("reference")=="from_photo"
    paired=(transfer or {}).get("mode")=="paired"
    early_camera=cfg.get("local_photography") is True
    if early_camera:
        # Do not infer a new capability from log events or the controller.
        # Only an independently reconstructed, preregistered job can use it.
        from scripts.flexed_v8_generalization import config
        if cfg!=config(int(cfg["id"][-2:])) or paired or named or "material_sha256" not in cfg:
            raise ValueError("Unregistered local exposure authority")
    if paired:
        from .dual_referee import reference
        required,all_truth,parse=reference(cfg,devices,run.get("report"))
        is_release=lambda value:False
        second=None
        bind_name=False
    elif "read_clock_sha256" in cfg:
        from .commission_referee import reference,item as named_item
        required=reference(cfg,devices)
        bind_name=True
        is_release=lambda value:False
        second=None
    elif named:
        from .target_referee import named_reference,named_item
        required=named_reference(cfg,devices)
        parse=lambda row,sites:named_item(row,sites,transfer["family"])
        is_release=lambda value:False
        second=None
    elif transfer and transfer.get("mode")=="survey":
        required,family=survey_reference(cfg,devices)
        parse=lambda row,sites:survey_entry(row,sites,family,"provided_counts" in transfer)
        is_release=lambda value:False
        second=None
    elif transfer:
        from .inspection_referee import expected,item as typed_item,released
        family=transfer["family"]
        required=expected(cfg,devices)
        parse=lambda row,sites:typed_item(row,sites,family)
        is_release=lambda value:released(family,value)
        second={"shortage":"asset_id","cracks":"asset_id","fire_and_access":"extinguisher_present"}[family]
    else:
        parse=single_record
        is_release=lambda value:value is True
        second="asset_id"
        required={}
        for i,d in enumerate(devices,1):
            required["S"+str(i)]=d["cracked"]
            if d["cracked"]:
                required["D"+str(i)]=d["identity"]
    aggregate=(transfer or {}).get("condition",{}).get("op")
    collective=aggregate in ("all_min","all_max")
    sites=({"S%d"%(i+1) for i in range(cfg["count"])} if named or paired else {k for k in required if k[0]=="S"})
    errors=[]
    sends=lines(robot/"sends.jsonl")
    requests=lines(robot/"model_calls.jsonl")
    timeline=lines(robot/"scheduler.jsonl")
    if run.get("error"):
        errors.append(run["error"].get("code") or run["error"]["type"])
    if len(sites)!=cfg["count"] or not events or events[0]["event"]!="start":
        raise ValueError("No identifiable mission")
    try:
        if check_attempts(sends,requests,cfg["per_arm"]):
            errors.append("failed-request")
    except (ValueError,KeyError):
        errors.append("attempt-ledger")
    if run["elapsed"]>cfg["deadline"]:
        errors.append("deadline")
    origin=events[0]
    if transfer:
        from .inspection import stations
        if {k:v for k,v in origin["goals"].items() if k!="H"}!=stations(transfer["scene"],cfg["count"]):
            errors.append("station-map")
    movement=[]
    body=[]
    camera={}
    outstanding=None
    endpoints=[]
    pending=[]
    home_starts=[]
    for e in events:
        event=e["event"]
        if event in ("move_start","camera_start"):
            if outstanding:
                errors.append("concurrent-body")
            outstanding=e
            if event=="move_start":
                if e["key"]=="H" or e["key"].startswith("home-leg-"):
                    home_starts.append(e["t"])
                if e["key"].startswith("D"):
                    pending.append((e["key"],e["t"],"approach"))
        if event in ("move_end","move_failure","camera_end"):
            if not outstanding or e["key"]!=outstanding["key"] or e["t"]<outstanding["t"]:
                raise ValueError("Unpaired flight clocks")
            motion=event!="camera_end"
            body.append((outstanding["t"],e["t"],"move" if motion else "photo",e["key"]))
            if motion:
                movement.append(body[-1])
                if event=="move_end":
                    endpoints.append(e["key"])
                    if not close(e["actual"],outstanding["goal"]):
                        errors.append("pose-tolerance")
            else:
                camera[e["name"]]=(e["key"],outstanding["t"],e["t"],e["sha256"])
                if e["key"].startswith("D"):
                    pending.append((e["key"],outstanding["t"],"capture"))
            outstanding=None
    if outstanding:
        errors.append("unclosed-action")
    travel=sum(b-a for a,b,_,_ in movement)
    if travel>cfg["motion_budget"]:
        errors.append("motion-budget")
    returned=bool(endpoints and endpoints[-1]=="H" and home_starts and close(run["terminal"],origin["goals"]["H"]))
    if not returned:
        errors.append("return")
    bound={}
    for file in robot.glob("onboard_*.json"):
        row=read(file)
        pic=file.stem
        src=row["exposure"]
        original=read(raw/(src+".json"))
        frame=masks[pic]
        key=row["key"]
        if (src not in camera or frame["site"]!=key or row["image_id"]!=pic
                or not original["camera_begin"]<=camera[src][1]<=original["received"]
                or original["received"]>camera[src][2] or row["ros_stamp"]<=row["after"]
                or any(row[k]!=v for k,v in original.items() if k!="image_id")
                or not close(row,origin["goals"][key]) or row["epoch"]!=origin["epoch"]
                or len({camera[src][3],row["sha256"],frame["sha256"],digest(raw/(src+".jpg")),
                        digest(file.with_suffix(".jpg"))})!=1):
            errors.append("camera-binding:"+pic)
            continue
        bound[pic]=dict(key=key,sha256=row["sha256"],valid=frame["valid"],
                        start=camera[src][1],finish=camera[src][2],exposure=src)
    services=[]
    support={}
    from .reuse_referee import valid as valid_reuse, EVENTS
    if cfg.get("same_exposure_lookup") or any(r["event"] in EVENTS for r in timeline):
        try:
            refs=lines(robot/"baseline.jsonl")
            verified=valid_reuse(cfg,run,timeline,requests,bound,refs,admitted_time,parse,sites)
        except (KeyError,AttributeError,ValueError,IndexError,TypeError,OverflowError):
            verified=False
        if not verified:
            errors.append("unverified-measurement-reuse")
    # The two publicly unrestricted views are open at the start. All
    # other protocols retain the release barrier for the actual reply.
    affirmative=({k:origin["t"] for k in sites} if paired else {})
    readings={}
    admitted_readings={}
    receipt_guard=cfg.get("receipt_guard") is True
    confirmation_times={}
    for index,req in enumerate(requests,1):
        if "dispatched_monotonic_seconds" not in req or "return_monotonic_seconds" not in req:
            errors.append("unconfirmed-dispatch")
            continue
        dispatch=req["dispatched_monotonic_seconds"]
        received=req["return_monotonic_seconds"]
        services.append((dispatch,received,"model",index))
        data=req["input"]
        ids=[e["image_id"] for e in data.get("recent_images",[])]
        if data.get("current_image_id"):
            ids.append(data["current_image_id"])
        actual=req["image_sha256"]
        if len(ids)!=len(actual) or len(set(ids))!=len(ids) or len(ids)>4:
            errors.append("attachment-order")
            continue
        shown={}
        for pic,h in zip(ids,actual):
            src=bound.get(pic)
            if not src or src["sha256"]!=h or src["finish"]>dispatch:
                errors.append("dispatch-binding:"+pic)
                continue
            shown[pic]=src
            if src["key"].startswith("D"):
                pending.append((src["key"],dispatch,"send"))
        reply=req.get("output") or {}
        for block in (reply,reply.get("report") or {}):
            if not isinstance(block,dict) or not isinstance(block.get("records"),list):
                continue
            for r in block["records"]:
                item=(named_item(r,sites,transfer["family"],linked=shown) if bind_name else parse(r,sites))
                if isinstance(r,dict) and isinstance(r.get("facts"),dict) and second in r["facts"]:
                    if not item or item[0][0]!="D":
                        errors.append("invalid-id-record")
                    elif "S"+item[0][1:] not in affirmative:
                        errors.append("read-before-positive")
                if not item:
                    continue
                k,v,pic=item
                src=shown.get(pic)
                if not src or not src["valid"] or src["key"]!=k:
                    continue
                # Early photography gives no authority to expose the pixels
                # to a model. A reply can never license its own attachments.
                if k.startswith("D") and (dispatch if early_camera else src["start"])<affirmative.get("S"+k[1:],float("inf")):
                    errors.append("unauthorized-number")
                    continue
                # Preserve the original raw consistency checks even for
                # unsupported rows. Only the admitted stream grants work.
                activated=(admitted_time(timeline,index,k,pic,received)
                           if receipt_guard and data.get("question_photos") else received)
                if activated is not None:
                    if not collective and k.startswith("S") and is_release(v):
                        affirmative.setdefault(k,activated)
                    admitted_readings.setdefault(k,set()).add(v)
                    confirmation_times.setdefault(item,activated)
                    support.setdefault(item,(received,index))
                if paired:
                    if all_truth.get(k)!=v:
                        errors.append("inconsistent-reading:"+k)
                elif named:
                    # Even an optional search trace cannot silently declare the
                    # wrong physical target or mark the target as a non-match.
                    if dict(v)["asset_id"]!=devices[int(k[1:])-1]["identity"] or dict(v)["selected"]!=(k in required):
                        errors.append("wrong-identity:"+k)
                readings.setdefault(k,set()).add(v)
        if collective:
            from .inspection_referee import selected
            # Apply a barrier to the *whole* answer, including report records.
            # A detail in the final counting answer must never authorize itself.
            active=selected(sites,admitted_readings,aggregate)
            # The latest observed primary determines the whole-row barrier.
            release=max([received]+[t for (k,_,_),t in confirmation_times.items() if k.startswith("S")])
            affirmative={k:affirmative.get(k,release) for k in active}
    for k,t,stage in pending:
        if early_camera and stage in ("approach","capture"):
            primary="S"+k[1:]
            if not any(v[0]==primary and v[2]<=t and v[3] and
                       read(raw/(name+".json")).get("epoch")==origin["epoch"]
                       and digest(raw/(name+".jpg"))==v[3] for name,v in camera.items()):
                errors.append("permission-"+stage+":"+k)
            continue
        if t<affirmative.get("S"+k[1:],float("inf")):
            errors.append("permission-"+stage+":"+k)
    if any(len(v)>1 for v in readings.values()):
        errors.append("conflicting-judgments")
    report=run.get("report") or {}
    if report.get("outcome")!="accepted":
        errors.append("no-accepted-report")
    delivered={}
    evidence={}
    final_time=min(home_starts) if home_starts else run["started"]+run["elapsed"]
    for r in report.get("records",[]) or []:
        item=(named_item(r,sites,transfer["family"],linked=bound) if bind_name else parse(r,sites))
        if item is None:
            errors.append("malformed-delivery")
            continue
        key,v,src=item
        if item not in support or max(support[item][0],confirmation_times[item])>final_time:
            errors.append("unsupported:"+key)
            continue
        expected_values=all_truth if paired else required
        if key not in expected_values or v!=expected_values[key] or type(v)!=type(expected_values[key]):
            errors.append("wrong:"+key)
            continue
        if transfer and key in delivered:
            errors.append("duplicate:"+key)
        delivered[key]=v
        evidence[key]=dict(source=src,exposure=bound[src]["exposure"],call=support[item][1],
                           returned=support[item][0],camera=bound[src]["start"])
    for k in required:
        if k not in delivered:
            errors.append("missing:"+k)
    extra={}
    if paired:
        from .dual_referee import result_list,necessary
        if run.get("findings")!=result_list(all_truth):
            errors.append("user-result")
        indispensable=necessary(required,all_truth,delivered,named)
        extra=dict(audit_rows=len(delivered),secondary_rows=len(set(delivered)-set(required)),
                   indispensable=sorted(indispensable & set(delivered)))
    # An early leg is only adopted when its own exposure has a later
    # evidenced judgment, and the exact source survived final delivery.
    used=[]
    advances=[r for r in timeline if r["event"] in ("advance","advance-followup")]
    for r in advances:
        if paired and r["site"] not in indispensable:
            continue
        picked=evidence.get(r["site"])
        span=next((q for q in services if q[3]==r["step"]),None)
        first=next((m for m in movement if m[0]>=r["t"]),None)
        if not span or not first or first[3]!=r["site"] or not span[0]<=first[0]<span[1]:
            continue
        photo=arrival_exposure(movement,camera,first,r["site"],
                               bounded=cfg.get("policy",{}).get("strict_sweep_receipt",False))
        if picked and photo and picked["exposure"]==photo and picked["call"]>r["step"]:
            used.append(dict(step=r["step"],key=r["site"],source=picked["source"],
                        exposure_before_return=camera[photo][2]<=span[1],call=picked["call"]))
    decisions=[e for e in timeline if e["event"]=="selection"]
    spans=services+body
    if any(a<run["started"] or b>run["started"]+run["elapsed"]+.002 or a>b for a,b,*_ in spans):
        errors.append("clock")
    if not run.get("world_ok"):
        errors.append("world-mismatch")
    return dict(method=run["method"],strict=not errors,failures=sorted(set(errors)),elapsed_s=run["elapsed"],
                restricted_s=cfg["deadline"] if errors else run["elapsed"],sends=len(sends),
                service_s=sum(b-a for a,b,_,_ in services),movement_s=travel,shots=len(camera),
                route=endpoints,return_home=returned,delivered=len(set(delivered)&set(required)),required=len(required),**extra,
                eligible=len(decisions),advances=len(advances),adopted=used,evidence=evidence,
                postponements=sum(e["event"]=="postponed" for e in timeline),
                choices=dict(Counter(q["selected"] for q in decisions)),
                compute_s=sum(q["compute_s"] for q in timeline if q["event"] in ("selection","arrival-choice","survey-choice","transit-choice","return-protection","detail-choice","id-leg-choice","survey-continuation","sweep-renew","sweep-reprice","survey-transfer-choice","pair-delegation")),**metrics(spans))
