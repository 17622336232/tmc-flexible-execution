"""Audit repeat lookup against the real sensor journal, without the scheduler.

The mission verifier has already checked the camera epoch, pixels,
attachment order, point of view, and the validity of every surface.
"""
from hashlib import sha256
from math import isfinite

EVENTS={"reuse-accepted","fresh-observation","fresh-accepted"}


def valid(cfg,run,events,calls,bound,actions,admitted_time,parse,sites):
    check=[v for v in events if v.get("event") in EVENTS]
    if not check and not cfg.get("same_exposure_lookup"):
        return True
    if not check and run["method"] not in ("srdrone","typefly"):
        return True
    if check and (cfg.get("same_exposure_lookup") is not True or not cfg.get("receipt_guard")
                  or run["method"] not in ("srdrone","typefly")):
        return False
    start=run["started"]
    end=start+run["elapsed"]
    task=sha256(cfg["instruction"].encode()).hexdigest()
    def action(v):
        if v.get("op")!="p":
            return None
        x=v["args"][0].strip().replace("｜","|")
        required=x.startswith("fresh:")
        tokens=(x[6:] if required else x).split("|")
        return [s.strip().strip("'\"") for s in tokens],required
    def proof(k,image,index,t):
        if type(index) is not int or not 1<=index<=len(calls):
            return False
        raw=calls[index-1]
        done=raw["return_monotonic_seconds"]
        active=admitted_time(events,index,k,image,done)
        camera=bound.get(image)
        if (not camera or camera["key"]!=k or not camera["valid"] or raw.get("error")
                or active is None or not done<=active<=t):
            return False
        inp=raw["input"]
        issued=[x["image_id"] for x in inp.get("recent_images",[])]
        if inp.get("current_image_id"):
            issued.append(inp["current_image_id"])
        if (issued.count(image)!=1 or len(issued)!=len(raw["image_sha256"])
                or raw["image_sha256"][issued.index(image)]!=camera["sha256"]
                or camera["finish"]>raw["dispatched_monotonic_seconds"]):
            return False
        rows=[r for r in (raw.get("output") or {}).get("records",[]) if r.get("object_id")==k]
        if len(rows)!=1:
            return False
        item=parse(rows[0],sites)
        return bool(item and item[0]==k and item[2]==image)
    probes=[a for a in actions if a.get("event")=="action" and a.get("op")=="p"]
    last=start
    opened=None
    for e in check:
        t=e["t"]
        if not isfinite(t) or not last<=t<=end:
            return False
        last=t
        keys=e["sites"]
        images=e["images"]
        n=e["after"]
        if (type(n) is not int or not 0<=n<=len(calls)
                or any(c["return_monotonic_seconds"]>t for c in calls[:n])
                or any(c["dispatched_monotonic_seconds"]<t for c in calls[n:])
                or not 1<=len(keys)==len(set(keys))==len(images)==len(set(images))<=4):
            return False
        matching=[a for a in probes if a["started"]<=t<=a["ended"]]
        if len(matching)!=1:
            return False
        step=matching[0]
        if action(step)!=(keys,e["event"]!="reuse-accepted"):
            return False
        for k,image in zip(keys,images):
            src=bound.get(image)
            if (not src or k!=src["key"] or src["finish"]>t or
                    any(v["key"]==k and src["finish"]<v["finish"]<=t for v in bound.values())):
                return False
        if e["event"]=="fresh-observation":
            if opened and opened[:2]!=(keys,images):
                return False
            opened=keys,images,n,t
        elif e["event"]=="fresh-accepted":
            if not opened or opened[:2]!=(keys,images) or n<=opened[2]:
                return False
            for k,pic in zip(keys,images):
                if not any(calls[j-1]["dispatched_monotonic_seconds"]>=opened[3] and
                           proof(k,pic,j,t) for j in range(opened[2]+1,n+1)):
                    return False
            opened=None
        else:
            if (opened or e["scope"]!=task or not step.get("ok") or
                    len(e["calls"])!=len(keys) or len(e["exposures"])!=len(keys)):
                return False
            for k,pic,call,token in zip(keys,images,e["calls"],e["exposures"]):
                if (not proof(k,pic,call,t) or call>n or bound[pic]["exposure"]!=token
                        or any(r.get("conflict") or r.get("violations") for r in events
                               if r.get("event")=="receipt" and r["t"]<=t)):
                    return False
    for a in probes:
        if not a.get("ok"):
            continue
        _,fresh=action(a)
        subset=[e["event"] for e in check if a["started"]<=e["t"]<=a["ended"]]
        requests=[q for q in calls if a["started"]<=q["dispatched_monotonic_seconds"]<=a["ended"]]
        if fresh:
            if not requests or subset!=["fresh-observation","fresh-accepted"]:
                return False
        elif (not requests and subset!=["reuse-accepted"]) or (requests and subset):
            return False
    return not opened
