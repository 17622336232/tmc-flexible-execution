"""Post-run comparison of original measurement, optional recheck and evidence.

Rebuild the external packet from the signed local record. Never use the
initial, withheld values as the qualifying answers, even if equal.
"""
from collections import Counter
from hashlib import sha256
from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.confirm_read import differences,exact,pending
from research.flexed_v8.referee import read,lines
from research.flexed_v8.scalar_read import validated
from scripts.flexed_v8_sensor_projection import digest_json,packet
from scripts.flexed_v8_row import public_controls


def dedicated(cfg,root,job,issue,sensor):
    """Reconstruct an admitted *ordinary* narrow read, never a correction."""
    from research.flexed_v8.scalar_read import shape
    from scripts.flexed_v8_mission_protocol import study,PACK,PACK_HASH,digest,load_data
    from scripts.flexed_v8_sensor_projection import VERSION
    if (cfg!=study(95) or root.parents[1].name not in ("srdrone","typefly","flexed")
            or root.parents[2].name!=cfg["id"]
            or digest(PACK)!=PACK_HASH):
        raise ValueError("Unexpected ordinary reader")
    local=issue["local"]
    questions=local["question_photos"]
    prompt,expected=packet(sensor,questions)
    ids=shown_ids(local)
    permitted=load_data(read(PACK))["capabilities"]["scalar_shapes"]
    if (issue["version"]!=VERSION or issue["field"]!="asset_id" or
            any(q["field"]!=issue["field"] or not q["view"].startswith("D") for q in questions)
            or shape(sensor,issue["field"]) not in permitted
            or issue["width"]!=len(questions) or local.get("authorized_task")!=cfg["instruction"]
            or ids!=shown_ids(expected) or ids!=issue["issued_ids"] or job["input"]!=expected
            or issue["local_digest"]!=digest_json(local) or issue["external_digest"]!=digest_json(expected)
            or sha256(prompt.encode()).hexdigest()!=issue["instruction_digest"]
            or job["instructions_sha256"]!=issue["instruction_digest"]
            or issue["image_digest"]!=job["image_sha256"] or len(ids)!=len(job["image_sha256"])
            or not issue["bound_at"]<=job["dispatched_monotonic_seconds"]<
                    job["return_monotonic_seconds"]<=issue["t"]):
        raise ValueError("Invalid ordinary scalar packet")
    for pic,q,h in zip(ids,questions,job["image_sha256"]):
        if not pic.startswith("onboard_") or not pic[8:].isalnum():
            raise ValueError("Invalid evidence name")
        meta=read(root/(pic+".json"))
        if (meta["image_id"]!=pic or meta["sha256"]!=h or meta["key"]!=q["view"]
                or meta["received"]>issue["bound_at"] or digest(root/(pic+".jpg"))!=h
                or pic==local.get("current_image_id") and meta["key"]!=local["geometry"]["station"]):
            raise ValueError("Wrong frame for a dedicated measurement")
    return dict(job,input=local)


def context(cfg,root,calls,events):
    out=[]
    meta={}
    statuses={}
    notes=Counter()
    for e in events:
        if e["event"]=="camera-contract":
            if e["call"] in meta:
                raise ValueError("Duplicate confirmation")
            meta[e["call"]]=e
        if e["event"]=="receipt":
            if e["call"] in statuses:
                raise ValueError("Duplicate receipt")
            statuses[e["call"]]=e
    checks=[e for e in events if e["event"]=="clarify-existing"]
    normal=set()
    if cfg.get("cohort")=="mission-03":
        normal=set(meta)-{e["call"] for e in checks}
    if len(checks)>1 or len(meta)-len(normal)>1:
        raise ValueError("More than one repair")
    notes["status_holds"]=sum(e["event"]=="status-withheld" for e in events)
    notes["status_vetoes"]=sum(e["event"]=="unsupported-status" for e in events)
    sensor=public_controls(cfg)["inspection"]
    for i,c in enumerate(calls,1):
        wire=c["input"]
        if "instrument" not in wire:
            if i in meta:
                raise ValueError("Unverified camera contract")
            out.append(c)
            continue
        if i in normal and i>1:
            out.append(dedicated(cfg,root,c,meta[i],sensor))
            notes["dedicated"]+=1
            continue
        if not cfg.get("receipt_guard") or i<=1 or i not in meta or len(checks)!=1:
            raise ValueError("Unexpected additional camera")
        check=checks[0]
        proof=meta[i]
        original=calls[i-2]
        qs=original["input"]["question_photos"]
        fields=[q["view"] for q in qs]
        local=proof["local"]
        ids=shown_ids(wire)
        prompt,expected=packet(sensor,qs)
        if (not all(v["call"]==i and v["previous"]==i-1 for v in checks)
                or check["sources"]!=ids or check["views"]!=fields or ids!=shown_ids(original["input"])
                or local.get("authorized_task")!=cfg["instruction"] or local.get("current_image_id")
                or local.get("question_photos")!=qs or expected!=wire or shown_ids(local)!=ids
                or proof["issued_ids"]!=ids or proof["local_digest"]!=digest_json(local)
                or proof["external_digest"]!=digest_json(wire)
                or sha256(prompt.encode()).hexdigest()!=c["instructions_sha256"]
                or proof["instruction_digest"]!=c["instructions_sha256"]
                or not proof["image_digest"]==c["image_sha256"]==original["image_sha256"]
                or statuses[i-1]["accepted"] or not original["return_monotonic_seconds"]<=check["t"]
                <=proof["bound_at"]<=c["dispatched_monotonic_seconds"]):
            raise ValueError("Missing evidence, different question, unbound budget or reversed time")
        shown={j:read(root/(j+".json")) for j in ids}
        token=pending(sensor,qs,original.get("output"),shown,i-1)
        if not token or not exact(token,qs,shown,i):
            raise ValueError("Ineligible status attachment")
        notes["confirmations"]+=1
        notes["confirmation_ms"]+=round(1000*(c["return_monotonic_seconds"]-c["dispatched_monotonic_seconds"]),3)
        diff=differences(token,qs,validated(sensor,qs,c.get("output")))
        accepted=set(statuses.get(i,{}).get("accepted",()))
        if diff!=set() or c.get("error"):
            if accepted:
                raise ValueError("Unresolved confirmation was admitted")
            notes["conflicts" if diff else "unconfirmed"]+=1
        elif accepted==set(fields):
            notes["confirmed"]+=1
        else:
            notes["unconfirmed"]+=1
        # Use original local geometry for physical attribution only. Public
        # role and clock information remain identical to actual service logs.
        out.append(dict(c,input=local))
    if len(meta)!=notes["confirmations"]+notes["dedicated"]:
        raise ValueError("A reserved confirmation has no evidence")
    return out,{k:notes[k] for k in ("status_holds","status_vetoes","confirmations","confirmed",
                                    "conflicts","unconfirmed","confirmation_ms")}
