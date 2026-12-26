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
    if len(checks)>1 or len(meta)>1:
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
    if len(meta)!=notes["confirmations"]:
        raise ValueError("A reserved confirmation has no evidence")
    return out,{k:notes[k] for k in ("status_holds","status_vetoes","confirmations","confirmed",
                                    "conflicts","unconfirmed","confirmation_ms")}
