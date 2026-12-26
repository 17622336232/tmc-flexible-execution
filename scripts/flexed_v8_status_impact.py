"""Stress the common interface with the most favourable service-time credit.

Never adopt a raw rejected value. Hold each passing trace fixed. If the
same facts were later admitted on identical exposures, remove only the
blocking time of the verified recovery chain for an optimistic comparator.
No credit for failed missions. This is not a change to a measured grade.
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean
from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.history import digest
from research.flexed_v8.mobile import Ledger
from research.flexed_v8.scalar_read import validated
from research.flexed_v8.task_constraints import safe_observations
from research.flexed_v8.continuation import sensor_only
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_mobile_analysis import clock_data,overlap_at
from scripts.flexed_v8_field_protocol import BASE,GROUPS,study,controls,ARM
from scripts.flexed_v8_cohort_report import save_table


def legacy_projection(sensor,job,shown):
    """Test the pre-change receiving rule, not the missing service outcome.

    Confine eligibility to an empty initial ledger. Later jobs may have
    retained state, so avoid reconstructing anything we cannot prove.
    """
    data=job["input"]
    qs=data.get("question_photos")
    if data.get("records") or not qs or getattr(sensor,"pair_sources",False):
        return None
    book=Ledger(tuple("S%d"%i for i in range(1,5)),next(iter(shown.values()))["epoch"],schema=sensor)
    if any(not book.permits(q["view"]) for q in qs):
        return None
    old=sensor_only(safe_observations(job["output"],qs,book,shown),book.sites)
    return old=={"records":[]}


def restoration(folder,cfg):
    root=folder/"private/robot"
    calls=lines(root/"model_calls.jsonl")
    events=lines(root/"scheduler.jsonl")
    grades=read(folder/"grade.json")
    checks=read(folder/"digests.json")
    for obj in ("grade.json","private/robot/scheduler.jsonl","private/robot/model_calls.jsonl"):
        p=folder/obj
        if (obj in checks)!=(p.is_file()) or p.exists() and digest(p)!=checks[obj]:
            raise ValueError("Changed arm data")
    skill=controls(cfg)["inspection"]
    periods,motion,_=clock_data(folder)
    receipt={v["call"]:v for v in events if v["event"]=="receipt"}
    flags={v["call"]:v["event"] for v in events if v["event"] in ("unsupported-status","status-withheld")}
    removed=set()
    matched=0
    before=0
    unknown=0
    for idx,reason in sorted(flags.items()):
        c=calls[idx-1]
        q=c["input"]["question_photos"]
        ids=shown_ids(c["input"])
        held={i:read(root/(i+".json")) for i in ids}
        if (len(ids)!=len(q) or ids!=[item["image_id"] for item in q]
                or [e["sha256"] for e in held.values()]!=c["image_sha256"]
                or any(digest(root/(i+".jpg"))!=s["sha256"] for i,s in held.items())
                or receipt[idx]["accepted"]):
            raise ValueError("Unbound or admitted rejection")
        projected=legacy_projection(skill,c,held)
        before+=int(projected is True)
        unknown+=int(projected is None)
        if not grades["strict"] or getattr(skill,"pair_sources",False):
            continue
        values=validated(skill,q,dict(records=c["output"].get("records")))
        if not values or len(values)!=len(q):
            continue
        # Same credited IDs, bytes, roles and values for every lost fact.
        proved=[]
        for item in q:
            k=item["view"]
            ref=grades["evidence"].get(k)
            if not ref or ref["call"]<=idx or ref["source"]!=item["image_id"]:
                break
            j=ref["call"]
            rep=calls[j-1]
            seen=shown_ids(rep["input"])
            if (ref["source"] not in seen or rep["image_sha256"][seen.index(ref["source"])]!=held[ref["source"]]["sha256"]
                    or k not in receipt.get(j,{}).get("accepted",())):
                break
            answers=(rep.get("output") or {}).get("records") or []
            if not any(r.get("object_id")==k and r.get("evidence_image_id")==item["image_id"]
                       and r.get("facts")=={item["field"]:values[k]} for r in answers if isinstance(r,dict)):
                break
            proved.append(j)
        if len(proved)!=len(q):
            continue
        lo=idx+1
        hi=max(proved)
        # Include a redundant final recheck by the new program only if
        # it used exactly those same photographs before another skill ran.
        while hi<len(calls):
            more=calls[hi]
            if (not more["input"].get("question_photos") or
                    not set(shown_ids(more["input"]))<=set(ids)):
                break
            hi+=1
        series=set(range(lo,hi+1))
        if (any(not set(receipt.get(j,{}).get("accepted",()))<=set(values) for j in series)
                or any(not set(shown_ids(calls[j-1]["input"]))<=set(ids)
                       for j in series if calls[j-1]["input"].get("question_photos"))):
            continue
        matched+=1
        removed.update(series)
    exposure=sum((p[1]-p[0])-overlap_at([p],motion,grades["method"]) for p in periods if p[3] in removed)
    if not 0<=exposure<=grades["wait_s"]+.0001:
        raise ValueError("Unverified exposure credit")
    return dict(group=cfg["id"],method=grades["method"],strict=grades["strict"],rejected=len(flags),
                legacy_missing_shape=before,prior_undetermined=unknown,identical_later=matched,
                free_slots=len(removed),free_wait_s=round(exposure,6),
                charged_s=round(grades["restricted_s"],6),
                optimistic_s=round(grades["restricted_s"]-exposure,6))


def rows(groups):
    for n in groups:
        cfg=study(n)
        for m in cfg["order"]:
            yield restoration(BASE/cfg["id"]/m,cfg)


def bounds(data):
    grouped=defaultdict(dict)
    for v in data:
        if v["method"] in grouped[v["group"]]:
            raise ValueError("Duplicate arm")
        grouped[v["group"]][v["method"]]=v
    if any(set(v)!=set(ARM) for v in grouped.values()):
        raise ValueError("Missing comparator")
    for arm in ARM[:-1]:
        out={}
        for prop,key in (("actual","charged_s"),("free","optimistic_s")):
            dif=[g[arm][key]-g["flexed"]["charged_s"] for g in grouped.values()]
            out[prop]=(round(mean(dif),5),sum(v>0 for v in dif),sum(v<0 for v in dif))
        yield arm,out


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--end",type=int,choices=GROUPS,default=GROUPS[-1])
    p.add_argument("--table",type=Path)
    a=p.parse_args()
    data=list(rows([n for n in GROUPS if n<=a.end]))
    if a.table:
        save_table(a.table,data)
    print(*(v for v in data if v["rejected"]),sep="\n")
    print(*bounds(data),sep="\n")
