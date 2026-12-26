"""Count actual issued single/multi-detail services by attachment role, no truth.

Do not treat a rejected status as a clean answer. This diagnostic does not
train the controller, and labels, durations per raw call, IDs and image
hashes are not exported. The separate scalar archive has a different prompt.
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median
from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.history import digest
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_stage_bank import HISTORY,input_scope,layout_checks
from scripts.flexed_v8_field_protocol import GROUPS,SOURCES,ARM,BASE
from scripts.flexed_v8_ready_control import archive as fixed
from scripts.flexed_v8_cohort_report import save_table


def observed():
    for n in HISTORY+SOURCES+GROUPS:
        home=BASE/("row-cross%02d"%n)
        cfg=read(home/"registration.json")["config"]
        layout_checks(home,cfg)
        for m in ARM:
            root=home/m/"private/robot"
            trace=lines(root/"scheduler.jsonl")
            receipts=[v for v in trace if v["event"]=="receipt"]
            by_call={v["call"]:v for v in receipts}
            if len(by_call)!=len(receipts):
                raise ValueError("Duplicated receipt")
            for i,job in enumerate(lines(root/"model_calls.jsonl"),1):
                d=job["input"]
                qs=d.get("question_photos") or []
                if not qs or not all(q["view"].startswith("D") for q in qs):
                    continue
                if len({q["field"] for q in qs})!=1:
                    raise ValueError("Mixed detail question")
                sign=by_call.get(i,{})
                ids=[q["image_id"] for q in qs]
                sites={q["view"] for q in qs}
                if (len(sites)!=len(qs) or ids!=shown_ids(d) or len(set(ids))!=len(ids)
                       or len(ids)!=len(job["image_sha256"])):
                    raise ValueError("Ambiguous or incidental photo")
                for q,sha in zip(qs,job["image_sha256"]):
                    p=q["image_id"]
                    if not p.startswith("onboard_") or not p[8:].isalnum():
                        raise ValueError("Unknown source")
                    frame=read(root/(p+".json"))
                    if (frame["key"]!=q["view"] or frame["received"]>job["dispatched_monotonic_seconds"]
                            or frame["sha256"]!=sha or digest(root/(p+".jpg"))!=sha):
                        raise ValueError("Wrong photo or premature dispatch")
                ok=bool(not job.get("error") and sites==set(sign.get("accepted",()))
                      and not sign.get("violations") and not sign.get("conflict"))
                if ok and (not set(ids)<=set(sign["source_ids"]) or
                           sign["t"]<job["return_monotonic_seconds"]):
                    raise ValueError("Unbound detail acceptance")
                sec=job["return_monotonic_seconds"]-job["dispatched_monotonic_seconds"]
                yield ("natural",input_scope(d),qs[0]["field"],len(qs),
                       "current" if d.get("current_image_id") else "historical"),(n,ok,sec)
    for v in fixed()["services"]:
        yield ("fixed","scalar",v["field"],v["n"],"historical"),(
                       v["block"],v["status"]=="complete",v["duration"])


def table(entries):
    groups=defaultdict(list)
    for k,v in entries:
        groups[k].append(v)
    for (source,reader,field,n,kind),cells in sorted(groups.items()):
        yield dict(source=source,reader=reader,field=field,width=n,attachment=kind,
              layouts=len({k for k,_,_ in cells}),attempts=len(cells),acknowledged=sum(x for _,x,_ in cells),
              missing=sum(not x for _,x,_ in cells),median_s=round(median(t for _,_,t in cells),5))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("output",type=Path)
    args=p.parse_args()
    groups=list(table(observed()))
    save_table(args.output,groups)
    print("Calls by instrument and width",
          [(r["reader"],r["field"],r["width"],r["attempts"],r["missing"]) for r in groups])
