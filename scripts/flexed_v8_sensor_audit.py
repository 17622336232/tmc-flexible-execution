"""Count all prior dedicated visual requests. No inference or position selection."""
from argparse import ArgumentParser
from collections import defaultdict
from statistics import median
from pathlib import Path
from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_joint_protocol import BASE,ARM,HISTORY
from scripts.flexed_v8_sensor_projection import packet,compact
from scripts.flexed_v8_cohort_report import save_table


def shapes(groups):
    from research.flexed_v8.inspection import Inspection
    for n in groups:
        home=BASE/("row-cross%02d"%n)
        c=read(home/"registration.json")["config"]
        t=c["transfer"]
        for m in ARM:
            folder=home/m
            seal=read(folder/"digests.json")
            def sealed(p):
                if digest(p)!=seal[str(p.relative_to(folder))]:
                    raise ValueError("Altered historical source")
                return p
            source=folder/"private/robot"
            events={v["call"]:v for v in lines(source/"scheduler.jsonl") if v.get("event")=="receipt"}
            if (source/"scheduler.jsonl").is_file():
                sealed(source/"scheduler.jsonl")
            for i,j in enumerate(lines(sealed(source/"model_calls.jsonl")),1):
                full=j["input"]
                q=full.get("question_photos")
                if not q:
                    continue
                names=shown_ids(full)
                if (full.get("authorized_task")!=c["instruction"] or names!=[a["image_id"] for a in q]
                        or len(names)!=len(j["image_sha256"]) or len(set(names))!=len(names)):
                    raise ValueError("Unbound reading")
                for item,expected in zip(q,j["image_sha256"]):
                    raw=source/(item["image_id"]+".jpg")
                    meta=read(sealed(raw.with_suffix(".json")))
                    if (not digest(sealed(raw))==meta["sha256"]==expected or meta["key"]!=item["view"]
                            or meta["received"]>j["dispatched_monotonic_seconds"]):
                        raise ValueError("Invalid original observation")
                output=j.get("output") or {}
                active=events.get(i,{})
                extra=bool(set(output)-{"records"})
                rejected=not {v["view"] for v in q}<=set(active.get("accepted",()))
                field=q[0]["field"] if len({r["field"] for r in q})==1 else "multiple"
                projected=0
                if t.get("mode") not in ("survey","paired") and field!="multiple" and "first" in t:
                    sensor=Inspection.load(t)
                    hero=full.get("current_image_id")
                    if hero and full.get("geometry",{}).get("station")!=q[-1]["view"]:
                        hero=None
                    prompt,slim=packet(sensor,q,current=hero)
                    if shown_ids(slim)!=names or slim["question_photos"]!=q:
                        raise ValueError("Not the same fields or attachments")
                    projected=len(compact(slim))
                yield dict(group=n,field=field,width=len(q),projected=projected,raw=len(compact(full)),
                           extra=extra,rejected=rejected,failed=bool(j.get("error")))


def summary(rows):
    values=defaultdict(list)
    for row in rows:
        stratum="earlier" if row["group"]<=73 else "current"
        values[stratum,row["field"],row["width"],bool(row["projected"])].append(row)
    for (stratum,field,width,changed),data in sorted(values.items()):
        yield dict(epoch=stratum,field=field,width=width,scalar=changed,
                   layouts=len({v["group"] for v in data}),requests=len(data),
                   old_bytes=median(v["raw"] for v in data),projected_bytes=median(
                      v["projected"] for v in data) if changed else "",
                   extra=sum(v["extra"] for v in data),incomplete=sum(v["rejected"] for v in data),
                   both=sum(v["extra"] and v["rejected"] for v in data),
                   transport=sum(v["failed"] for v in data))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--end",type=int,default=73,choices=range(73,81))
    p.add_argument("--table",type=Path)
    opt=p.parse_args()
    rows=list(shapes(HISTORY+tuple(range(74,opt.end+1))))
    for phase in (False,True):
        era=[r for r in rows if (r["group"]>73)==phase]
        print("current" if phase else "past",len(era))
        for width in (1,2,3,4):
            x=[r for r in era if r["projected"] and r["width"]==width]
            if x:
                print(width,len(x),median(v["raw"] for v in x),median(v["projected"] for v in x),
                      sum(v["extra"] and v["rejected"] for v in x))
    if opt.table:
        save_table(opt.table,list(summary(rows)))
