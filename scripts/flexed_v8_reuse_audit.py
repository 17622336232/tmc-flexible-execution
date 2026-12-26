"""Never reissue a question here. Audit exact prior, live, accepted claims.

Only same-mission, same-ID, same-exposure, same field and same bytes can
count. The later answer and outcome are diagnostic, not reuse criteria.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_stage_bank import layout_checks,instruction
from scripts.flexed_v8_field_protocol import BASE,SOURCES,GROUPS,study,old,ARM
from scripts.flexed_v8_row import public_controls


def serial(r):
    return json.dumps(r,sort_keys=True,ensure_ascii=False,allow_nan=False)


def audit(cfg,method):
    camera=public_controls(cfg)["inspection"]
    robot=BASE/cfg["id"]/method/"private/robot"
    receipts={r["call"]:r for r in lines(robot/"scheduler.jsonl") if r["event"]=="receipt"}
    sites=tuple("S%d"%(i+1) for i in range(cfg["count"]))
    indexed={}
    for i,job in enumerate(lines(robot/"model_calls.jsonl"),1):
        data=job["input"]
        ids=shown_ids(data)
        photos={}
        for key,hexdigest in zip(ids,job["image_sha256"]):
            if not key.startswith("onboard_") or not key[8:].isalnum():
                raise ValueError("Unexpected observation")
            m=read(robot/(key+".json"))
            if (m["image_id"]!=key or hexdigest!=m["sha256"] or digest(robot/(key+".jpg"))!=hexdigest
                    or not m["ros_stamp"]>m["after"] or not m["camera_begin"]<=m["received"]
                    or m["received"]>job["dispatched_monotonic_seconds"]):
                raise ValueError("Mismatched image")
            photos[key]=m
        if len(ids)!=len(photos) or len(ids)!=len(job["image_sha256"]):
            raise ValueError("Duplicate or missing exposure")
        receipt=receipts.get(i,{})
        questions=data.get("question_photos") or []
        asked={q["view"] for q in questions}
        packet=(questions and job["instructions_sha256"]==instruction(camera)
                and data.get("authorized_task")==cfg["instruction"]
                and len(asked)==len(questions) and [q["image_id"] for q in questions]==ids
                and not data.get("last_tool_feedback"))
        raw=(job.get("output") or {}).get("records") or []
        def bound(row,k):
            return (isinstance(row,dict) and row.get("object_id")==k
                    and row.get("evidence_image_id") in photos and photos[row["evidence_image_id"]]["key"]==k
                    and len(camera.fields(row,sites))==1 and camera.fields(row,sites)[0][0]==k)
        if packet and all(k in indexed for k in asked):
            previous=[]
            same=[]
            for q in questions:
                k=q["view"]
                key=q["image_id"]
                number,prior_t,r,saved=indexed[k]
                if (q.get("object_id")!=k or q["field"]!=camera.name(k)
                        or prior_t>job["dispatched_monotonic_seconds"] or saved!=photos[key]
                        or r["evidence_image_id"]!=key or [serial(v) for v in data.get("records",())
                             if v["object_id"]==k]!=[serial(r)]):
                    break
                previous.append(number)
                same.append([serial(v) for v in raw if bound(v,k)]==[serial(r)])
            else:
                yield dict(group=cfg["id"],method=method,request=i,width=len(questions),
                           prior=" ".join(map(str,previous)),equal_later=all(same),
                           later_admitted=asked<=set(receipt.get("accepted",())),
                           later_failed=bool(job.get("error")),
                           service_s=round(job["return_monotonic_seconds"]-job["dispatched_monotonic_seconds"],6))
        if receipt.get("violations") or receipt.get("conflict"):
            break
        for k in receipt.get("accepted",()):
            indexed.pop(k,None)
            candidates=[r for r in raw if bound(r,k)]
            if len(candidates)==1:
                r=candidates[0]
                key=r["evidence_image_id"]
                if key not in receipt["source_ids"]:
                    raise ValueError("Lost receipt")
                indexed[k]=(i,receipt["t"],r,photos[key])


def catalog(end):
    for n in SOURCES+GROUPS:
        if n>end:
            break
        cfg=old(n) if n in SOURCES else study(n)
        layout_checks(BASE/cfg["id"],cfg)
        for m in ARM:
            yield from audit(cfg,m)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--end",choices=GROUPS,type=int,default=GROUPS[-1])
    p.add_argument("--table",type=Path)
    a=p.parse_args()
    rows=list(catalog(a.end))
    if a.table:
        save_table(a.table,rows)
    print(Counter(v["method"] for v in rows),round(sum(v["service_s"] for v in rows),6))
    print(*rows,sep="\n")
