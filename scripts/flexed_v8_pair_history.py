"""Export only completed previous service durations and observed field values.

Eligibility is defined by the disclosed measurement type. The population
excludes single-target searches, since their questions can omit attributes.
No task identity, grade, physical source, name or current call enters pricing.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from research.flexed_v8.attachments import shown_ids
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit

ROOT=BASE/"covered-skills-01"
SOURCE=ROOT/"prior-services.json"


def build():
    receipts=[]
    blocks=0
    for n in range(1,32):
        if n==11:
            continue
        root=BASE/("row-cross%02d"%n)
        cfg=read(root/"registration.json")["config"]
        t=cfg["transfer"]
        if (cfg["study"]!="development" or cfg["model"]!="gpt-6.1-terra" or cfg["effort"]!="medium"
                or cfg["count"]!=4):
            raise ValueError("Changed sample")
        if t["scene"]!="campus" or t.get("scope")=="one" or not (
                t.get("first")=="blocked" or "blocked" in t.get("properties",[])):
            continue
        blocks+=1
        for m in ("srdrone","typefly","flexed","original"):
            audit(root/m,cfg)
            folder=root/m/"private/robot"
            ok={r["call"]:r["accepted"] for r in lines(folder/"scheduler.jsonl") if r["event"]=="receipt"}
            for i,c in enumerate(lines(folder/"model_calls.jsonl"),1):
                question=c["input"].get("question_photos",[])
                if not question:
                    continue
                views=[r["view"] for r in question]
                if (shown_ids(c["input"])!=[v["image_id"] for v in question] or len(set(views))!=len(views)
                        or len({k[0] for k in views})!=1 or c["model"]!=cfg["model"]
                        or c["reasoning_effort"]!=cfg["effort"]):
                    raise ValueError("Unsupported role")
                field="blocked" if views[0][0]=="S" else "extinguisher_present"
                seconds=c["return_monotonic_seconds"]-c["dispatched_monotonic_seconds"]
                if not 0<seconds<=cfg["policy"]["service_bound"]:
                    raise ValueError("Unbounded role")
                status=(c.get("error") or {}).get("code","complete")
                values=[]
                for item in question:
                    if item["view"] not in ok.get(i,()):
                        continue
                    for row in (c.get("output") or {}).get("records",[]):
                        if row.get("evidence_image_id")!=item["image_id"]:
                            continue
                        value=row["facts"].get("reading",row["facts"]).get(field)
                        if type(value) is bool:
                            values.append(value)
                if len(values)!=len(views):
                    values=[]
                    if status=="complete":
                        status="unresolved"
                receipts.append(dict(block="block%d"%blocks,n=len(views),duration=seconds,field=field,
                                     outcome=values,status=status))
    return receipts


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("mode",choices=["create","verify"])
    ap.add_argument("--out",type=Path,default=SOURCE)
    args=ap.parse_args()
    raw=build()
    if args.mode=="create":
        write(args.out,raw)
    if raw!=read(args.out):
        raise ValueError("Changed clock source")
    print(digest(args.out))
    print(Counter((r["field"],r["n"],r["status"]) for r in raw))
