"""Export prior service roles without locations, instructions or observations.

The catalog is fixed to completed gated development blocks through 22.
The feeder is offline. No hidden layout field enters a forecast. Failed
dispatches remain in the role to which the model was actually assigned.
"""
from argparse import ArgumentParser
from pathlib import Path
from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from scripts.flexed_v8_mobile_analysis import BASE,audit
from scripts.flexed_v8_diagnostics import write

BLOCKS=(1,2,3,4,22)
ROOT=BASE/"role-trial-01"
SOURCE=ROOT/"gated-services.json"


def export():
    from research.flexed_v8.attachments import shown_ids
    controls=[]
    probes=[]
    startup=[]
    for idx,i in enumerate(BLOCKS):
        f=BASE/("row-cross%02d"%i)
        cfg=read(f/"registration.json")["config"]
        if (cfg["study"]!="development" or cfg["transfer"].get("mode")=="survey"
                or cfg["count"]!=4 or cfg["model"]!="gpt-6.1-terra" or cfg["effort"]!="medium"):
            raise ValueError("Mismatched experiment")
        block="previous%d"%idx
        for arm in ("flexed","srdrone","typefly"):
            audit(f/arm,cfg)
            p=f/arm/"private/robot"
            calls=lines(p/"model_calls.jsonl")
            receipts={e["call"]:e["accepted"] for e in lines(p/"scheduler.jsonl") if e["event"]=="receipt"}
            startup.append(dict(block=block,failed=bool(calls[0].get("error"))))
            def seconds(c):
                if c["model"]!=cfg["model"] or c["reasoning_effort"]!=cfg["effort"]:
                    raise ValueError("Changed model")
                t=c["return_monotonic_seconds"]-c["dispatched_monotonic_seconds"]
                if not 0<t<=cfg["policy"]["service_bound"]:
                    raise ValueError("Unsupported observed service")
                return t
            if arm=="flexed":
                part=calls[1:5]
                # Four adjacent *controller* decisions. Each asks about one
                # new front with the ordinary two/three image context.
                if len(part)!=4:
                    raise ValueError("Missing rolling controller window")
                valid=True
                for j,c in enumerate(part,2):
                    now=c["input"]
                    key=now["geometry"]["station"]
                    if (not key.startswith("S") or len(c["image_sha256"])!=(2 if j==2 else 3)
                            or now.get("pending_surveys") or now.get("question_photos")):
                        raise ValueError("Mixed request history")
                    valid=valid and key in receipts.get(j,[]) and not c.get("error")
                controls.append(dict(group=block,duration=[seconds(c) for c in part],valid=valid))
                continue
            for j,c in enumerate(calls,1):
                q=c["input"].get("question_photos")
                if not q:
                    continue
                views=[r["view"] for r in q]
                if (shown_ids(c["input"])!=[r["image_id"] for r in q]
                        or len(q)!=len(c["image_sha256"]) or len({k[0] for k in views})!=1):
                    raise ValueError("Unsupported sensor packet")
                error=(c.get("error") or {}).get("code")
                status=error or ("complete" if set(views)==set(receipts.get(j,[])) else "incomplete")
                probes.append(dict(role=views[0][0],n=len(q),block=block,duration=seconds(c),status=status))
    return dict(controls=controls,probes=probes,startup=startup)


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("mode",choices=("create","verify"))
    ap.add_argument("--out",type=Path,default=SOURCE)
    args=ap.parse_args()
    data=export()
    if args.mode=="create":
        write(args.out,data)
    if read(args.out)!=data:
        raise ValueError("Changed service history")
    print("Verified",digest(args.out))
