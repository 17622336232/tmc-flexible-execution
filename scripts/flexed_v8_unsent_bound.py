"""Is there time for postponement? Fixed, deliberately favourable ceiling."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from scripts.flexed_v8_revisit_loop import TASKS,BASE,prior,template,read,lines,where,digest
from scripts.flexed_v8_context_measure import save

LOCK="ecdbc5e9e676ec61cbfc2a45fda29f5add31b9bacba6b58d9d1a1ddfb20b1d56"
EVENTS=(("unchanged",None),)+tuple((kind,at) for kind in ("side","terminal") for at in (5,9,14,19,24))


def locked():
    if digest(Path("docs/FLEXED_V8_UNSENT_PROTOCOL.md"))!=LOCK:
        raise ValueError("Register a new protocol for changed questions")


def direct():
    """Count distinct sides actually asked, never infer a request from echoes."""
    for block,name in TASKS:
        cfg,case,b=template(block,name)
        for arm in ("original","flexed","srdrone","typefly"):
            p=BASE/cfg["id"]/name/arm/"private/robot"
            history=lines(p/"model_calls.jsonl")
            skipped={v["photo"] for v in lines(p/"flex.jsonl") if v["event"]=="defer-unsent"}
            for j,r in enumerate(history):
                data=r["input"]
                explicit=data.get("question_photos",[])
                ids=[x["image_id"] for x in data["recent_images"]]+[data["current_image_id"]]
                selected=({x["image_id"] for x in explicit} if explicit else
                          (set(ids)&skipped)|{ids[-1]})
                poses={k:where(read(p/(k+".json")),b.origin) for k in selected}
                if set(poses.values())!={"左侧","右侧"} or len(selected)!=2:
                    continue
                if not selected<=set(ids) or len(set(ids))!=len(ids):
                    raise ValueError("Not an exposed and bound request")
                observed={}
                for row in (r.get("output") or {}).get("records",[]) or []:
                    pic=row.get("evidence_image_id")
                    if (pic in selected and row.get("object_id")==b.names[poses[pic]] and
                            type(row.get("facts",{}).get("visible")) is bool):
                        observed[pic]=row["facts"]["visible"]
                # Strict correctness of this paired reading is checked with the
                # original independent grade, after execution. No mask is sent.
                from experiments.flexible_execution.public_audit import _grade_segmentation
                fields={pose:cat for _,cat,pose in case["referee"]["fields"]}
                actual={pic:_grade_segmentation(p.parents[1]/"scoring",pic+"_"+fields[v])=="positive"
                        for pic,v in poses.items()}
                yield dict(block=block,form=name,method=arm,request=j+1,photos=len(ids),
                           source="explicit" if explicit else "deferred",required=2,
                           returned=len(observed),correct=sum(actual[q]==a for q,a in observed.items()),
                           both=actual==observed,service=r["return_monotonic_seconds"]-r["dispatched_monotonic_seconds"])


def bound(clocks):
    """Local upper bounds conditional on the serial prefix still being shared.

    The counterfactual competitor can hide all motion after the write barrier,
    even on the way back. Cost after a pending recheck excludes unavoidable
    acquisition charged the same way to both. No subsequent failures assumed.
    """
    h=prior()
    for block,name in TASKS:
        _,_,b=template(block,name)
        a,z=b.views
        record=read(clocks/f"{block}-{name}-unchanged-steady-common/private/robot/clock.json")
        spans=record["spans"]
        base=spans[0][0]
        _,(ta,ea), (tz,ez)=[(t-base,e-base) for t,e,k,_ in spans if k=="model"]
        first=next(t-base for t,e,k,label in spans if k=="photo" and label==a)
        if (abs(ea-ta-6)>1e-6 or abs(ez-tz-6)>1e-6):
            raise ValueError("Different baseline")
        # The first archived controls predate the write log. For them the
        # barrier below is a stipulated clock, not an observed timestamp.
        if "writes" in record and (len(record["writes"])!=len(record["events"]) or
             any(abs(w-j["start"]-1.2)>1e-6 for w,j in zip(record["writes"],record["events"]))):
            raise ValueError("Different write delay")
        for kind,at in EVENTS:
            region=("steady" if at is None else "after" if at>=ez else
                    "before" if at<first else "asking-first" if at<ea else
                    "between" if at<tz else "asking-last")
            # Even if the last pose was reached, a stale earlier side leaves
            # two legal unresolved jobs until the second request departs.
            repeat=kind=="side" and region in ("asking-first","between")
            opportunity=not repeat or region=="asking-first"
            start=ta if not repeat else ea if opportunity else tz
            new=(tz-ea if opportunity else
                 median(h["repeat_samples"][z+a])+median(h["captures"]))
            home=0. if opportunity else median(h["repeat_samples"][a+z])
            separate=max(6.,1.2+new)+max(6.,1.2+home)
            for pair in (6.,12.):
                together=new+max(pair,1.2+home)
                yield dict(block=block,form=name,kind=kind,at=at,region=region,
                      renewal_pair_before_last=repeat,unsent_at=start,travel_and_photo=new,
                      finish_leg=home,parallel=separate,merged=together,question_s=pair,
                      gross=separate-together,ratio=(separate-together)/(start+separate))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("clocks",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    locked()
    args.out.mkdir(exist_ok=False)
    actual=list(direct())
    rows=list(bound(args.clocks))
    save(args.out/"check","PAIRS",actual)
    save(args.out/"check","BOUND",rows)
    print(len(actual),sum(x["both"] for x in actual),len(rows))
    for x in rows:
        if x["at"] is None or x["renewal_pair_before_last"] and x["at"]==14:
            print(x["form"],x["region"],x["question_s"],round(x["gross"],3),round(x["ratio"],3))
