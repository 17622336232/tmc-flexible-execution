"""Separate evaluation of sealed visual probes. No planner imports these scores."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from research.flexed_v8.referee import read,lines
from research.flexed_v8.inspection_referee import expected
from research.flexed_v8.history import digest
from hashlib import sha256
from scripts.flexed_v8_sensor_trial import ROOT,BASE,trial,audit,controls
from scripts.flexed_v8_cohort_report import save_table


def parse(job,reply,sensor):
    """No tolerance for stray status, action, mismatched or duplicate fields."""
    if type(reply) is not dict or set(reply)!={"records"} or type(reply["records"]) is not list:
        return {},"envelope"
    requested={q["view"]:q for q in job["input"]["question_photos"]}
    result={}
    for row in reply["records"]:
        if (type(row) is not dict or set(row)!={"object_id","facts","evidence_image_id"}
                or type(row["object_id"]) is not str or type(row["facts"]) is not dict):
            return {},"schema"
        site=row["object_id"]
        if site not in requested or site in result or requested[site]["image_id"]!=row["evidence_image_id"]:
            return {},"source"
        field=requested[site]["field"]
        if set(row["facts"])!={field} or not sensor.valid(field,row["facts"][field]):
            return {},"type"
        result[site]=row["facts"][field]
    return result,("complete" if set(result)==set(requested) else "missing")


def sealed(job,i):
    """The private raw measurements are kept distinct from final accuracy."""
    ep=ROOT/("q%02d"%i)
    calls=lines(ep/"model_calls.jsonl")
    if not calls:
        return dict(values={},status="unwritten",elapsed=None,upload=None,extra=False)
    if len(calls)!=1:
        raise ValueError("Unexpected repeat")
    c=calls[0]
    if (c["input"]!=job["input"] or sha256(job["prompt"].encode()).hexdigest()!=c["instructions_sha256"]
            or c["image_sha256"]!=[v["digest"] for v in job["items"]]):
        raise ValueError("Unbound instrument")
    duration=c["return_monotonic_seconds"]-c["dispatched_monotonic_seconds"]
    upload=c.get("connection_phase_seconds",{}).get("submitted")
    if not duration>0 or upload is not None and not 0<=upload<=duration:
        raise ValueError("Bad service time")
    reply=c.get("output") or {}
    values,status=parse(job,reply,controls(trial(job["block"]))["inspection"])
    if c.get("error"):
        values,status={},"failed"
    return dict(values=values,status=status,elapsed=duration,upload=upload,extra=bool(set(reply)-{"records"}))


def grade(job,m):
    """Only evaluated after sealing. Check the requested exact source and values."""
    cfg=trial(job["block"])
    ep=BASE/cfg["id"]/"srdrone"
    seals=read(ep/"digests.json")
    for f in ("simulation/private/truth.json","masks.json"):
        if digest(ep/f)!=seals[f]:
            raise ValueError("Score input changed")
    required=expected(cfg,read(ep/"simulation/private/truth.json")["devices"])
    masks=read(ep/"masks.json")
    right=0
    for row in job["items"]:
        q=row["question"]
        k=q["view"]
        witness=masks[q["image_id"]]
        if not (k in required and witness["site"]==k and witness["valid"] and witness["sha256"]==row["digest"]):
            raise ValueError("Insufficient evidence for the control image")
        true=required[k]
        v=m["values"].get(k)
        right+=int(type(true) is type(v) and true==v)
    return right


def comparison(record,indices):
    grouped=defaultdict(list)
    for i in indices:
        job=record["jobs"][i]
        role=job["input"]["question_photos"][0]["field"]
        m=sealed(job,i)
        grouped[job["block"],role].append(dict(m,asked=job["width"],right=grade(job,m)))
    for (n,name),events in grouped.items():
        a=[v for v in events if v["asked"]==1]
        b=[v for v in events if v["asked"]>1]
        width=2 if name=="asset_id" else 4
        raw=low=delta=""
        pair=bool(len(a)==width and len(b)==1 and all(v["status"]=="complete" and v["upload"] is not None
                                                       for v in events))
        consistent=False
        if pair:
            raw=round(sum(j["elapsed"] for j in a)-b[0]["elapsed"],6)
            # A single service can never overlap another model's upload.
            # At most the post-write work in the first (k-1) slots is
            # hidden if the last slot is a barrier. This assumption is
            # explicit and does not apply to an unknown future extension.
            low=round(sum(v["upload"] for v in a[:-1])+a[-1]["elapsed"],6)
            delta=round(low-b[0]["elapsed"],6)
            consistent=({k:v for r in a for k,v in r["values"].items()}==b[0]["values"])
        result=dict(group=n,field=name,width=width,closed=len(events),full_pair=pair,same_answers=consistent)
        for kind,items in (("single",a),("joint",b)):
            result.update({kind+"_"+k:v for k,v in dict(answers=sum(len(x["values"]) for x in items),
                         correct=sum(x["right"] for x in items),extra=sum(x["extra"] for x in items),
                         rejected=sum(x["status"]!="complete" for x in items),
                         failed=sum(x["status"] in ("failed","unwritten") for x in items),
                         seconds=round(sum(x["elapsed"] or 0. for x in items),6)).items()})
        yield dict(result,raw_gain_s=raw,stream_floor_s=low,barrier_gain_s=delta)


def main():
    parser=ArgumentParser()
    parser.add_argument("--table",type=Path)
    opt=parser.parse_args()
    reg=read(ROOT/"registration.json")
    status=audit(reg)
    if len(status)!=len(reg["jobs"]) and (not status or status[-1]["complete"]):
        raise ValueError("Await completion before scoring")
    table=list(comparison(reg,range(len(status))))
    for row in table:
        print(*(row[k] for k in ("group","field","width","single_correct","joint_correct",
                                 "raw_gain_s","barrier_gain_s","same_answers")))
    if opt.table:
        save_table(opt.table,table)


if __name__=="__main__":
    main()
