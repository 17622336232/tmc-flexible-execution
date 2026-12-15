"""Read-only analysis of sealed cross-task development groups.

The optional early-submit test reconstructs the evidence at the *received*
return command and independently scores an isolated prefix. No transport,
simulation, ground-truth access in the decision, or changes to the trial.
"""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.history import digest
from research.flexed_v8.inspection import Inspection
from research.flexed_v8.mobile import Ledger
from research.flexed_v8.mobile_referee import score
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit,check_csv


def validate(table):
    """Validate complete paired groups without needing the private sensor files."""
    rows=check_csv(table)
    groups={}
    for r in rows:
        key=r["group"]
        if not key.startswith("row-cross") or len(key)!=11 or not key[-2:].isdigit():
            raise ValueError("Unexpected study")
        groups.setdefault(key,[]).append(r)
    if not groups:
        raise ValueError("No rows")
    out={}
    for key,b in groups.items():
        cfg=read("config/flexed_v8_cross_"+key[-2:]+".json")
        if (key!=cfg["id"] or [r["method"] for r in b]!=cfg["order"]
                or set(cfg["order"])!={"original","srdrone","typefly","flexed"}
                or any(not 0<int(r["dispatched"])<=cfg["per_arm"] or float(r["cap_s"])!=cfg["deadline"]
                       or not cfg["count"]<=int(r["required"])<=2*cfg["count"]
                       or int(r["delivered"])>int(r["required"]) for r in b)):
            raise ValueError("Registration differs or a position is missing")
        by={r["method"]:r for r in b}
        x=by["flexed"]
        out[key]={}
        for m in ("srdrone","typefly","original"):
            baseline=by[m]
            both=x["passed"]==baseline["passed"]=="True"
            savings={k:float(baseline[k])-float(x[k]) for k in
                     ("restricted_s","wait_s","body_s","other_s","dispatched")}
            if both and abs(savings["restricted_s"]-sum(savings[k] for k in ("wait_s","body_s","other_s")))>1e-4:
                raise ValueError("Difference does not reconcile")
            out[key][m]=dict(both=both,restricted_delta_s=savings["restricted_s"],
                saved_fraction=1-float(x["elapsed_s"])/float(baseline["elapsed_s"]) if both else None,
                decomposition=savings if both else None)
    return out


def decide(folder,cfg):
    """Replay only preceding bound receipts up through the first return command."""
    r=folder/"private/robot"
    fl=folder/"private/flight"
    first=lines(fl/"flight.jsonl")[0]
    sites=tuple(k for k in first["goals"] if k.startswith("S"))
    book=Ledger(sites,first["epoch"],schema=Inspection.load(cfg["transfer"]))
    for n,req in enumerate(lines(r/"model_calls.jsonl"),1):
        if req.get("error"):
            return None
        shown={}
        ids=shown_ids(req["input"])
        if len(ids)!=len(req["image_sha256"]) or len(set(ids))!=len(ids):
            raise ValueError("Invalid attachment")
        for name,h in zip(ids,req["image_sha256"]):
            if not name.startswith("onboard_") or not name[8:].isalnum():
                raise ValueError("Unexpected frame name")
            meta=read(r/(name+".json"))
            source=meta["exposure"]
            if not source.startswith("onboard_") or not source[8:].isalnum():
                raise ValueError("Unexpected exposure name")
            raw=read(fl/(source+".json"))
            if (raw["received"]>req["dispatched_monotonic_seconds"] or raw["key"]!=meta["key"]
                    or raw["sha256"]!=h or meta["sha256"]!=h or digest(r/(name+".jpg"))!=h):
                raise ValueError("Unbound receipt")
            shown[name]=raw
        reply=req["output"]
        book.accept(reply,shown,req["return_monotonic_seconds"])
        act=reply.get("action") or {}
        if act.get("type")=="move" and act.get("goal")=="H":
            rep=reply.get("report")
            rows=book.verified_records(rep)
            if rows is None:
                return None
            return n,dict(rep,records=rows),len(rep.get("records") or []),req["return_monotonic_seconds"]
    return None


def prefix_grade(folder,cfg,choice):
    """Audit the same report and original camera at measured arrival. No time score."""
    n,report,explicit,received=choice
    fl=folder/"private/flight"
    robot=folder/"private/robot"
    events=lines(fl/"flight.jsonl")
    stop=next(i for i,e in enumerate(events) if e["event"]=="move_end" and e["key"]=="H")
    end=events[stop]
    if not received<=end["t"]:
        raise ValueError("Late grant")
    result=read(folder/"result.json")
    run=dict(method=result["method"],world_ok=result["world_ok"],started=result["started"],
             terminal=end["actual"],elapsed=end["t"]-result["started"],report=report)
    with TemporaryDirectory() as temp:
        p=Path(temp)
        for q in ("private/robot","private/flight","simulation/private"):
            (p/q).mkdir(parents=True)
        def save(name,rows):
            with (p/name).open("x") as f:
                for entry in rows:
                    f.write(json.dumps(entry,ensure_ascii=False)+"\n")
        write(p/"result.json",run)
        save("private/flight/flight.jsonl",events[:stop+1])
        for name in ("model_calls.jsonl","sends.jsonl"):
            save("private/robot/"+name,lines(robot/name)[:n])
        save("private/robot/scheduler.jsonl",[x for x in lines(robot/"scheduler.jsonl") if x["t"]<=end["t"]])
        exposures={e["name"] for e in events[:stop+1] if e["event"]=="camera_end"}
        masks=read(folder/"masks.json")
        keep={}
        for file in robot.glob("onboard_*.json"):
            meta=read(file)
            if meta["exposure"] in exposures:
                keep[file.stem]=masks[file.stem]
                for source in (file,file.with_suffix(".jpg")):
                    (p/"private/robot"/source.name).symlink_to(source.resolve())
        write(p/"masks.json",keep)
        for k in exposures:
            for ext in (".jpg",".json"):
                (p/"private/flight"/(k+ext)).symlink_to((fl/(k+ext)).resolve())
        ref="simulation/private/truth.json"
        (p/ref).symlink_to((folder/ref).resolve())
        g=score(p,cfg)
    calls=lines(robot/"model_calls.jsonl")
    return dict(prefix_calls=n,explicit=explicit,fields=len(report["records"]),strict=g["strict"],
        failures=g["failures"],required=g["required"],delivered=g["delivered"],
        actual_later_calls=len(calls)-n,observed_tail_service_s=sum(
        r["return_monotonic_seconds"]-r["dispatched_monotonic_seconds"] for r in calls[n:]),
        status="fixed prior receipts and measured flight, no new online outcome")


def replay(groups,out):
    observations=[]
    for key in groups:
        if not key.startswith("row-cross") or len(key)!=11 or not key[-2:].isdigit():
            raise ValueError("Unknown group")
        root=BASE/key
        cfg=read(root/"registration.json")["config"]
        if cfg["id"]!=key:
            raise ValueError("Wrong registration")
        folder=root/"flexed"
        baseline=audit(folder,cfg)
        choice=decide(folder,cfg)
        grade=prefix_grade(folder,cfg,choice) if choice else None
        observations.append(dict(group=key,source=digest(folder/"digests.json"),
                      actual_calls=baseline["dispatched"],actual_passed=baseline["passed"],simulated=grade))
    write(out,dict(model_sends=0,rows=observations))
    return observations


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--public-check",type=Path)
    ap.add_argument("--prefix-out",type=Path)
    ap.add_argument("groups",nargs="*")
    args=ap.parse_args()
    if args.public_check and not args.prefix_out and not args.groups:
        data=validate(args.public_check)
    elif args.prefix_out and args.groups and not args.public_check:
        data=replay(args.groups,args.prefix_out)
    else:
        ap.error("Choose public metrics or sealed prefix audit")
    print(json.dumps(data,indent=2))
