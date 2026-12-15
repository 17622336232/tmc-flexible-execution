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
    return validate_rows(check_csv(table))


def validate_rows(rows):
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
        named=cfg["transfer"].get("scope")=="one"
        if (key!=cfg["id"] or [r["method"] for r in b]!=cfg["order"]
                or set(cfg["order"])!={"original","srdrone","typefly","flexed"}
                or any(not 0<int(r["dispatched"])<=cfg["per_arm"] or float(r["cap_s"])!=cfg["deadline"]
                       or (int(r["required"])!=1 if named else not cfg["count"]<=int(r["required"])<=2*cfg["count"])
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


def summary(table):
    """Separate changing protocols, scene mix, and both forms of matched timing."""
    from scripts.flexed_v8_mobile_analysis import paired_history,common_cohort
    rows=check_csv(table)
    groups=validate_rows(rows)
    specs={k:read("config/flexed_v8_cross_"+k[-2:]+".json") for k in groups}
    cohorts={"development":list(groups)}
    for key,cfg in specs.items():
        transfer=cfg["transfer"]
        name=("single_target" if transfer.get("scope")=="one" else
              "one_pass" if transfer.get("mode")=="survey" else
              "compare_all" if transfer["condition"]["op"] in ("all_min","all_max") else "local")
        for tag in (name,transfer["scene"]):
            cohorts.setdefault(tag,[]).append(key)
    def cohort(keys):
        part=[r for r in rows if r["group"] in keys]
        sizes={k:specs[k]["count"] for k in keys}
        matched=paired_history(part,sizes)
        shared=common_cohort(part,sizes)
        own=[r for r in part if r["method"]=="flexed" and r["passed"]=="True"]
        def total(field):
            return sum(float(r[field]) for r in own)
        observed={k:total(k) for k in ("adopted","photographed_while_waiting","deferred","decision_ms",
                                      "elapsed_s","overlap_s","serial_same_trace_s")}
        if abs(observed["elapsed_s"]+observed["overlap_s"]-observed["serial_same_trace_s"])>.0001:
            raise ValueError("Overlap not reconciled")
        return dict(all_four=shared,matched=matched,flexed_on_success=observed,
                    dispatches=sum(int(r["dispatched"]) for r in part))
    return {name:cohort(keys) for name,keys in cohorts.items()}


def sequential_budget(row,jobs,body):
    """Optimistic sensitivity of an unchanged, strictly sequential survey.

    Only price seams from each measured first read to its next independent
    site. Return is downstream of the last judgment. Do not count it as
    overlap or treat the actual final submission as optional. A separate
    diagnostic reports its full measured service and photo cost.
    """
    if (not row["passed"] or row["dispatched"]!=6 or row["early"] or row["deferred"]
            or row["overlap_s"] or len(jobs)!=6 or any(a>=b for a,b,_,_ in body+jobs)
            or any(v[1]>w[0] for seq in (jobs,body) for v,w in zip(seq,seq[1:]))):
        return None
    sites=["S%d"%i for i in range(1,5)]
    if ([k for a,b,role,k in body if role=="photo"]!=["H",*sites,"H"]
            or [v["accepted"] for v in row["jobs"][1:5]]!=[[k] for k in sites]
            or row["jobs"][-1]["role"]!="submit"):
        return None
    credit=[]
    for j in (1,2,3):
        begin,end=jobs[j][1],jobs[j+1][0]
        move=[(b-a,role,k) for a,b,role,k in body if begin<=a<b<=end]
        if [(role,k) for length,role,k in move]!=[("move",sites[j]),("photo",sites[j])]:
            return None
        credit.append(min(jobs[j][1]-jobs[j][0],sum(d for d,_,_ in move)))
    if (body[-1][2:]!=("photo","H") or not jobs[-2][1]<=body[-1][0]<body[-1][1]<=jobs[-1][0]
            or not any(k=="H" and role=="move" and a>=jobs[-2][1] for a,b,role,k in body)):
        return None
    cost=row["elapsed_s"]
    tail=jobs[-1][1]-jobs[-1][0]+body[-1][1]-body[-1][0]
    return dict(measured_s=cost,overlap_ceiling_s=sum(credit),minimum_same_reads_s=cost-sum(credit),
                terminal_photo_and_service_s=tail,ideal_if_terminal_delegated_s=cost-sum(credit)-tail,
                scope="Conditional clock sensitivity only, no inferred consent, score or real alternative.")


def single_pass_audit(groups,out):
    """Read-only causal diagnostics, including a missing grant or failure."""
    from scripts.flexed_v8_mobile_analysis import clock_data
    result=[]
    for group in groups:
        if not group.startswith("row-cross") or len(group)!=11 or not group[-2:].isdigit():
            raise ValueError("Invalid group")
        root=BASE/group
        cfg=read(root/"registration.json")["config"]
        if cfg["id"]!=group or cfg["transfer"].get("mode")!="survey":
            raise ValueError("Requires a single-pass design")
        for name in cfg["order"]:
            f=root/name
            row=audit(f,cfg)
            jobs,body,_=clock_data(f)
            decisions=lines(f/"private/robot/scheduler.jsonl")
            grades=read(f/"grade.json")
            uses={}
            for site,evidence in grades["evidence"].items():
                uses.setdefault(evidence["call"],[]).append(site)
            offers=[r for r in decisions if r["event"]=="work-update" and r["scope"]]
            grants=[r for r in offers if r.get("on_survey") and r.get("finish")]
            prices=[r.get("decision",r) for r in decisions if r["event"] in ("whole-declined","survey-choice")]
            result.append(dict(group=group,method=name,digest=digest(f/"digests.json"),strict=row["passed"],
                sources=[sorted(v) for _,v in sorted(uses.items())],complete_offer=bool(offers),
                group_finish_grant=bool(grants),terminal_selection=[
                    {k:v.get(k) for k in ("selected","why","gain_s","latest_profitable_group_s")}
                    for v in prices if "gain_s" in v],
                selected_moves=[v["selected"] for v in row["choices"]],
                timing=sequential_budget(row,jobs,body)))
    write(out,dict(model_sends=0,rows=result))
    return result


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
    ap.add_argument("--survey-out",type=Path)
    ap.add_argument("--summary",action="store_true",help="Also reconcile all-attempt and common-success cohorts")
    ap.add_argument("groups",nargs="*")
    args=ap.parse_args()
    if args.survey_out and not args.prefix_out and not args.public_check and args.groups and not args.summary:
        data=single_pass_audit(args.groups,args.survey_out)
    elif args.public_check and not args.prefix_out and not args.groups and not args.survey_out:
        data=summary(args.public_check) if args.summary else validate(args.public_check)
    elif args.prefix_out and args.groups and not args.public_check and not args.summary and not args.survey_out:
        data=replay(args.groups,args.prefix_out)
    else:
        ap.error("Choose public metrics or sealed prefix audit")
    print(json.dumps(data,indent=2))
