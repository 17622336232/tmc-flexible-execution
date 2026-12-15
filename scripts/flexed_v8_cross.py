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
        if transfer.get("scope")=="one":
            version="physical_id" if transfer.get("reference")=="from_photo" else "station_id"
            cohorts.setdefault(version,[]).append(key)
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
        # Compare clock components over the exact same successful missions.
        shared_clocks=shared["all_succeeded"]["groups"]
        fixed={}
        for m in ("srdrone","typefly","original","flexed"):
            success=[r for r in part if r["group"] in shared_clocks and r["method"]==m]
            if success:
                fixed[m]={k:sum(float(r[k]) for r in success)/len(success)
                          for k in ("elapsed_s","dispatched","wait_s","service_s","overlap_s","body_s","other_s",
                                    "serial_same_trace_s","fixed_3_5s","fixed_6s","fixed_9s")}
        return dict(all_four=shared,matched=matched,flexed_on_success=observed,
                    same_missions=shared_clocks,same_mission_means=fixed,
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


def search_path(row,grade,jobs,body,started):
    """What happened after taking the image that actually proved the target?

    Never label one less station as time saved. Movement after the target
    image can overlap an inference. Its effect on the route home is separate.
    """
    visits=[site for a,b,kind,site in body if kind=="move" and site.startswith("S")]
    data=dict(visits=visits,distinct=len(set(visits)),passed=row["passed"])
    if not row["passed"]:
        return data
    if grade["required"]!=1 or len(grade["evidence"])!=1:
        raise ValueError("Expected one target delivery")
    target,link=next(iter(grade["evidence"].items()))
    j=next(q for q in jobs if q[3]==link["call"])
    photo=next(q for q in body if q[0]==link["camera"] and q[2:]==("photo",target))
    home=min(a for a,b,k,v in body if k=="move" and (v=="H" or v.startswith("home-leg-")))
    if not started<=photo[0]<photo[1]<=j[0]<j[1]==link["returned"]<=home:
        raise ValueError("Non-causal target support")
    onward=[q for q in body if photo[1]<=q[0]<home]
    distal=[(a,b,k,v) for a,b,k,v in onward if k=="move" and v!=target]
    used_sec=sum(b-a for a,b,k,v in onward)
    concurrent=sum(max(0.,min(b,t)-max(a,s)) for a,b,k,v in onward for s,t,_,_ in jobs)
    if not 0<=concurrent<=used_sec+1.e-7 or photo[3] not in visits:
        raise ValueError("Cannot reconcile onward work")
    return dict(data,target=target,first_visit=visits.index(target)+1,
                photo_end_s=photo[1]-started,found_s=j[1]-started,
                onward_sites=[v for a,b,k,v in distal],
                after_image_body_s=used_sec,after_image_overlap_s=concurrent,
                after_image_uncovered_s=used_sec-concurrent,
                during_read=[v for a,b,k,v in distal if j[0]<=a<j[1]],
                target_from_advance=bool(grade["adopted"]),
                home_start_s=home-started,home_and_report_s=started+row["elapsed_s"]-home)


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
            extra={}
            if cfg["transfer"].get("scope")=="one":
                extra["single_target"]=search_path(row,grades,jobs,body,read(f/"result.json")["started"])
            result.append(dict(group=group,method=name,digest=digest(f/"digests.json"),strict=row["passed"],**extra,
                sources=[sorted(v) for _,v in sorted(uses.items())],complete_offer=bool(offers),
                group_finish_grant=bool(grants),terminal_selection=[
                    {k:v.get(k) for k in ("selected","why","gain_s","latest_profitable_group_s")}
                    for v in prices if "gain_s" in v],
                selected_moves=[v["selected"] for v in row["choices"]],
                timing=sequential_budget(row,jobs,body)))
    write(out,dict(model_sends=0,rows=result))
    return result


def target_prefix(group,method):
    """Test the original, unedited evidence through its first request to go home.

    The later scorer checks the physical object. It cannot supply the station
    to the decision. No alternate trajectory or successful score is created.
    """
    from dataclasses import replace
    from .flexed_v8_row import public_controls
    from research.flexed_v8.mobile import resolve_station
    from research.flexed_v8.target_referee import named_item,named_reference
    from .flexed_v8_mobile_analysis import clock_data
    if group!="row-cross10" or method not in ("original","flexed"):
        raise ValueError("Only already sealed, conflicting requests")
    root=BASE/group
    cfg=read(root/"registration.json")["config"]
    folder=root/method
    old=audit(folder,cfg)
    arm=folder/"private/robot"
    raw=folder/"private/flight"
    origin=lines(raw/"flight.jsonl")[0]
    sites=tuple(k for k in origin["goals"] if k.startswith("S"))
    sensor=public_controls(cfg)["inspection"]
    versions=[sensor,replace(sensor,accept_asset_ref=True)]
    books=[Ledger(sites,origin["epoch"],schema=t) for t in versions]
    calls=lines(arm/"model_calls.jsonl")
    for i,req in enumerate(calls,1):
        shown={}
        ids=shown_ids(req["input"])
        if len(ids)!=len(req["image_sha256"]) or len(set(ids))!=len(ids):
            raise ValueError("Ambiguous attachment")
        for name,h in zip(ids,req["image_sha256"]):
            if not name.startswith("onboard_") or not name[8:].isalnum():
                raise ValueError("Invalid frame")
            meta=read(arm/(name+".json"))
            key=meta["exposure"]
            if not key.startswith("onboard_") or not key[8:].isalnum():
                raise ValueError("Invalid shutter")
            frame=read(raw/(key+".json"))
            if (frame["received"]>req["dispatched_monotonic_seconds"] or frame["key"]!=meta["key"]
                    or frame["epoch"]!=origin["epoch"] or
                    {frame["sha256"],meta["sha256"],digest(arm/(name+".jpg")),digest(raw/(key+".jpg"))}!={h}):
                raise ValueError("Unverified image")
            shown[name]=frame
        answer=req["output"]
        when=req["return_monotonic_seconds"]
        for book in books:
            book.accept(answer,shown,when)
        action=answer.get("action") or {}
        if action.get("type")!="move" or resolve_station(action["goal"],origin["goals"])!="H":
            continue
        allowed=[book.permits("H") for book in books]
        # The decision is now closed. Do not project subsequent replies.
        expected=named_reference(cfg,read(folder/"simulation/private/truth.json")["devices"])
        masks=read(folder/"masks.json")
        source={name:dict(key=v["key"],valid=masks[name]["valid"]) for name,v in shown.items()}
        row=answer["records"][0]
        item=named_item(row,sites,cfg["transfer"]["family"],linked=source)
        if not item or expected!={item[0]:item[1]} or allowed!=[False,True] or old["passed"]:
            raise ValueError("Physical or historical check failed")
        jobs,moves,_=clock_data(folder)
        sent=jobs[i-1][0]
        extra=[(a,b,k,v) for a,b,k,v in moves if sent<=a<b<=when]
        return dict(group=group,method=method,sealed=digest(folder/"digests.json"),
            first_home_request=i,before=allowed[0],after=allowed[1],
            verified_id_and_fields=True,strict_actual=old["passed"],
            subsequent_actual_calls=len(calls)-i,subsequent_actual_service_s=sum(b-a for a,b,_,_ in jobs[i:]),
            concurrent_actions=[v for a,b,k,v in extra if k=="move"],
            concurrent_seconds=sum(b-a for a,b,k,v in extra),new_sends=0)
    raise ValueError("No evidenced return command")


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
    ap.add_argument("--named-prefix-out",type=Path)
    ap.add_argument("--summary",action="store_true",help="Also reconcile all-attempt and common-success cohorts")
    ap.add_argument("groups",nargs="*")
    args=ap.parse_args()
    if args.named_prefix_out:
        if args.groups or args.summary or args.survey_out or args.prefix_out or args.public_check:
            ap.error("Choose only the named replay")
        data=[target_prefix("row-cross10",m) for m in ("original","flexed")]
        write(args.named_prefix_out,data)
    elif args.survey_out and not args.prefix_out and not args.public_check and args.groups and not args.summary:
        data=single_pass_audit(args.groups,args.survey_out)
    elif args.public_check and not args.prefix_out and not args.groups and not args.survey_out:
        data=summary(args.public_check) if args.summary else validate(args.public_check)
    elif args.prefix_out and args.groups and not args.public_check and not args.summary and not args.survey_out:
        data=replay(args.groups,args.prefix_out)
    else:
        ap.error("Choose public metrics or sealed prefix audit")
    print(json.dumps(data,indent=2))
