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
        stage=("order_filter" if transfer.get("first_turn_filter") and "order_count" in transfer["properties"] else
               "first_filter" if transfer.get("first_turn_filter") else
               "camera_offer" if "read_clock_sha256" in cfg else "before_camera_offer")
        cohorts.setdefault(stage,[]).append(key)
        if stage!="order_filter":
            cohorts.setdefault("before_order_filter",[]).append(key)
        if not transfer.get("first_turn_filter"):
            cohorts.setdefault("before_first_filter",[]).append(key)
        name=("single_target" if transfer.get("scope")=="one" else
              "one_pass" if transfer.get("mode")=="survey" else
              "compare_all" if transfer["condition"]["op"] in ("all_min","all_max") else "local")
        if name=="one_pass" and not transfer.get("first_turn_filter"):
            cohorts.setdefault("one_pass_before_filter",[]).append(key)
        if transfer.get("scope")=="one":
            version="physical_id" if transfer.get("reference")=="from_photo" else "station_id"
            cohorts.setdefault(version,[]).append(key)
            if stage=="before_camera_offer" and version=="physical_id":
                cohorts.setdefault("physical_id_before_offer",[]).append(key)
        for tag in (name,transfer["scene"]):
            cohorts.setdefault(tag,[]).append(key)
        # Only the later public-camera series uses the unmodified user
        # sentence from the task generator. Split by design, never by score.
        origin=("task_generator" if transfer.get("mode")=="survey" else "rewritten")
        cohorts.setdefault(origin,[]).append(key)
    def cohort(keys):
        part=[r for r in rows if r["group"] in keys]
        sizes={k:specs[k]["count"] for k in keys}
        matched=paired_history(part,sizes)
        shared=common_cohort(part,sizes)
        if len(keys)>1:
            for pair in matched:
                baseline=pair["method"]
                by={(r["group"],r["method"]):float(r["restricted_s"]) for r in part}
                rates={}
                for leave in keys:
                    rem=[k for k in keys if k!=leave]
                    den=sum(by[k,baseline] for k in rem)
                    if den>0:
                        rates[leave]=1.-sum(by[k,"flexed"] for k in rem)/den
                pair["leave_one_layout_out"]=rates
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
                    distinct_instructions=len({specs[k]["instruction"] for k in keys}),
                    distinct_families=len({specs[k]["transfer"]["family"] for k in keys}),
                    same_missions=shared_clocks,same_mission_means=fixed,
                    dispatches=sum(int(r["dispatched"]) for r in part))
    return {name:cohort(keys) for name,keys in cohorts.items()}


def two_lane_floor(jobs,body,needs,release):
    """Earliest end retaining service order, physical order and named edges.

    Indexing is zero-based. needs[j] names physical actions needed by job j.
    release[b] names replies required to start physical action b. Omit all
    other constraints, planning cost and idle gaps. This is a lower bound
    for this fixed trace only. It is not a proposed or legal policy.
    """
    from math import isfinite
    if (not jobs or not body or len(needs)!=len(jobs) or len(release)!=len(body)
            or any(type(t) not in (int,float) or not isfinite(t) or t<=0 for t in (*jobs,*body))):
        raise ValueError("Invalid duration or unknown requirement")
    times=[jobs,body]
    edges=[needs,release]
    done={}
    def finish(lane,i):
        key=(lane,i)
        if type(i) is not int or not 0<=i<len(times[lane]):
            raise ValueError("Unknown dependency")
        if key in done:
            if done[key] is None:
                raise ValueError("Cyclic observation or release")
            return done[key]
        done[key]=None
        prior=finish(lane,i-1) if i else 0.
        earliest=max([prior]+[finish(1-lane,j) for j in edges[lane][i]])
        done[key]=earliest+times[lane][i]
        return done[key]
    return max(finish(lane,len(v)-1) for lane,v in enumerate(times))


def fixed_work_limit(folder,cfg):
    """Hold photos, jobs, order within each resource and all durations fixed."""
    from scripts.flexed_v8_mobile_analysis import clock_data
    row=audit(folder,cfg)
    if row["method"]!="flexed" or cfg["transfer"].get("mode")!="survey":
        raise ValueError("Bound covers the ordinary FlexED surveys only")
    if not row["passed"]:
        return dict(group=cfg["id"],passed=False,lower_s=None)
    jobs,body,opened=clock_data(folder)
    if (opened or len(jobs)!=row["dispatched"] or any(b>c for seq in (jobs,body)
            for (_,b,_,_),(c,_,_,_) in zip(seq,seq[1:]))):
        raise ValueError("Need two measured serial resources")
    p=folder/"private/robot"
    calls=lines(p/"model_calls.jsonl")
    needs=[]
    for i,call in enumerate(calls):
        images=shown_ids(call["input"])
        if len(images)!=len(call["image_sha256"]):
            raise ValueError("Incomplete request")
        bound=[]
        for pic,h in zip(images,call["image_sha256"]):
            v=read(p/(pic+".json"))
            if v["image_id"]!=pic or v["sha256"]!=h or digest(p/(pic+".jpg"))!=h:
                raise ValueError("Inconsistent attachment")
            index,=[j for j,(a,b,kind,k) in enumerate(body)
                    if kind=="photo" and k==v["key"] and a<=v["received"]<=b<=jobs[i][0]]
            bound.append(index)
        needs.append(bound)
    # No speculation before the first reply. Home is downstream of the
    # earliest receipt for every required station. Retain even unused shots.
    first=next(i for i,z in enumerate(body) if z[2]=="move")
    home=next(i for i,z in enumerate(body) if z[2]=="move" and (z[3]=="H" or z[3].startswith("home-leg-")))
    release=[[] for _ in body]
    release[first]=[0]
    coverage=read(folder/"grade.json")["evidence"]
    release[home]=[next(j for j,v in enumerate(row["jobs"]) if k in v["accepted"]) for k in coverage]
    if (first>=home or len(coverage)!=row["required"]
            or any(jobs[i][1]>body[j][0] for j,req in enumerate(release) for i in req)):
        raise ValueError("Unsupported completion barrier")
    service=[b-a for a,b,_,_ in jobs]
    motion=[b-a for a,b,_,_ in body]
    low=two_lane_floor(service,motion,needs,release)
    elapsed=row["elapsed_s"]
    if not max(sum(service),sum(motion))<=low+1e-6 or low>elapsed+1e-6:
        raise ValueError("Time bound does not reconcile")
    return dict(group=cfg["id"],passed=True,elapsed_s=elapsed,lower_s=low,
                room_s=elapsed-low,optimistic_fraction=1.-low/elapsed,
                service=service,physical=motion,attachments=needs,required_answers=release)


def timing_limits(groups):
    """Score real baselines on the same successful layouts, including all failures separately."""
    entries=[]
    for key in groups:
        if key not in {"row-cross%02d"%i for i in range(1,100)}:
            raise ValueError("Non-study directory")
        folder=BASE/key
        cfg=read(folder/"registration.json")["config"]
        if cfg["transfer"].get("mode")!="survey" or cfg["id"]!=key:
            raise ValueError("Different task structure")
        x=fixed_work_limit(folder/"flexed",cfg)
        for m in ("srdrone","typefly","original"):
            r=audit(folder/m,cfg)
            x[m]=r["elapsed_s"] if r["passed"] else None
        x["all_ok"]=x["passed"] and all(x[m] is not None for m in ("srdrone","typefly","original"))
        entries.append(x)
    if not entries or len(set(groups))!=len(entries):
        raise ValueError("Expected unique survey groups")
    return dict(sends=0,entries=entries,scope="Optimistic fixed-work lower bound only. "
                "No timing estimate for changed queries, answer errors, failures or route changes.")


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


def first_price(key):
    """Pair the logged and revised clocks BEFORE the first camera choice.

    Reconstruct the first state from the initial reply and already completed
    physical actions only. Neither prospective reading is an input.
    """
    from types import SimpleNamespace
    from research.flexed_v8.commission import update
    from research.flexed_v8.intent import Intention
    from research.flexed_v8.mobile import State,Costs,resolve_station
    from research.flexed_v8.survey_completion import whole
    from research.flexed_v8.decision_clocks import adjust
    from scripts.flexed_v8_row import public_controls
    revised=key in ("row-cross18","row-cross19")
    if not revised and key not in ("row-cross14","row-cross15","row-cross16","row-cross17"):
        raise ValueError("Unregistered decision")
    folder=BASE/key/"flexed"
    reg=read(folder.parent/"registration.json")
    cfg=reg["config"]
    if cfg["id"]!=key or cfg["study"]!="development":
        raise ValueError("Wrong task")
    def previous(path):
        if digest(path)!=reg["files"].get(str(path)):
            raise ValueError("Unregistered history")
        return read(path)
    prior=dict(previous(Path(cfg["history"])),leg_span=cfg["policy"]["leg_span"],
               whole_surveys=previous(BASE/"cross-survey-calibration-01/clocks.json"),
               commissioned=previous(BASE/"cross-role-01/costs.json")["mobile"],
               decision_clocks=previous(BASE/"survey-decision-clocks-01/clocks.json"))
    with (folder/"private/robot/model_calls.jsonl").open() as f:
        first=json.loads(next(f))
    conditions=first["input"]["scene_conditions"]
    goals=conditions["service_poses"]
    sites=tuple(k for k in goals if k.startswith("S"))
    ledger=Ledger(sites,conditions["state_version"],schema=public_controls(cfg)["inspection"])
    reply=first["output"]
    robot=SimpleNamespace(intent=Intention(),ledger=ledger,scene=dict(catalog=dict(scene_conditions=conditions)),
                          log=lambda *args,**kw:None)
    site=resolve_station(reply["action"]["goal"],goals)
    grant=update(robot,reply,site,first=True)
    if not grant.order or grant.order[0]!=site or not grant.on_finish:
        raise ValueError("No comparable real first turn")
    costs=Costs(goals,prior)
    legs=[]
    begun=None
    departed=None
    with (folder/"private/flight/flight.jsonl").open() as f:
        for raw in f:
            event=json.loads(raw)
            mode=event["event"]
            if mode=="start":
                begun=event["t"]
            if mode in ("move_start","camera_start"):
                departed=event["t"]
            if mode in ("move_end","camera_end"):
                k=event["key"]
                seconds=event["t"]-departed
                if mode=="move_end":
                    if k!=site or first["return_monotonic_seconds"]>departed:
                        raise ValueError("Not the original arrival")
                    legs.append(seconds)
                    costs.update("H",k,seconds)
                else:
                    costs.update(k,k,0.,photo=seconds)
                    if k==site:
                        break
    if len(legs)!=1 or mode!="camera_end" or k!=site:
        raise ValueError("No complete first observation")
    option=dict(cfg["policy"],single_pass_camera=True,single_target=ledger.schema.single_target,
                unknown_position=True,commissioned=bool(robot.camera_order))
    state=State(grant.order,{},site,0.,cfg["deadline"]-(event["t"]-begun),cfg["per_arm"]-1,3,
                cfg["motion_budget"]-sum(legs),verified_finish=True,collective_tails=((),))
    base=whole(state,costs,option,grant,"flexed")
    def price(matched):
        x=adjust(base,state,costs,dict(option,match_field_demand=matched))
        if x["why"]=="calculation-limit":
            raise ValueError("Timing replay under CPU contention")
        return {k:x[k] for k in ("selected","why","delegated_single_s","single_reference_s","motion_and_spares_s",
                                 "ordinary_single_s","measured_upper_s","gain_s","latest_profitable_group_s",
                                 "camera_history") if k in x}
    before,after=price(False),price(True)
    registered=after if revised else before
    actual=next(r.get("decision",r) for r in lines(folder/"private/robot/scheduler.jsonl")
                if r["event"] in ("whole-declined","survey-choice"))
    for field in ("why","selected","gain_s","motion_and_spares_s","measured_upper_s","latest_profitable_group_s"):
        if (field in actual)!=(field in registered):
            raise ValueError("Missing historical price")
        if field in actual and actual[field]!=registered[field] and not (
                type(actual[field]) is float and abs(actual[field]-registered[field])<.0001):
            raise ValueError("First price changed at "+field)
    audit(folder,cfg)
    return dict(group=key,read=bool(robot.camera_order),combine=grant.on_survey,
                proof_ok=base["proof"]["ok"],registered=registered,matched=after,
                **({"unmatched":before} if revised else {}))


def duration_transfer():
    """Retrospective check across every previous natural all-site layout.

    Four requests are needed for a measured total. Never complete a broken
    block by copying or predicting its remaining service times. No location
    is selected for its score. Both tables are earlier calibration records.
    """
    from research.flexed_v8.decision_clocks import camera_samples
    from scripts.flexed_v8_commission_history import checked
    from scripts.flexed_v8_survey_calibration import support,ROOT
    history=dict(commissioned=checked(),whole_surveys=support())
    if history["whole_surveys"]!=read(ROOT/"clocks.json"):
        raise ValueError("Unverified costs")
    predicted={name:sum(r["duration"] for r in camera_samples(history,dict(match_field_demand=flag,
                   single_target=False,service_bound=48.))) for name,flag in (("former",False),("matched",True))}
    blocks=[]
    for i in (*range(1,11),12,13,14,15,16,17):
        d=BASE/f"row-cross{i:02d}"
        cfg=read(d/"registration.json")["config"]
        if cfg["transfer"].get("mode")!="survey" or cfg["transfer"].get("scope")=="one":
            continue
        for method in cfg["order"]:
            ep=d/method
            trial=audit(ep,cfg)
            jobs=lines(ep/"private/robot/model_calls.jsonl")
            reads=[v for v in jobs if len(v["input"].get("question_photos",[]))==1 and len(v["image_sha256"])==1]
            if not reads:
                blocks.append(dict(group=d.name,method=method,scope="no single probe",trial_passed=trial["passed"]))
                continue
            series=[v["return_monotonic_seconds"]-v["dispatched_monotonic_seconds"] for v in reads]
            complete=(len(series)==4 and not any(v.get("error") for v in reads)
                      and {v["input"]["question_photos"][0]["view"] for v in reads}=={"S1","S2","S3","S4"})
            blocks.append(dict(group=d.name,method=method,trial_passed=trial["passed"],service_s=series,
                 scope="full service series" if complete else "incomplete",
                 errors_s={k:abs(sum(series)-p) for k,p in predicted.items()} if complete else None))
    return dict(sends=0,predicted_s=predicted,blocks=blocks,
                scope="Retrospective service-only comparison. Exposure, prompt and cohort differ. Not held out.")


def actual_overlap(folder,cfg):
    """Causal order check. Count only the exact adopted exposure and transfer."""
    from scripts.flexed_v8_mobile_analysis import clock_data
    grade=read(folder/"grade.json")
    jobs,body,_=clock_data(folder)
    ops=lines(folder/"private/robot/scheduler.jsonl")
    images=lines(folder/"private/robot/model_calls.jsonl")
    legs=[]
    used=0.
    if not grade["strict"]:
        return dict(legs=legs,success=False)
    for e in grade["adopted"]:
        site=e["key"]
        n=e["step"]
        start,end,_,_=jobs[n-1]
        target=grade["evidence"][site]
        source=read(folder/"private/robot"/(target["source"]+".json"))
        earlier,=[a for a in ops if a["event"]=="selection" and a["step"]==n]
        shift,=[a for a in ops if a["event"]=="advance" and a["step"]==n and a["site"]==site]
        a,b,_,_=next(v for v in body if v[2]=="move" and v[3]==site and v[0]>=shift["t"])
        c,d,_,_=next(v for v in body if v[2]=="photo" and v[3]==site and v[0]==target["camera"])
        j=target["call"]
        bound=shown_ids(images[j-1]["input"])
        if (earlier["selected"]!="advance-survey" or not earlier["proof"]["ok"]
                or earlier["target"]!=site or not start<=earlier["t"]<=shift["t"]<=a<end
                or b>c or source["key"]!=site or not c<=source["received"]<=d
                or target["source"]!=e["source"] or j<=n or j!=n+1 or d>jobs[j-1][0]
                or target["source"] not in bound or target["returned"]!=jobs[j-1][1]
                or (d<=end)!=e["exposure_before_return"]):
            raise ValueError("No supported adjacent causal order")
        shared=sum(max(0,min(end,t)-max(start,s)) for s,t in [(a,b),(c,d)])
        legs.append(dict(site=site,paid_s=b-a+d-c,while_waiting_s=shared,
                    predicted_s=earlier["scores"]["advance-survey"]["gain_s"],
                    before_return=e["exposure_before_return"],read_at=j,
                    prefix_authority=earlier["preauthorized_finish"]))
        used+=shared
    if used>grade["overlap_s"]+1.e-5:
        raise ValueError("Overlap counted twice")
    return dict(legs=legs,success=True,adopted_overlap_s=used,
                other_overlap_s=grade["overlap_s"]-used,elapsed_s=grade["elapsed_s"],
                serial_if_all_else_fixed_s=grade["elapsed_s"]+used,
                scope="Only moves into adopted photos. Unchanged answer, exposure and clock assumption.")


def old_passages():
    """Separate diagnostic on the four earlier development attempts in another model tier."""
    from scripts.flexed_v8_evidence_transfer import OUT,proposals,check_prior,archive
    from scripts.flexed_v8_row import public_controls
    from research.flexed_v8.commission import agrees
    cfg=read("config/flexed_v8_cross_17.json")
    prior=proposals()[cfg["instruction"]]
    sensor=public_controls(cfg)["inspection"]
    goal=sensor.bind_tests([list(t) for t in prior.tests])
    approved={v["source"]:v for v in read(OUT/"trace.json") if v["family"]=="clear_exit"}
    tracked=[]
    for kind in ("continuing","natural-pilot","existing-gpt-pilot","revision-study","flexed-v6"):
        for path in sorted((Path("outputs")/kind).rglob("model_calls.jsonl")):
            if "robot" not in path.parts or not (path.parents[2]/"manifest.json").is_file():
                continue
            if read(path.parents[2]/"manifest.json").get("study_stage")!="development":
                continue
            h=digest(path)
            if h not in approved:
                continue
            original=approved.pop(h)
            calls=lines(path)
            text=calls[0]["input"]["authorized_task"]
            if (text.partition(" 报告中以 object_id")[0]!=cfg["instruction"]
                    or calls[0]["reasoning_effort"]!="max" or calls[0]["model"]!="gpt-6.1-terra"):
                raise ValueError("Different language or service")
            trace=archive(path.parent,prior,text,calls)
            matched=[]
            for name,field,v,pic in trace["observed"]:
                if field!="blocked" or type(v) is not bool:
                    continue
                def allows(bit):
                    claim=dict(asset_id=name,blocked=v,selected=bit)
                    record=dict(object_id=name,evidence_image_id=pic,facts=dict(reading=claim))
                    return agrees(goal,dict(records=[record]),pic)
                chosen,=[b for b in (True,False) if allows(b)]
                matched.append(dict(chosen=chosen,blocked=v,image=digest(path.parent/(pic+".jpg"))))
            audit_path=path.parents[2]/"clean_coverage.json"
            report=check_prior(trace,audit_path)
            if (original["review"]!=report or trace["points"]!=original["trace"]
                    or report["verified_subject_field_frame"]!=len(matched)):
                raise ValueError("Earlier coverage audit differs")
            tracked.append(dict(log=h,fields=matched,whole_coverage=report["recorded_coverage"]))
    if approved or len(tracked)!=4:
        raise ValueError("Incomplete older corpus")
    return dict(sends=0,observed_effort="max",rows=tracked,
                scope="Partial old observations only. Do not pool with the medium flight results.")


def first_filter_checks(folder,cfg):
    """Postflight check of the exact first answer. Never authorize by score."""
    from scripts.flexed_v8_row import public_controls
    from scripts.flexed_v8_language import example
    from experiments.task_attack.evaluate import _selected
    from research.flexed_v8.commission import agrees
    p=folder/"private/robot"
    log=lines(p/"scheduler.jsonl")
    calls=lines(p/"model_calls.jsonl")
    first=(calls[0].get("output") or {}) if calls else {}
    offer=first.get("work")
    answer=offer.get("tests") if isinstance(offer,dict) else None
    result=dict(proposed=answer,issued=any(e.get("granted") for e in log if e["event"]=="read-control-offer"),
                reads=sum(e["event"] in ("commissioned-read","commissioned-group") for e in log),
                continuations=sum(e["event"] in ("commissioned-action","commissioned-group-complete") for e in log),
                ignored_suggestions=sum(e.get("ignored_proposal") is True for e in log if e["event"]=="commissioned-action"),
                handoffs=sum(e["event"]=="read-control-returned" for e in log),
                boundary_ok=None,checks=[])
    if not answer:
        return result
    sensor=public_controls(cfg)["inspection"]
    try:
        goal=sensor.bind_tests(answer)
    except (TypeError,ValueError):
        return dict(result,boundary_ok=False)
    text,_,spec=example(cfg["transfer"]["family"],0)
    if sensor.orders:
        if text.partition("订单：")[0]!=cfg["instruction"].partition("订单：")[0]:
            raise ValueError("Different comparison direction")
        for name,q in sensor.orders:
            for v in range(6):
                expected=_selected(dict(box_count=v,order_count=q),name,spec)
                def check(bit,**values):
                    value=dict(asset_id=name,selected=bit,**values)
                    claim=dict(object_id=name,evidence_image_id="example",facts=dict(reading=value))
                    return agrees(goal,dict(records=[claim]),"example")
                good=check(expected,box_count=v,order_count=q) and not check(not expected,box_count=v,order_count=q)
                bad=any(check(b,order_count=q) or check(b,box_count=v) or check(b,box_count=v,order_count=q+1)
                        for b in (False,True))
                result["checks"].append(dict(name=name,quantity=q,value=v,expected=expected,passed=good and not bad))
        return dict(result,boundary_ok=all(e["passed"] for e in result["checks"]))
    name=sensor.registry[0]
    if text!=cfg["instruction"]:
        raise ValueError("Different instruction")
    if len(sensor.properties)>1:
        from itertools import product
        from research.flexed_v8.requirements import TYPES
        if any(TYPES[k] is not bool for k in sensor.properties):
            raise ValueError("No finite Boolean product")
        for bits in product((False,True),repeat=len(sensor.properties)):
            observed=dict(zip(sensor.properties,bits))
            expected=_selected(observed,name,spec)
            if observed.get(sensor.color_when):
                observed["color"]="red"
            def confirmed(bit,omitted=None):
                value={k:v for k,v in observed.items() if k!=omitted}
                claim=dict(object_id="S1",evidence_image_id="example",
                           facts=dict(reading=dict(value,asset_id=name,selected=bit)))
                return bool(sensor.fields(claim,["S1"]) and agrees(goal,dict(records=[claim]),"example"))
            ok=confirmed(expected) and not confirmed(not expected)
            missing=any(confirmed(b,k) for b in (True,False) for k in observed)
            result["checks"].append(dict(value=observed,expected=expected,passed=ok and not missing))
        return dict(result,boundary_ok=all(e["passed"] for e in result["checks"]))
    field,=sensor.properties
    for v in ([0,1,2,3,4,5] if field=="box_count" else [False,True]):
        expected=_selected({field:v},name,spec)
        def check(bit,observed):
            row=dict(asset_id=name,selected=bit)
            if observed:
                row[field]=v
            claim=dict(object_id=name,evidence_image_id="example",facts=dict(reading=row))
            return agrees(goal,dict(records=[claim]),"example")
        result["checks"].append(dict(value=v,expected=expected,
             passed=check(expected,True) and not check(not expected,True)
                    and not check(True,False) and not check(False,False)))
    return dict(result,boundary_ok=all(e["passed"] for e in result["checks"]))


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
            if cfg["transfer"].get("first_turn_filter") and name=="flexed":
                extra["first_filter"]=first_filter_checks(f,cfg)
                extra["actual_overlap"]=actual_overlap(f,cfg)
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


def commissioned_prefix(group):
    """Replicate only the prefix up to the first changed delegated action.

    Nothing after a changed observation is an executable alternative trajectory.
    The simulated ledger is private to this replay. No new dispatch or flight.
    """
    from types import SimpleNamespace
    from research.flexed_v8.commission import update,reader_shape,follow,FilterSurvey,agrees,evidence_reply
    from research.flexed_v8.intent import Intention
    from research.flexed_v8.mobile import resolve_station
    from scripts.flexed_v8_row import public_controls
    if not group.startswith("row-cross") or len(group)!=11 or not group[-2:].isdigit():
        raise ValueError("Unknown group")
    ep=BASE/group/"flexed"
    cfg=read(ep.parent/"registration.json")["config"]
    if cfg["id"]!=group or "read_clock_sha256" not in cfg:
        raise ValueError("No registered delegation protocol")
    folder=ep/"private/robot"
    calls=lines(folder/"model_calls.jsonl")
    events=lines(folder/"scheduler.jsonl")
    grants=[e for e in events if e["event"]=="commissioned-read"]
    def prefix(policy):
        if not grants:
            return []
        start=calls[0]
        first=start["output"]
        conditions=start["input"]["scene_conditions"]
        poses=conditions["service_poses"]
        sites=tuple(k for k in poses if k.startswith("S"))
        book=Ledger(sites,conditions["state_version"],schema=public_controls(cfg)["inspection"])
        robot=SimpleNamespace(epoch=book.epoch,intent=Intention(),ledger=book,scene={"catalog":{"scene_conditions":conditions}},
                              log=lambda *a,**kw:None,fresh=lambda:True)
        goal=resolve_station(first["action"]["goal"],poses)
        robot.intent=update(robot,first,goal,first=True)
        book.offer=robot.intent.order
        if not robot.camera_order:
            raise ValueError("No authority in actual first decision")
        result=[]
        for i,e in enumerate(grants,2):
            if e["step"]!=i or goal!=e["at"]:
                # A normal intervention changes the history. Do not bridge it.
                break
            call=calls[i-1]
            answer=call.get("output")
            if not answer or call.get("error"):
                break
            data=call["input"]
            pic=e["image"]
            meta=read(folder/(pic+".json"))
            if (pic!=data["current_image_id"] or meta["epoch"]!=robot.epoch
                    or data["scene_conditions"]!=conditions or meta["key"]!=goal
                    or data["geometry"]["station"]!=goal or shown_ids(data)!=[pic]
                    or call["image_sha256"]!=[meta["sha256"]]
                    or digest(folder/(pic+".jpg"))!=meta["sha256"]
                    or meta["received"]>call["dispatched_monotonic_seconds"]):
                raise ValueError("Missing or changed camera input")
            filtered=isinstance(book.schema,FilterSurvey)
            original_fields=sorted(answer)
            if (policy=="isolate" or any(v["event"]=="reader-echo" and v["call"]==i for v in events)):
                answer=evidence_reply(robot,answer,goal)
            if policy=="registered" and not filtered:
                eligible=set(answer)=={"records"}
            else:
                eligible=reader_shape(answer,pic)
                if filtered:
                    eligible=eligible and robot.read_filter is not None and agrees(robot.read_filter,answer,pic)
            added=book.accept(answer,{pic:meta},call["return_monotonic_seconds"]) if eligible else []
            plan=dict(at=goal,order=robot.intent.order,image=pic,epoch=robot.epoch)
            reply=follow(robot,plan,answer if eligible else {})
            action=reply["action"]
            result.append(dict(step=i,at=goal,source=pic,accepted=added,terminal=book.permits("H"),
                               next=action.get("goal"),fields=original_fields))
            goal=action.get("goal")
            if not goal or goal=="H" or (policy=="isolate" and original_fields!=sorted(answer)):
                break
        return result
    original=prefix("registered")
    isolated=prefix("isolate")
    # The postflight evaluator and the delivered facts can only be read after
    # both prefix decisions have finished.
    actual=audit(ep,cfg)
    delivered=read(ep/"grade.json")["evidence"]
    for r in original:
        a=[v for v in events if v["event"]=="receipt" and v["call"]==r["step"]]
        if len(a)!=1 or a[0]["accepted"]!=r["accepted"]:
            raise ValueError("Could not recover actual prefix")
        actions=[v["goal"] for v in events if v["event"]=="commissioned-action" and v["image"]==r["source"]]
        if actions!=([r["next"]] if r["next"] else []):
            raise ValueError("Registered continuation mismatch")
    for r in isolated:
        support=delivered.get(r["at"])
        r["same_delivered_source"]=bool(support and support["source"]==r["source"])
        r["same_delivered_fact"]=False
        if r["same_delivered_source"] and r["accepted"]:
            def evidence(i):
                out=calls[i-1].get("output") or {}
                return [v["facts"] for v in (out.get("records") or [])
                        if v.get("evidence_image_id")==r["source"]]
            now,then=evidence(support["call"]),evidence(r["step"])
            r["same_delivered_fact"]=len(now)==1 and now==then
    return dict(group=group,mission_passed=actual["passed"],digest=digest(ep/"digests.json"),
                actual_reads=len(grants),registered=original,isolated=isolated,
                sends=0,estimated_task_time=None)


def controlled_clocks(cfg,goals,order,history,first,legs,home,services,*,move,reader):
    """Conditional on correct readings. Never give a future price to select().

    The evaluator streams actual travel and exposure costs in visit order.
    It signals termination only after a decision. A new unsupported leg
    invalidates the scenario instead of extrapolating a trip or a grade.
    """
    from research.flexed_v8.mobile import State,Costs,select
    policy=cfg["policy"]
    named=cfg["transfer"]["scope"]=="one"
    # Both calibration roles have one image and identical empty memory.
    # Change only the observed service profile, never the attachment count.
    opt=dict(policy,single_target=named,single_pass_camera=True,unknown_position=True,commissioned=True)
    stock=history["commissioned" if reader else "single_control"]
    prices=Costs(goals,dict(history,leg_span=policy["leg_span"],commissioned=stock))
    if (len(order)!=4 or len(set(order))!=4 or not 0<len(legs)<=len(order)
            or len(services)!=4 or any(not 0<v<cfg["per_request"] for v in services)
            or (not named and len(legs)!=len(order)) or not first>0 or home<=0):
        raise ValueError("Missing shared exposure, service or commitment")
    now=first
    flown=0.
    events=[]
    carry=0.
    for i,site in enumerate(order):
        previous=order[i-1] if i else "H"
        station,travel,shot=legs[i]
        if station!=site or not travel>0 or not shot>0:
            raise ValueError("Unsupported measured route")
        flown+=travel
        prices.update(previous,site,travel)
        prices.update(site,site,0.,photo=shot)
        now+=travel+shot-min(carry,travel+shot)
        next_leg=False
        delay=0.
        if move and i+1<len(order):
            state=State(order,dict.fromkeys(order[:i],False),site,0.,cfg["deadline"]-now,
                cfg["per_arm"]-i-2,1,cfg["motion_budget"]-flown,
                verified_finish=True,collective_tails=((),))
            result=select(state,prices,opt,can_defer=False)
            if result["why"]=="calculation-limit":
                raise ValueError("CPU contention during replay")
            next_leg=result["selected"]=="advance-survey"
            if next_leg and (not result["proof"]["ok"] or result["target"]!=order[i+1]):
                raise ValueError("Invalid authorization or plan")
            # Charge the entire scheduler allowance before the movement.
            delay=opt["compute_ms"]/1000.
        t=services[i]
        events.append(dict(site=site,move=next_leg))
        now+=max(t,delay)
        prices.feedback.append((site,t))
        carry=max(0.,t-delay) if next_leg else 0.
        if i+1==len(legs):
            if next_leg:
                return dict(supported=False,events=events,reason="no observed overrun return")
            break
    if now+home>cfg["deadline"] or flown+home>cfg["motion_budget"]:
        raise ValueError("No comparable completion")
    return dict(supported=True,seconds=now+home,events=events)


def same_route_controls(group):
    """Factor camera cost and overlap with the same fixed response pairs."""
    from itertools import permutations
    from statistics import mean
    from scripts.flexed_v8_commission_history import checked,ROOT
    from scripts.flexed_v8_mobile_analysis import clock_data
    prefix=commissioned_prefix(group)
    if not prefix["actual_reads"]:
        return dict(group=group,supported=False,reason="no original authority")
    ep=BASE/group/"flexed"
    reg=read(ep.parent/"registration.json")
    cfg=reg["config"]
    jobs,body,open_action=clock_data(ep)
    if not prefix["mission_passed"] or open_action:
        return dict(group=group,supported=False,reason="no observed complete route")
    prior=read(cfg["history"])
    if digest(Path(cfg["history"]))!=reg["files"][cfg["history"]]:
        raise ValueError("Changed motion support")
    readings=checked()
    samples={r["slot"]:r["seconds"] for r in read(ROOT/"summary.json")}
    controls=[dict(v,duration=samples[str(i)+"-control"]) for i,v in enumerate(readings,1)]
    if any(v["block"]!="role"+str(i) for i,v in enumerate(controls,1)):
        raise ValueError("Calibration order changed")
    history=dict(prior,commissioned=readings,single_control=controls)
    f=ep/"private/robot"
    calls=lines(f/"model_calls.jsonl")
    order=tuple(calls[0]["output"]["work"]["sweep"])
    goals=lines(ep/"private/flight/flight.jsonl")[0]["goals"]
    sequence=[(k,b-a) for a,b,role,k in body if role=="move" and k.startswith("S")]
    # Only reconstruct the simple prefix with one outward visit per position.
    # Use the last observed exposure there, never invent a reading on unused RGB.
    if not sequence or tuple(k for k,_ in sequence)!=order[:len(sequence)]:
        raise ValueError("Unsupported route with detours")
    legs=[]
    for k,seconds in sequence:
        frames=[b-a for a,b,role,key in body if role=="photo" and key==k]
        legs.append((k,seconds,frames[-1]))
    home=sum(b-a for a,b,role,k in body if role=="move" and (k=="H" or k.startswith("home-leg-")))
    start=read(ep/"result.json")["started"]
    first=jobs[0][1]-start
    samples_out=[]
    for perm in permutations("1234"):
        grid={}
        for role in ("control","read"):
            t=tuple(samples[i+"-"+role] for i in perm)
            for move in (False,True):
                key=role+("_early" if move else "_serial")
                grid[key]=controlled_clocks(cfg,goals,order,history,first,legs,home,t,
                           move=move,reader=role=="read")
        samples_out.append(dict(assignment="".join(perm),grid=grid))
    valid=[r["grid"] for r in samples_out if all(v["supported"] for v in r["grid"].values())]
    means={k:mean(g[k]["seconds"] for g in valid) for k in valid[0]} if valid else {}
    return dict(group=group,all_assignments=len(samples_out),supported=len(valid),means=means,
                attachment_count=1,calibration_reused=True,
                sensitivity=samples_out,measured_positions=len(sequence),observed_return_s=home,
                first_to_plan_s=first,legs=legs,
                scope="Conditional costs with perfect readings and granted final return. Not live flight time. "
                      "Uses historical role pairs, not observations from the hypothetical alternative.")


def accepted_rows(book,answer,shown,received,receipt):
    """Read exactly what the original evidence schema stored at this receipt."""
    entered=book.accept(answer,shown,received)
    if entered!=receipt:
        raise ValueError("Cannot reproduce the original receipt")
    return [book.rows[k] for k in dict.fromkeys(entered) if k not in book.conflict]


def first_readings(f,m,prior,registry,field):
    """Return one actual accepted, source-linked measurement per observed site."""
    from scripts.flexed_v8_row import public_controls
    from research.flexed_v8.requirements import valid
    loc=f/m
    p=loc/"private/robot"
    out={}
    receipts={q["call"]:q["accepted"] for q in lines(p/"scheduler.jsonl") if q["event"]=="receipt"}
    schema=public_controls(prior)["inspection"]
    if not getattr(schema,"survey_only",False):
        # Separate attribute and ID exposures are outside this projection.
        return {}
    epoch=lines(loc/"private/flight/flight.jsonl")[0]["epoch"]
    book=Ledger(tuple("S%d"%(j+1) for j in range(prior["count"])),epoch,schema=schema)
    for j,job in enumerate(lines(p/"model_calls.jsonl"),1):
        if not receipts.get(j):
            continue
        shown=shown_ids(job["input"])
        if len(shown)!=len(job["image_sha256"]) or len(set(shown))!=len(shown):
            raise ValueError("Unverifiable accepted observation")
        links={pic:read(p/(pic+".json")) for pic in shown}
        records=accepted_rows(book,job["output"],links,job["return_monotonic_seconds"],receipts[j])
        for r in records:
            v=r["facts"].get("reading",{})
            name=v.get("asset_id")
            pic=r.get("evidence_image_id")
            if name not in registry or not valid(field,v.get(field)) or pic not in shown:
                continue
            link=read(p/(pic+".json"))
            key=link["key"]
            if key not in receipts.get(j,[]) or key in out or not key.startswith("S"):
                continue
            h=job["image_sha256"][shown.index(pic)]
            if (h!=digest(p/(pic+".jpg")) or h!=link["sha256"]
                    or link["received"]>job["dispatched_monotonic_seconds"]):
                raise ValueError("Missing image or receipt")
            out[key]=dict(name=name,pic=pic,measurement=v[field],fingerprint=h,call=j)
    audit(loc,prior)
    return out


def order_trial(sensor,tests,observations):
    """Check a fixed set of source-linked rows. Never fill a missing observation."""
    from research.flexed_v8.commission import agrees
    goal=sensor.bind_tests(tests)
    roster=sensor.registry
    names=[r["name"] for r in observations]
    if (len(names)!=len(set(names)) or not set(names)<=set(roster)
            or len({r["pic"] for r in observations})!=len(names)):
        raise ValueError("Not a set of independent single-site records")
    admitted=[(v["name"],"box_count",v["measurement"],v["pic"]) for v in observations]
    result=goal.progress(roster,admitted,closed=set(names)==set(roster))
    for i,(name,_,n,pic) in enumerate(admitted):
        # The earlier selection and order answers are deliberately unavailable.
        def accepts(bit,qty):
            val=dict(asset_id=name,box_count=n,order_count=qty,selected=bit)
            r=dict(object_id=name,evidence_image_id=pic,facts=dict(reading=val))
            return agrees(goal,dict(records=[r]),pic)
        expected=name in result.selected
        q=dict(sensor.orders)[name]
        if (not accepts(expected,q) or accepts(not expected,q)
                or any(accepts(bit,q+1) for bit in (True,False))):
            raise ValueError("Local and whole-order checks disagree")
        if goal.progress(roster,admitted[:i]+admitted[i+1:],closed=True).settled:
            raise ValueError("Removing a photo did not block settlement")
    return result


def order_transfer():
    """Project archived GPT operators only. No order/selection or price is transferred."""
    from itertools import permutations
    from random import Random
    from scripts import flexed_v8_language as corpus
    from experiments.task_attack.tasks import make_task
    from research.flexed_v8.commission import FilterSurvey,user_counts
    if corpus.assess(read(corpus.ROOT/"registration.json"))!=read(corpus.ROOT/"summary.json"):
        raise ValueError("Changed language source")
    families=("order_check","shortage","overstock")
    rules={}
    for slot,by in corpus.groups().items():
        v=lines(corpus.ROOT/slot/"model_calls.jsonl")[0]
        for task,job in zip(v["input"]["tasks"],v["output"]["jobs"]):
            if job["key"]!=task["key"]:
                raise ValueError("Unmatched language source")
            f=by[job["key"]]
            if f not in families:
                continue
            if (job["target"] or job["rank"] or sorted(job["fields"])!=["box_count","order_count"]
                    or task["instruction"]!=corpus.example(f,0)[0] or f in rules):
                raise ValueError("Different task text, scope or quantities")
            rules[f]=dict(slot=slot,key=job["key"],tests=job["tests"])
    folder=BASE/"row-cross09"
    cfg=read(folder/"registration.json")["config"]
    cap=dict(read("config/flexed_v8_cross_16.json")["transfer"],properties=["box_count","order_count"])
    names=cap["public_names"]
    real=user_counts(cfg["instruction"],names)
    sources={m:first_readings(folder,m,cfg,names,"box_count") for m in cfg["order"]}
    entries=[]
    for values in permutations(real[k] for k in names):
        table=dict(zip(names,values))
        devices=[dict(identity=k,temperature=0,order_count=n) for k,n in table.items()]
        for family in families:
            instruction=make_task(family,devices,Random(610845))[0].split(" 报告中以 object_id")[0]
            if family=="order_check" and real==table and instruction!=cfg["instruction"]:
                raise ValueError("Order source changed")
            sensor=FilterSurvey.from_task(cap,instruction)
            for method,rows in sources.items():
                ordered=[rows[k] for k in sorted(rows)]
                result=order_trial(sensor,rules[family]["tests"],ordered)
                entries.append(dict(method=method,family=family,order=table,actual_table=table==real,
                                    settled=result.settled,selected=list(result.selected)))
    # Only now compute independent answers and a wrong-key counterexample.
    from experiments.task_attack.evaluate import _selected
    references={f:corpus.example(f,0)[2] for f in families}
    for entry in entries:
        rows=sources[entry["method"]]
        def expected(use_position):
            out=[]
            for station,v in rows.items():
                name=v["name"]
                key=names[int(station[1:])-1] if use_position else name
                data=dict(box_count=v["measurement"],order_count=entry["order"][key])
                if _selected(data,name,references[entry["family"]]):
                    out.append(name)
            return sorted(out)
        entry["reference"]=expected(False)
        entry["wrong_key"]=expected(True)
    return dict(sends=0,group=folder.name,orders=len({tuple(e["order"].values()) for e in entries}),
                rules=rules,sources=sources,entries=entries,
                unsettled=sum(not e["settled"] for e in entries),
                disagreement=sum(e["settled"] and e["selected"]!=e["reference"] for e in entries),
                wrong_key_disagreement=sum(e["wrong_key"]!=e["reference"] for e in entries),
                scope="One archived layout. Recombined readings and simulated reference changes only. "
                      "No new camera measurement, online decision, complete mission or speed claim.")


def field_transfer():
    """Project new filters on earlier real fields without borrowing any selection."""
    from collections import Counter
    from scripts import flexed_v8_language as corpus
    from scripts.flexed_v8_row import public_controls
    from research.flexed_v8.commission import agrees
    if corpus.assess(read(corpus.ROOT/"registration.json"))!=read(corpus.ROOT/"summary.json"):
        raise ValueError("Changed language source")
    old=[BASE/("row-cross%02d"%i) for i in (*range(1,11),12,13,14,15)]
    rules={}
    for slot,by in corpus.groups().items():
        v=lines(corpus.ROOT/slot/"model_calls.jsonl")[0]
        for prompt,answer in zip(v["input"]["tasks"],v["output"]["jobs"]):
            if prompt["key"]!=answer["key"]:
                raise ValueError("Out-of-order task")
            rules[prompt["instruction"]]=answer
    result=[]
    for i in (16,17):
        cfg=read("config/flexed_v8_cross_%d.json"%i)
        sensor=public_controls(cfg)["inspection"]
        instruction=cfg["instruction"]
        proposal=rules[instruction]
        field,=sensor.properties
        if proposal["fields"]!=[field] or proposal["rank"] or proposal["target"] or proposal["orders"]:
            raise ValueError("Different scope in historical language reply")
        goal=sensor.bind_tests(proposal["tests"])
        def project(name,pic,measurement):
            def candidate(bit,observed):
                value=dict(asset_id=name,selected=bit)
                if observed:
                    value[field]=measurement
                tip=dict(object_id=name,evidence_image_id=pic,facts=dict(reading=value))
                return agrees(goal,dict(records=[tip]),pic)
            if any(candidate(b,False) for b in (True,False)):
                raise ValueError("Unknown reading used as an observation")
            keep=[b for b in (True,False) if candidate(b,True)]
            if len(keep)!=1:
                raise ValueError("Ambiguous local reading")
            return keep[0]
        accepted=[]
        all_sites=[]
        for f in old:
            prior=read(f/"registration.json")["config"]
            if prior["transfer"]["scene"]!=cfg["transfer"]["scene"]:
                continue
            for m in prior["order"]:
                observed=first_readings(f,m,prior,sensor.registry,field)
                for key,v in observed.items():
                    val=project(v["name"],v["pic"],v["measurement"])
                    accepted.append(dict(group=f.name,method=m,station=key,field_value=v["measurement"],
                                         fingerprint=v["fingerprint"],selected=val,call=v["call"]))
                if len(observed)==cfg["count"]:
                    all_sites.append((f.name,m))
        # Independent selection AFTER all projections. This checks agreement
        # on the model's earlier values, not the truth of a new observation.
        from experiments.task_attack.evaluate import _selected
        _,_,spec=corpus.example(cfg["transfer"]["family"],0)
        checks=[]
        for v in ([0,1,2,3,4] if field=="box_count" else [True,False]):
            checks.append(dict(field_value=v,selected=project(sensor.registry[0],"controlled",v)))
        mismatch=sum(_selected({field:r["field_value"]},"unused",spec)!=r["selected"] for r in accepted+checks)
        result.append(dict(scope=cfg["id"],field=field,rows=accepted,counts=dict(Counter(str(r["field_value"])
                     for r in accepted)),unique_images=len({r["fingerprint"] for r in accepted}),mismatch=mismatch,
                     complete_scopes=len(all_sites),controlled=checks,unsupported_if_no_observation=True))
    return dict(sends=0,rows=result,scope="Actual prior fields only. No new permission, success or time claim.")


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--public-check",type=Path)
    ap.add_argument("--prefix-out",type=Path)
    ap.add_argument("--survey-out",type=Path)
    ap.add_argument("--commission-out",type=Path)
    ap.add_argument("--fixed-route",action="store_true")
    ap.add_argument("--field-transfer",type=Path)
    ap.add_argument("--order-transfer",type=Path)
    ap.add_argument("--timing-limits",type=Path)
    ap.add_argument("--reprice",type=Path)
    ap.add_argument("--named-prefix-out",type=Path)
    ap.add_argument("--summary",action="store_true",help="Also reconcile all-attempt and common-success cohorts")
    ap.add_argument("groups",nargs="*")
    args=ap.parse_args()
    if args.fixed_route and not args.commission_out:
        ap.error("Fixed routes require a sealed role audit")
    if args.timing_limits:
        if not args.groups or any(v for k,v in vars(args).items() if k not in ("timing_limits","groups")):
            ap.error("Provide only the survey groups and fixed-work timing output")
        data=timing_limits(args.groups)
        write(args.timing_limits,data)
    elif args.order_transfer:
        if any(v for k,v in vars(args).items() if k!="order_transfer"):
            ap.error("Choose only the order transfer")
        data=order_transfer()
        write(args.order_transfer,data)
    elif args.reprice:
        if any((args.named_prefix_out,args.summary,args.survey_out,args.prefix_out,
                args.public_check,args.commission_out,args.fixed_route,args.field_transfer)):
            ap.error("Choose the first decisions in isolation")
        if args.groups:
            if args.groups!=["row-cross18","row-cross19"]:
                ap.error("Supply the complete paired order check")
            data=dict(first=[first_price(k) for k in args.groups],sends=0)
        else:
            data=dict(first=[first_price("row-cross%d"%i) for i in (14,15,16,17)],
                      services=duration_transfer())
        write(args.reprice,data)
    elif args.field_transfer:
        if args.groups or any((args.named_prefix_out,args.summary,args.survey_out,args.prefix_out,
                              args.public_check,args.commission_out,args.fixed_route)):
            ap.error("Choose only the field projection")
        data=field_transfer()
        data["older_passages"]=old_passages()
        write(args.field_transfer,data)
    elif args.commission_out:
        if not args.groups or any((args.named_prefix_out,args.summary,args.survey_out,args.prefix_out,args.public_check)):
            ap.error("Provide only the named groups and the commission replay path")
        data=[(same_route_controls(k) if args.fixed_route else commissioned_prefix(k)) for k in args.groups]
        write(args.commission_out,data)
    elif args.named_prefix_out:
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
