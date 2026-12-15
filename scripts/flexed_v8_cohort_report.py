"""Offline accounting of the matched continuation cohort.

No simulator, model client or reissued jobs. The public file contains only
outcomes, role choices and measured clocks. Evaluation of private trajectories
and reproduction of statistics from the public table are separate paths.
"""
from argparse import ArgumentParser
from collections import Counter
import csv
from math import isfinite
from pathlib import Path
from statistics import mean

from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_cross import validate_rows,first_filter_checks
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_generalization import ARM,GROUPS,FOLLOW_UP,config,code_id
from scripts.flexed_v8_mobile_analysis import BASE,audit,safe_table,check_csv,clock_data,overlap_at
from scripts.flexed_v8_plan_origin import inspect,PAPERS

PUBLIC=Path("docs/FLEXED_V8_TRANSFER_METRICS.csv")
FOLLOW_TABLE=Path("docs/FLEXED_V8_FOLLOWUP_METRICS.csv")
FOLLOW_DIGEST="256a50adffc69227511d16ddd317310bdd9946eeec1a49a12c4bab760932836b"
SNAPSHOT="b7796dd1f448447c68b53a1d7ef64b5eccb2dd3b06ae8b5305895bfc0e89faeb"
ROLES=("whole_read","whole_control","no_whole","no_request")
PARTS=("entry_wait_s","later_wait_s","flight_s","shutter_s","other_s")
METRICS=("restricted_s","elapsed_s","wait_s","dispatched","shots","service_s","body_s",
         "overlap_s","decision_ms","fixed_3_5s","fixed_6s","fixed_9s","setup_s","session_ready_s",*PARTS)


def clocks(folder,method):
    jobs,body,_=clock_data(folder)
    if not jobs:
        raise ValueError("Missing entry")
    wait=[]
    for j in jobs:
        wait.append(j[1]-j[0]-overlap_at([j],body,method))
    return sum(wait[:1]),sum(wait[1:])


def historical_phases():
    """Hold the set of tasks fixed for all methods, including setup time.

    Descriptive only. Later waits combine the role, number and timing of
    requests. A plan that happened to finish sooner need not be better.
    """
    from scripts.flexed_v8_plan_origin import OLD
    records=[inspect(n) for n in OLD]
    out={}
    for kind in ("all","target","conditional"):
        rows=[r for r in records if r["scope"]==kind]
        eligible=[v["group"] for v in rows if all(r["passed"] for r in v["arms"].values())]
        values={}
        for arm in ARM:
            obs=[]
            for name in eligible:
                f=BASE/name/arm
                a=audit(f,read(f.parent/"registration.json")["config"])
                t0,t1=clocks(f,arm)
                observed=lines(f/"private/robot/model_calls.jsonl")
                setup=sum(sum(c["preparation_seconds"].values()) for c in observed)
                obs.append(dict(seconds=a["elapsed_s"],start=t0,post=t1,physical=a["body_s"],
                                preparation=setup,residual=a["other_s"]-setup,
                                fixed_six=a["fixed_6s"],calls=a["dispatched"]))
            values[arm]={k:mean(r[k] for r in obs) for k in obs[0]} if obs else {}
        out[kind]=dict(attempted=len(rows),shared=eligible,means=values)
    return out


def named_route(n):
    """Separate use of an early photo from displacement of the return.

    No result replacement. If the target was confirmed while travelling to
    another site, compare that leg plus the measured return to every other
    direct flight home from the same station in the matching world. No
    similarity across missions, method-specific plan or service transfer.
    """
    name="row-cross%02d"%n
    root=BASE/name
    reg=read(root/"registration.json")
    cfg=reg["config"]
    if cfg["transfer"].get("scope")!="one":
        raise ValueError("Not a stopping search")
    methods={}
    traces={}
    for m in cfg["order"]:
        f=root/m
        a=audit(f,cfg)
        g=read(f/"grade.json")
        jobs,actions,incomplete=clock_data(f)
        visits=[k for _,_,kind,k in actions if kind=="move" and k.startswith("S")]
        methods[m]=dict(passed=a["passed"],visits=visits,adopted=a["adopted"])
        if not a["passed"]:
            continue
        if incomplete or not g["return_home"] or len(g["evidence"])!=1:
            raise ValueError("Not a completed search")
        target,link=next(iter(g["evidence"].items()))
        end=next(j for j in jobs if j[3]==link["call"])
        home=[(x,y,k) for x,y,kind,k in actions if kind=="move" and (k=="H" or k.startswith("home-leg-"))]
        if not home or not visits or home[0][0]<end[1]:
            raise ValueError("Unconfirmed return")
        direct=bool(len(home)==1 and home[0][2]=="H" and visits[-1]==target)
        methods[m].update(hit=target,rank=visits.index(target)+1,return_from=visits[-1],
            flight_home_s=sum(y-x for x,y,_ in home),direct_from_hit=direct)
        traces[m]=(end,actions,link,home)
    out=dict(group=name,attempts=methods,comparison=None)
    if "flexed" not in traces:
        return dict(out,why="no-complete-flexed-route")
    fdata=methods["flexed"]
    end,body,link,home=traces["flexed"]
    h0=home[0][0]
    if fdata["return_from"]==fdata["hit"]:
        return dict(out,why="no-displacement")
    events=lines(root/"flexed/private/robot/scheduler.jsonl")
    step=link["call"]
    def event(kind):
        return [r for r in events if r["event"]==kind and r.get("step")==step]
    over=event("search-overrun")
    move=event("advance")
    decision=event("selection")
    if (len(move)!=1 or len(over)!=1 or len(decision)!=1 or not decision[0].get("proof",{}).get("ok")
            or not decision[0].get("preauthorized_finish") or not event("standing-finish")
            or move[0]["origin"]!=fdata["hit"] or move[0]["site"]!=fdata["return_from"]
            or not end[0]<=move[0]["t"]<end[1] or len(home)!=1
            or not link["camera"]<=end[0]<end[1]<=h0):
        return dict(out,why="no-matched-return-authorization")
    continued=[(x,y,op,k) for x,y,op,k in body if x>=end[0] and y<=h0]
    if ([(op,k) for x,y,op,k in continued]!=[("move",move[0]["site"]),("photo",move[0]["site"])]
            or continued[0][0]>=end[1]):
        return dict(out,why="complex-trajectory")
    refs={m:v["flight_home_s"] for m,v in methods.items() if m!="flexed" and v.get("direct_from_hit")
          and v["hit"]==fdata["hit"]}
    if not refs:
        return dict(out,why="no-direct-control")
    ready=continued[-1][1]-end[0]
    travel=continued[0][1]-continued[0][0]
    service=end[1]-end[0]
    leftover=max(ready-service,0.)
    peer={}
    for m,ref in refs.items():
        short=ref-fdata["flight_home_s"]
        peer[m]=dict(shorter_home_s=short,net_if_fixed_s=short-leftover,
                     extra_flight_s=travel-short,break_even_s=max(0.,ready-short) if short>0 else None)
    return dict(out,why="conditional-motion-comparison",comparison=dict(
        origin=fdata["hit"],new=fdata["return_from"],receipt_s=service,next_ready_s=ready,
        spare_photo_s=continued[-1][1]-continued[-1][0],exposed_s=leftover,reference=peer,
        hit_estimate=(decision[0].get("endpoint_scores") or {}).get("hit",{}).get("gain_s"),
        scope="Fixed observed question and exposure. Only motion costs are compared. Extra material not used."))


def material_credit(folder,cfg):
    """Require consent, joint feasibility, a timed exposure and later adoption.

    The saved seconds are an intersection of action and service intervals.
    They describe a fixed observed trace, not a new closed-loop run. Count
    neither an unrelated shot nor a faster possible route as material use.
    """
    from research.flexed_v8.attachments import shown_ids
    grade=read(folder/"grade.json")
    if not grade["strict"] or not grade["adopted"]:
        return []
    d=folder/"private/robot"
    calls=lines(d/"model_calls.jsonl")
    log=lines(d/"scheduler.jsonl")
    jobs,body,_=clock_data(folder)
    trace=[]
    for adoption in grade["adopted"]:
        k=adoption["key"]
        n=adoption["step"]
        src=grade["evidence"][k]
        shot=read(d/(src["source"]+".json"))
        begin,end,_,_=jobs[n-1]
        selection=[r for r in log if r["event"]=="selection" and r["step"]==n]
        action=[r for r in log if r["event"]=="advance" and r["step"]==n and r["site"]==k]
        if len(action)!=1 or len(selection)!=1:
            raise ValueError("No unique advance, keep as an unsupported case")
        act,plan=action[0],selection[0]
        mode=plan["selected"]
        a,b,_,_=next(z for z in body if z[2]=="move" and z[3]==k and z[0]>=act["t"])
        c,y,_,_=next(z for z in body if z[2]=="photo" and z[3]==k and z[0]==src["camera"])
        j=src["call"]
        assert_link=(begin<=plan["t"]<=act["t"]<=a<end and b<=c<=shot["received"]<=y<=jobs[j-1][0]
                     and plan.get("proof",{}).get("ok") and plan.get("target")==k and plan.get("at")==act["origin"]
                     and mode==act["selected"] and src["source"]==adoption["source"] and j>n
                     and src["source"] in shown_ids(calls[j-1]["input"]) and shot["key"]==k
                     and src["exposure"]==shot["exposure"] and src["returned"]==jobs[j-1][1]
                     and (y<=end)==adoption["exposure_before_return"])
        if not assert_link:
            raise ValueError("Unexpected source, order or clock")
        released_after=None
        if k.startswith("D"):
            required=grade["evidence"]["S"+k[1:]]
            if cfg["transfer"]["condition"]["op"].startswith("all_"):
                released_after=max(grade["evidence"][f"S{i}"]["returned"] for i in range(1,cfg["count"]+1))
            else:
                released_after=required["returned"]
            if released_after>act["t"]:
                raise ValueError("Conditional motion before its release")
        # Isolate the observed action overlap. Other latencies and choices
        # may change in a real intervention, so this is not an effect size.
        covered=sum(max(0.,min(v,end)-max(u,begin)) for u,v in ((a,b),(c,y)))
        accepted=next((r["call"] for r in log if r["event"]=="receipt" and r["call"]>=j and
                   k in r["accepted"] and src["source"] in r.get("source_ids",[]) and any(
                       row.get("evidence_image_id")==src["source"] for row in
                       (calls[r["call"]-1].get("output") or {}).get("records",[]))),None)
        if accepted is None:
            raise ValueError("Cannot confirm adoption by the execution controller")
        trace.append(dict(site=k,step=n,used_on=j,accepted_on=accepted,arrived_before_answer=y<=end,mode=mode,
                paid_s=b-a+y-c,covered_s=covered,branches=plan["proof"].get("branches"),
                same_destination=any(r["event"]=="same-destination" and r["step"]==n for r in log),
                released_before_start_s=act["t"]-released_after if released_after is not None else None))
    if sum(t["covered_s"] for t in trace)>grade["overlap_s"]+1.e-5:
        raise ValueError("Counted more time than actual intersection")
    return trace


def request_work(folder):
    """Count re-presented images and report rows, including failed calls.

    These are transport counts, not assertions that a model could safely
    forget a frame or that any given service would have lasted less.
    Re-use requires the same exposure and hash, not just similar pixels.
    """
    from research.flexed_v8.attachments import shown_ids
    d=folder/"private/robot"
    calls=lines(d/"model_calls.jsonl")
    seen=set()
    def pairs(r):
        return {(x["evidence_image_id"],str(x.get("object_id"))):
                x.get("facts") for x in r if isinstance(x,dict) and type(x.get("evidence_image_id")) is str}
    fields=Counter()
    for j,c in enumerate(calls,1):
        data=c["input"]
        attached=shown_ids(data)
        evidence=pairs(data.get("records",[]))
        if len(attached)!=len(c["image_sha256"]):
            raise ValueError("Unavailable observation ordering")
        known={k for k,v in evidence}
        repeated=0
        previously_read=0
        for key,h in zip(attached,c["image_sha256"]):
            meta=read(d/(key+".json"))
            if meta["image_id"]!=key or meta["sha256"]!=h:
                raise ValueError("Unverified frame")
            sign=(meta["exposure"],h)
            if sign in seen:
                repeated+=1
                previously_read+=int(key in known)
            seen.add(sign)
        fields["image_attachments"]+=len(attached)
        fields["repeated_images"]+=repeated
        fields["already_in_record"]+=previously_read
        q=data.get("question_photos") or []
        if len(q)>1 and all(r.get("image_id") in known for r in q):
            fields["probe_all_recorded"]+=1
        answer=c.get("output") or {}
        report=(answer.get("report") or {}).get("records",[]) or []
        if report:
            repeated_rows=sum(v is not None and v==evidence.get(key) for key,v in pairs(report).items())
            fields["report_duplicate_rows"]+=repeated_rows
            fields["report_rows"]+=len(report)
        if j>1:
            fields["later_attachments"]+=len(attached)
            fields["later_calls"]+=1
            fields["later_read_only"]+=int(bool(q))
            fields["later_seconds"]+=c["return_monotonic_seconds"]-c["dispatched_monotonic_seconds"]
    return fields


def context_summary(ids):
    from scripts.flexed_v8_plan_origin import OLD
    result={}
    for n in ids:
        f=BASE/("row-cross%02d"%n)
        cfg=read(f/"registration.json")["config"]
        t=cfg["transfer"]
        family="conditional" if t.get("mode")!="survey" else t.get("scope","all")
        label=("earlier" if n in OLD else "matched")+"-"+family
        for m in ARM:
            a=audit(f/m,cfg)
            c=request_work(f/m)
            c["episodes"]=1
            c["passed"]=int(a["passed"])
            result.setdefault(label,{}).setdefault(m,Counter()).update(c)
    return result


def stage(cfg):
    t=cfg["transfer"]
    return t.get("scope") or ("global" if t["condition"]["op"].startswith("all_") else "local")


def details(n,method,arm):
    cfg=config(n)
    folder=BASE/cfg["id"]/method
    raw=audit(folder,cfg)
    root=folder/"private/robot"
    events=lines(root/"scheduler.jsonl")
    calls=lines(root/"model_calls.jsonl")
    if (arm["calls"]!=raw["dispatched"] or any(c["model"]!=cfg["model"] or
            c["reasoning_effort"]!=cfg["effort"] for c in calls)):
        raise ValueError("Unmatched transport or call ledger")
    t0,t1=clocks(folder,method)
    if abs(raw["wait_s"]-t0-t1)>.001:
        raise ValueError("Overlapping wait attribution")
    full=[r for r in arm["issued"] if r["whole"]]
    share=("whole_"+full[0]["role"] if full else "no_whole" if len(calls)>1 else "no_request")
    announced="unspecified"
    if method in PAPERS:
        p=arm["authored"]
        announced="whole" if p["whole"] else "stop" if p["found"] else "other" if p["program"] else "absent"
    elif method=="flexed":
        announced=(arm.get("reader") if n in FOLLOW_UP else arm.get("basis")) or "unspecified"
        if n in FOLLOW_UP and announced=="cancel":
            announced="unspecified"
        if announced not in ("each","together","unspecified"):
            announced="invalid"
    d=arm.get("decision",{})
    cmp=d.get("comparison",{})
    comparison=bool(cmp.get("supported"))
    chosen=d.get("selected","") if comparison else ""
    if comparison and (announced!=cmp["basis"] or not d.get("proof",{}).get("ok")
            or not arm["group_permitted"] or not arm["verified"] or arm.get("reader")!=(announced if n in FOLLOW_UP else "probe")):
        raise ValueError("Choice without a valid plan")
    reached=bool(comparison and ((chosen=="combine" and share=="whole_read") or
                  (chosen=="single" and len(calls)>1 and len(calls[1]["input"].get("question_photos",[]))==1)))
    comparison_outcome=("kept" if cmp.get("same_as_plan") else "changed") if comparison else "not_compared"
    correctness=None
    if method=="flexed" and cfg["transfer"].get("first_turn_filter"):
        correctness=first_filter_checks(folder,cfg)["boundary_ok"]
    err=Counter((c.get("error") or {}).get("code") or "unknown" for c in calls if c.get("error"))
    preparation=[c["preparation_seconds"] for c in calls]
    setup=sum(sum(a.values()) for a in preparation)
    session_ready=sum(a["credentials"] for a in preparation)
    adoption=material_credit(folder,cfg)
    extra=request_work(folder)
    result=dict(next(safe_table([raw])),task_scope=stage(cfg),entry_wait_s=round(t0,6),later_wait_s=round(t1,6),
        adopted_overlap_s=round(sum(t["covered_s"] for t in adoption),6),
        adopted_detail=sum(t["site"].startswith("D") for t in adoption),
        read_again_for_adoption=sum(t["accepted_on"]!=t["used_on"] for t in adoption),
        **{k:extra[k] for k in ("image_attachments","repeated_images","already_in_record","probe_all_recorded",
                                 "report_duplicate_rows","report_rows","later_read_only")},
        same_next_goal=sum(t["same_destination"] for t in adoption),
        setup_s=round(setup,6),session_ready_s=round(session_ready,6),
        first_plan=announced,first_group_requested=bool(arm.get("asked_group")),
        first_group_grant=bool(arm.get("group_permitted")),
        first_finish_grant=bool(arm.get("verified")),whole_request=share,whole_adopted=arm["adopted"],
        selection=comparison_outcome,scheduler_choice=chosen,choice_reached=reached,
        prior_choice=cmp.get("prior_choice",""),candidate_gain_seconds=(round(cmp["alternative_gain_s"],6) if comparison else ""),
        boundary_check=correctness if correctness is not None else "",
        unused_spare_count=sum(e["event"]=="sweep-spare" and e.get("exposure") not in {
            v["exposure"] for v in read(folder/"grade.json")["evidence"].values()} for e in events),
        requests_failed=sum(err.values()),timeouts=err["timeout"])
    if n in FOLLOW_UP:
        result.update(delegation(events,calls,arm,method,announced,stage(cfg)))
    return result


def delegation(events,calls,arm,method,announced,scope):
    """Separate declared plans, actual evidence-only calls and fallback."""
    def records(label):
        return [v for v in events if v["event"]==label]
    programmed=records("stage-plan")
    commissioned=[v for v in records("read-control-offer") if v["granted"]]
    if len(programmed)+len(commissioned)>1:
        raise ValueError("Unexpected repeated commissioning")
    if programmed and (scope not in ("global","local") or programmed[0]["incumbent"]!=announced):
        raise ValueError("Changed staged plan")
    offers=programmed+commissioned
    if offers and (method!="flexed" or not arm["verified"] or announced not in ("each","together")
                  or announced=="together" and not arm["group_permitted"]):
        raise ValueError("Missing first plan")
    first=next((r for r in arm["issued"] if r["role"]=="read"),{})
    width=first.get("photos",0)
    kind="none" if not offers else ("conditional" if programmed else "independent")
    for item in records("stage-request"):
        actual=calls[item["step"]-1]["input"]["question_photos"]
        if [r["view"] for r in actual]!=item["sites"] or [r["image_id"] for r in actual]!=item["ids"]:
            raise ValueError("Mismatched commissioned question")
    if programmed and width and width!=(4 if announced=="together" else 1):
        raise ValueError("Unexplained staged change")
    moves=[r for r in records("selection") if r.get("target") and r.get("matched_stage")]
    return dict(delegation=kind,first_read_width=width,
                stage_reads=len(records("stage-request")),stage_followed=len(records("stage-follow")),
                stage_returned=len(records("stage-control-returned")),
                direct_leg_evaluations=len(moves),
                direct_leg_changes=sum(r["selected"]!="wait" for r in moves),
                ignored_suggestions=len(records("sensor-advice-ignored")),
                camera_returned=len(records("read-control-returned")))


def cohort(ids):
    if not ids or len(set(ids))!=len(ids):
        raise ValueError("Missing or repeated group")
    expected=FOLLOW_DIGEST if set(ids)<=set(FOLLOW_UP) else SNAPSHOT if set(ids)<=set(GROUPS) else None
    configs=[config(n) for n in ids]
    regs=[read(BASE/c["id"]/"registration.json") for c in configs]
    if (any(r["config"]!=c for r,c in zip(regs,configs)) or code_id(regs)!=expected
            or len({r["world"] for r in regs})!=len(regs)):
        raise ValueError("Different source, configuration or duplicate world")
    rows=[]
    for i,c in zip(ids,configs):
        checks=inspect(i)
        rows.extend(details(i,m,checks["arms"][m]) for m in c["order"])
    return rows


def check_public(path,*,complete=True,follow_up=False):
    rows=check_csv(path)
    by=validate_rows(rows)
    ids=FOLLOW_UP if follow_up else GROUPS
    scope={config(n)["id"]:stage(config(n)) for n in ids}
    if (complete and set(scope)!=set(by)) or not set(by)<=set(scope):
        raise ValueError("Missing or unexpected registration")
    for r in rows:
        q=r["selection"]
        if follow_up:
            if (r["delegation"] not in ("none","independent","conditional")
                or not 0<=int(r["first_read_width"])<=4
                or not 0<=int(r["stage_followed"])<=int(r["stage_reads"])<=int(r["later_read_only"])
                or not 0<=int(r["direct_leg_changes"])<=int(r["direct_leg_evaluations"])<=int(r["stage_reads"])
                or any(not 0<=int(r[k])<=int(r["dispatched"]) for k in
                       ("stage_returned","ignored_suggestions","camera_returned"))
                or bool(int(r["first_read_width"]))!=bool(int(r["later_read_only"]))
                or r["delegation"]!="none" and (r["method"]!="flexed" or r["first_finish_grant"]!="True"
                    or r["first_plan"] not in ("each","together")
                    or r["first_plan"]=="together" and r["first_group_grant"]!="True")
                or r["delegation"]=="conditional" and (r["task_scope"] not in ("local","global")
                     or int(r["first_read_width"]) not in (0,4 if r["first_plan"]=="together" else 1))
                or r["delegation"]!="conditional" and int(r["stage_reads"])
                or q!="not_compared" and r["delegation"]!="independent"):
                raise ValueError("Inconsistent camera continuation")
        plans=("whole","stop","other","absent") if r["method"] in PAPERS else (
            ("each","together","unspecified","invalid") if r["method"]=="flexed" else ("unspecified",))
        if (r["first_plan"] not in plans or r["boundary_check"] not in ("","True","False")
                or any(int(r[k])<0 for k in ("adopted_detail","same_next_goal","probe_all_recorded","later_read_only"))
                or int(r["probe_all_recorded"])>int(r["dispatched"])
                or int(r["later_read_only"])>=int(r["dispatched"])
                or r["method"]!="flexed" and any(r[k]=="True" for k in
                   ("first_group_requested","first_group_grant","first_finish_grant"))
                or r["whole_request"]=="no_request" and int(r["dispatched"])!=1):
            raise ValueError("Inconsistent offer or exposure count")
        if (r["task_scope"]!=scope[r["group"]] or r["whole_request"] not in ROLES or
                abs(sum(float(r[k]) for k in PARTS)-float(r["elapsed_s"]))>1.e-5 or
                min(float(r["entry_wait_s"]),float(r["later_wait_s"]))<0 or
                not 0<=float(r["session_ready_s"])<=float(r["setup_s"]) or
                not 0<=int(r["timeouts"])<=int(r["requests_failed"])<=int(r["dispatched"]) or
                r["passed"]=="True" and int(r["requests_failed"]) or
                not 0<=int(r["unused_spare_count"])<=int(r["shots"]) or
                not 0<=int(r["already_in_record"])<=int(r["repeated_images"])<=int(r["image_attachments"]) or
                not 0<=int(r["report_duplicate_rows"])<=int(r["report_rows"]) or
                not 0<=float(r["adopted_overlap_s"])<=float(r["overlap_s"])+1.e-5 or
                not 0<=int(r["read_again_for_adoption"])<=int(r["adopted"]) or
                not 0<=max(int(r["adopted_detail"]),int(r["same_next_goal"]))<=int(r["adopted"]) or
                r["whole_adopted"]=="True" and not r["whole_request"].startswith("whole_")):
            raise ValueError("Inconsistent phase data")
        for k in ("choice_reached","whole_adopted","first_group_requested","first_group_grant","first_finish_grant"):
            if r[k] not in ("True","False"):
                raise ValueError("Non-Boolean receipt")
        if r["first_group_grant"]=="True" and r["first_group_requested"]!="True":
            raise ValueError("Permission without an offer")
        if q=="not_compared":
            if any(r[k] for k in ("scheduler_choice","candidate_gain_seconds","prior_choice")) or r["choice_reached"]=="True":
                raise ValueError("A missing comparison is not evidence")
            continue
        incumbent={"each":"single","together":"combine"}.get(r["first_plan"])
        chosen=r["scheduler_choice"]
        benefit=float(r["candidate_gain_seconds"])
        if (r["method"]!="flexed" or r["task_scope"]!="all" or not incumbent or not isfinite(benefit)
                or r["first_group_grant"]!="True" or r["first_finish_grant"]!="True"
                or q not in ("kept","changed") or chosen not in ("single","combine")
                or r["prior_choice"] not in ("single","combine")
                or (chosen!=incumbent)!=(q=="changed")
                or abs(benefit-.25)>.000001 and (benefit>.25)!=(q=="changed")
                or chosen=="combine" and r["choice_reached"]=="True" and r["whole_request"]!="whole_read"):
            raise ValueError("Misattributed execution change")
    return rows


def aggregate(rows):
    data={}
    for r in rows:
        data.setdefault(r["group"],{})[r["method"]]=r
    if any(set(v)!=set(ARM) for v in data.values()):
        raise ValueError("Only complete matching blocks")
    shared=[g for g,v in data.items() if all(r["passed"]=="True" for r in v.values())]
    def avg(arm,keys):
        return {k:mean(float(data[g][arm][k]) for g in keys) for k in METRICS} if keys else {}
    arms={}
    for m in ARM:
        own=[v[m] for v in data.values()]
        arms[m]=dict(pass_count=sum(r["passed"]=="True" for r in own),
                failures=[r["group"] for r in own if r["passed"]=="False"],all_attempts=avg(m,data),
                matched_success=avg(m,shared),whole=sum(r["whole_request"].startswith("whole_") for r in own),
                adopted=sum(r["whole_adopted"]=="True" for r in own),timeouts=sum(int(r["timeouts"]) for r in own))
    effects={}
    for m in ("original",*PAPERS):
        complete=[k for k,v in data.items() if v[m]["passed"]==v["flexed"]["passed"]=="True"]
        diff=lambda k:float(data[k][m]["restricted_s"])-float(data[k]["flexed"]["restricted_s"])
        savings=lambda ks:sum(diff(g) for g in ks)/sum(float(data[g][m]["restricted_s"]) for g in ks)
        partial=[savings([g for g in data if g!=excluded]) for excluded in data] if len(data)>1 else []
        effects[m]=dict(paired=complete,all_restricted_savings=savings(data),
                       paired_elapsed_savings=savings(complete) if complete else None,
                       leave_one_out_range=[min(partial),max(partial)] if partial else [],
                       total_pass_advantage=arms["flexed"]["pass_count"]-arms[m]["pass_count"],
                       same_success_delta={k:avg(m,shared)[k]-avg("flexed",shared)[k] for k in PARTS} if shared else {})
    return dict(groups=list(data),shared=shared,arms=arms,effects=effects,
                plans=dict(Counter(v["flexed"]["selection"] for v in data.values())))


def report(rows):
    out={}
    for label,scopes in (("all_tasks",("one","all","local","global")),("natural",("all","one")),
                         ("mandatory",("all",)),("target",("one",)),("gated",("local","global"))):
        group=[r for r in rows if r["task_scope"] in scopes]
        if group:
            out[label]=aggregate(group)
    return out


def save_table(destination,rows):
    with destination.open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--table",type=Path)
    parser.add_argument("--follow-up",action="store_true")
    parser.add_argument("--build",action="store_true")
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--historical-phases",action="store_true")
    opt=parser.parse_args()
    if opt.historical_phases:
        if not opt.out or opt.build or opt.audit:
            parser.error("Use a fresh analysis file for historical phases")
        write(opt.out,historical_phases())
        raise SystemExit(0)
    ids=FOLLOW_UP if opt.follow_up else GROUPS
    opt.table=opt.table or (FOLLOW_TABLE if opt.follow_up else PUBLIC)
    if opt.build:
        save_table(opt.table,cohort(ids))
    rows=check_public(opt.table,follow_up=opt.follow_up)
    if opt.audit and rows!=[{k:str(v) for k,v in entry.items()} for entry in cohort(ids)]:
        raise ValueError("Different private and published observations")
    summary=report(rows)
    if opt.out:
        write(opt.out,summary)
    for name,part in summary.items():
        print(name,len(part["groups"]),len(part["shared"]),part["plans"])
        for k,v in part["arms"].items():
            print(k,v["pass_count"],*(round(v["all_attempts"][f],2) for f in ("restricted_s","elapsed_s","wait_s","dispatched")))
