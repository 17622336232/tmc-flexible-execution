"""Two-clock sensitivity for a five-front proposal, before and after S1.

Reads only prior six-front receipts for timing, never a new scene's answers.
The pressure split changes the outage sensitivity, not the ordinary prior.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import median

from research.flexed_v8.frontier_batches import forecast,propose
from research.flexed_v8.history import digest
from research.flexed_v8.mobile import Costs,State
from research.flexed_v8.packet_risk import validated,counts,stress
from research.flexed_v8.referee import read,lines
from research.flexed_v8.role_timing import robust,indices,recent_prices
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_mobile_prior import include_returned_packets,settled_turn
from scripts.flexed_v8_packet_replay import verified,exposures
from scripts.flexed_v8_report import check_attempts
from scripts.flexed_v8_role_history import traces
from scripts.flexed_v8_row import stops

ORDINARY=["row-dev%02d"%i for i in range(1,21)]
PRESSURE=["row-pressure%02d"%i for i in range(1,9)]
ORDER=tuple("S%d"%i for i in range(1,6))


def singles(h):
    items=[]
    for name in ORDINARY[5:]:
        folder=BASE/name
        cfg=read(folder/"registration.json")["config"]
        for arm in cfg["order"]:
            if arm in ("original","common","typefly","srdrone"):
                continue
            ep=folder/arm
            history=traces(ep,cfg["count"],h)
            if history["status"]!="single":
                continue
            check=verified(ep)
            qs=lines(check("private/robot/model_calls.jsonl"))
            first,other=qs[1:3]
            got=exposures(check,other)[other["input"]["current_image_id"]]
            if got["key"]!="S2" or got["camera_begin"]<first["dispatched_monotonic_seconds"]:
                raise ValueError("Unexpected second exposure")
            items.append(dict(history,at_first=got["received"]<first["return_monotonic_seconds"]))
    if ([{k:v for k,v in x.items() if k!="at_first"} for x in items]!=
            [v for v in h["ordered_fronts"] if v["status"]=="single"]):
        raise ValueError("Incomplete ordered service history")
    return items


def historical(h):
    """Keep the enhanced workers that were omitted by the older method list."""
    comparison=deepcopy(h)
    include_returned_packets(comparison,PRESSURE)
    pairs=[]
    seals={}
    for name in ORDINARY+PRESSURE:
        folder=BASE/name
        reg=folder/"registration.json"
        cfg=read(reg)["config"]
        for arm in cfg["order"]:
            ep=folder/arm
            if not ep.exists() or arm in ("original","typefly","srdrone"):
                continue
            check=verified(ep)
            if read(check("start.json"))["registration"]!=digest(reg):
                raise ValueError("Registration mismatch")
            seals[name+"/"+arm]=digest(ep/"digests.json")
            calls=lines(check("private/robot/model_calls.jsonl"))
            check_attempts(lines(check("private/robot/sends.jsonl")),calls,cfg["per_arm"])
            if len(calls)<=1:
                continue
            logs=lines(check("private/robot/scheduler.jsonl"))
            receipts={v["call"]:v for v in logs if v["event"]=="receipt"}
            seen=set()
            for j,q in enumerate(calls):
                data=q["input"]
                items=data.get("pending_surveys") or []
                code=(q.get("error") or {}).get("code")
                duration=q["return_monotonic_seconds"]-q["dispatched_monotonic_seconds"]
                if len(items)==2:
                    x,y=[v["station"] for v in items]
                    photo=exposures(check,q)
                    if (y!="S"+str(int(x[1:])+1) or len(q["image_sha256"])!=3
                            or any(photo[v["image_id"]]["key"]!=v["station"] for v in items)
                            or not code and not {x,y}<=set(receipts[j+1]["accepted"])):
                        raise ValueError("Unverified pair")
                    stage="start" if x=="S1" else "end" if y=="S"+str(cfg["count"]) else "middle"
                    pairs.append(dict(source=name,trial=arm,stage=stage,clock=duration,code=code))
                if name not in PRESSURE or not j or items or data.get("pending_recheck") or data.get("pending_details"):
                    continue
                k=data["geometry"]["station"]
                if k in seen or not k.startswith("S"):
                    continue
                seen.add(k)
                if settled_turn(data,calls[j-1],receipts.get(j)):
                    continue
                pic=data["current_image_id"]
                if exposures(check,q)[pic]["key"]!=k:
                    raise ValueError("Inconsistent source")
                answer=[r.get("facts",{}).get("cracked") for r in (q.get("output") or {}).get("records",[])
                        if r.get("object_id")==k and r.get("evidence_image_id")==pic]
                if not code and (len(answer)!=1 or type(answer[0]) is not bool or k not in receipts[j+1]["accepted"]):
                    raise ValueError("Unsupported response")
                comparison["mobile"].append(dict(block=name+"/"+arm,role="S",n=len(q["image_sha256"]),
                    duration=duration,status=code or "complete",outcome=None if code else answer[0]))
    paid=[(v["group"],v["duration"]) for v in comparison["adjacent_surveys"]
          if v.get("source_kind")=="returned-packet"]
    if Counter(paid)!=Counter((v["source"],v["clock"]) for v in pairs):
        raise ValueError("Lost paired requests")
    return pairs,comparison,seals


def sensitivity(c,opt,rows,w,first,last,pooled,outage):
    """Price from the current camera. Never reuse the past S1 waiting credit."""
    n=sum(w)
    if w not in ((1,2,2),(2,2)) or not rows:
        raise ValueError("Unsupported phase")
    shot=median(c.shots)
    path=ORDER[-n:]
    legs=[c.travel(a,b)+shot for a,b in zip(path,path[1:])]
    fees=opt["compute_ms"]/1000.*(n+len(w))
    field={k:defaultdict(list) for k in ("path","pooled")}
    for r in rows:
        for k in field:
            gains=[]
            for sub in indices(5,6):
                t=[r["duration"][i] for i in sub[-n:]]
                base=sum(max(x,y) for x,y in zip(t,legs+[0.]))
                credit=r["credit"] if k=="path" else pooled
                def service(i,size):
                    if size==1:
                        return t[sum(w[:i])]
                    return last if i==len(w)-1 else first
                target=forecast(w,legs,[shot]*n,service)["seconds"]
                gains.append(base-min(credit,t[-1])-target)
            field[k][r["group"]].append(min(gains))
    quotes={k:robust(v)*(1-outage)-fees for k,v in field.items()}
    return dict(widths=w,from_site=path[0],support=len(rows),groups=len(field["path"]),fees=fees,
                shared_s=min(quotes.values()),conditions=quotes)


def last_release_cut(ep,cfg):
    """Stop at the first close-up. An unanswered ID is never imputed."""
    from scripts.flexed_v8_mobile_analysis import audit,clock_data
    from scripts.flexed_v8_packet_replay import verified
    check=verified(ep)
    metrics=audit(ep,cfg)
    if cfg["count"]!=5:
        raise ValueError('Unexpected survey length')
    if read(check("start.json"))["registration"]!=digest(ep.parent/"registration.json"):
        raise ValueError("Unregistered run")
    jobs,body,open_body=clock_data(ep)
    questions=lines(check("private/robot/model_calls.jsonl"))
    journal=lines(check("private/robot/scheduler.jsonl"))
    first=next(b for a,b,kind,k in body if k==ORDER[0] and kind=="photo")
    closeup=next((a,b,k) for a,b,kind,k in body if k.startswith("D") and kind=="photo")
    target=closeup[2]
    call=next(i for a,b,_,i in jobs if a>=closeup[1])
    rows=questions[1:call-1]
    packets=[]
    known={}
    for i,r in enumerate(rows,2):
        # Use fields actually shown in the request, then require all their
        # original attachment records, individual answers and receipt times.
        data=r["input"]
        displayed=exposures(check,r)
        fields=data.get("pending_surveys") or [dict(station=data["geometry"]["station"],
                                                      image_id=data["current_image_id"])]
        accepted,=[x for x in journal if x["event"]=="receipt" and x["call"]==i]
        if (r.get("error") or accepted["conflict"] or accepted["violations"]
                or not first<=r["dispatched_monotonic_seconds"]<r["return_monotonic_seconds"]<=accepted["t"]
                or set(accepted["accepted"])!={v["station"] for v in fields}):
            raise ValueError("Not a clean front receipt")
        packets.append(len(fields))
        for item in fields:
            site=item["station"]
            photo=item["image_id"]
            if site in known or displayed[photo]["key"]!=site:
                raise ValueError("Repeated or mismatched exterior")
            value,=[z["facts"]["cracked"] for z in r["output"]["records"]
                    if z["object_id"]==site and z["evidence_image_id"]==photo]
            if type(value) is not bool:
                raise ValueError("Unknown exterior")
            known[site]=value
    q=questions[call-1]
    label=q["input"]["current_image_id"]
    frame=exposures(check,q)[label]
    last=rows[-1]
    sent=last["dispatched_monotonic_seconds"]
    back=last["return_monotonic_seconds"]
    path=[(a,b,k,x) for a,b,k,x in body if a>=first and b<=closeup[1]]
    nominal=[("photo","S1")]+[(kind,x) for x in ORDER[1:] for kind in ("move","photo","photo")]
    nominal.extend([("move",target),("photo",target)])
    if (open_body or len(jobs)!=len(questions) or tuple(known)!=ORDER
            or [k for k in known if known[k]]!=["S"+target[1:]] or accepted["remaining"]!=[target]
            or frame["key"]!=target or [(k,x) for _,_,k,x in path]!=nominal
            or not path[-2][1]<=frame["camera_begin"]<=closeup[0]<=frame["received"]<=closeup[1]
            or not sent<=path[-3][0]<path[-3][1]<=back<=accepted["t"]<=path[-2][0]
            or any(r["return_monotonic_seconds"]>path[-4][1] for r in rows[:-1])):
        raise ValueError("No common front-completion and close-up cut")
    # Every earlier service ended before the last front image and the
    # spare at the last station is wholly hidden in its own service.
    # This subtracts active body measures, not all flight elapsed time.
    body_s=sum(b-a for a,b,_,_ in path)
    cost=sum(b-a for a,b,_,_ in path[:-3]+path[-2:])
    return dict(arm=ep.name,passed=metrics["passed"],seal=digest(ep/"digests.json"),
                answered_id=not bool(q.get("error")),target=target,widths=packets,
                elapsed=closeup[1]-first,before_last=sent-first,last_service=back-sent,
                receipt_to_capture=closeup[1]-back,body_s=body_s,visible_body_s=cost,
                residue=closeup[1]-first-(back-sent)-cost)


def five_prefix():
    folder=BASE/"row-dev21"
    reg=folder/"registration.json"
    cfg=read(reg)["config"]
    fixed,early=(last_release_cut(folder/k,cfg) for k in ("without-history","early-group"))
    if fixed["target"]!=early["target"] or fixed["answered_id"] or not early["answered_id"]:
        raise ValueError("Check the common pre-read boundary")
    raw=fixed["elapsed"]-early["elapsed"]
    equal=raw-fixed["last_service"]+early["last_service"]
    return dict(rows=[fixed,early],registration=digest(reg),source=digest(Path(__file__)),sends=0,
                saved=raw,same_last=equal,same_last_and_visible_body=equal-fixed["visible_body_s"]+early["visible_body_s"],
                scope="Prefix through close-up capture only. Durations depend on question width. "
                      "Residue removes visible body time and terminal service, not a new simulation.")


def recorded_legs(group):
    """Price each next adjacent leg, reveal its actual duration only at arrival.

    These are the registered controller's actions. The time interval is
    movement onset to movement completion; it excludes model and setup time.
    A trajectory stops contributing after its first departure from the sweep.
    """
    from research.flexed_v8.mobile import distance
    folder=BASE/group
    registry=folder/"registration.json"
    spec=read(registry)
    cfg=spec["config"]
    path=Path(cfg["history"])
    h=read(path)
    if (cfg["id"]!=group or spec["files"][str(path)]!=digest(path)
            or any(group in Path(k).parts for k in h["sources"])):
        raise ValueError("New trajectory used as a historical prediction input")
    result=[]
    for name in cfg["order"]:
        ep=folder/name
        check=verified(ep)
        if read(check("start.json"))["registration"]!=digest(registry):
            raise ValueError("Worker not registered for the chosen clock")
        flight=iter(lines(check("private/flight/flight.jsonl")))
        initial=next(flight)
        goals=initial["goals"]
        costs=Costs(goals,dict(h,leg_span=cfg["policy"]["leg_span"]))
        at="H"
        pending=None
        count=0
        failed=False
        for row in flight:
            if row["event"]=="move_start":
                if pending:
                    raise ValueError("Overlapping segment")
                key=row["key"]
                if not key.startswith("S") or key not in goals or at==key:
                    break
                entry=None
                if at!="H":
                    if abs(distance(goals[at],goals[key])-2.)>.01:
                        break
                    # Use poses only, before looking at completion or success.
                    entry=dict(group=group,arm=name,order=count,base=costs.travel(at,key),
                        pooled=Costs(goals,h).front_duration(at,key,4),
                        updated=costs.front_duration(at,key,4))
                pending=(key,row["t"],entry)
            if row["event"] in ("move_end","move_failure"):
                if not pending or row["key"]!=pending[0] or row["t"]<=pending[1]:
                    raise ValueError("Unpaired motion time")
                key,before,entry=pending
                elapsed=row["t"]-before
                failed=row["event"]=="move_failure"
                if entry:
                    result.append(dict(entry,seconds=elapsed,failed=failed))
                    count+=1
                if failed:
                    break
                costs.update(at,key,elapsed)
                at=key
                pending=None
        if pending and pending[-1] and not failed:
            raise ValueError("An open segment cannot be priced")
    return result


def cost_scores(rows,variants=("base","pooled","updated")):
    from statistics import mean
    by=defaultdict(lambda:defaultdict(list))
    for row in rows:
        if not row["failed"]:
            by[row["group"]][row["arm"]].append(row)
    def scores(name):
        def average(g,fn):
            return mean(mean(fn(t[name]-t["seconds"]) for t in arm) for arm in g.values())
        return dict(abs_s=mean(average(g,abs) for g in by.values()),
                    bias_s=mean(average(g,float) for g in by.values()),
                    group_abs_s={k:average(g,abs) for k,g in by.items()})
    return dict(legs=len(rows),failed=sum(t["failed"] for t in rows),groups=len(by),
                arms=sum(len(g) for g in by.values()),prices={k:scores(k) for k in variants})


def movement():
    parts={"diagnostic":ORDINARY[14:]+["row-dev21"],"earlier":ORDINARY[5:14],
           "pressure":PRESSURE,"four":["row-dev22"]}
    result={}
    for block,cohort in parts.items():
        rows=[v for k in cohort for v in recorded_legs(k)]
        result[block]=dict(cost_scores(rows),runs=cohort,rows=rows)
    return dict(source=digest(Path(__file__)),method=digest(Path("research/flexed_v8/mobile.py")),
        support="Weighted equally by group then arm. Only consecutive survey starts before a detour. "
                "Failures are counted separately. These are already exposed development records. "
                "No change to navigation, flight, actual call counts or reported task results.",
        parts=result,requests=0)


def prefix_updates():
    """Same sealed observations, one new decision before opening the next reply.

    Clocks through group 21 only. Revalidate the received grant, accepted
    records, individual photos and dispatch times. The estimate of the cutoff
    uses the logged end of the decision less its measured runtime. The
    replay stops if the new rule leaves the observed path.
    """
    from research.flexed_v8.mobile import Ledger
    from research.flexed_v8.intent import Intention
    from scripts.flexed_v8_prefix_choices import projection
    from scripts.flexed_v8_role_history import followup_delays
    root=BASE/"row-dev22"
    ep=root/"flexed"
    check=verified(ep)
    manifest=root/"registration.json"
    reg=read(manifest)
    cfg=reg["config"]
    path=Path(cfg["history"])
    if (read(check("start.json"))["registration"]!=digest(manifest)
            or reg["files"][str(path)]!=digest(path)):
        raise ValueError("Unregistered history")
    h=read(path)
    if any(root.name in Path(k).parts or digest(Path(k))!=v for k,v in h["sources"].items()):
        raise ValueError("Cannot verify prior observations")
    prior=prefix_records(ORDINARY[5:])
    h=dict(h,front_release_delays=followup_delays(h),
           single_clock_profile=registered_service_profile(h,prior,until=root.name))
    opt=cfg["policy"]
    variants=dict(old={},travel=dict(measured_front_cost=True),
                  refreshed=dict(measured_front_cost=True,refresh_short_suffix=True),
                  full=dict(measured_front_cost=True,refresh_short_suffix=True,price_record_followups=True,
                            reserve_terminal_order=True),
                  live=dict(measured_front_cost=True,refresh_short_suffix=True,price_record_followups=True,
                            reserve_terminal_order=True,adjust_live_services=True))
    flight=iter(lines(check("private/flight/flight.jsonl")))
    start=next(flight)
    goals=start["goals"]
    costs=Costs(goals,dict(h,leg_span=opt["leg_span"]))
    ledger=Ledger(tuple(k for k in goals if k.startswith("S")),start["epoch"])
    intent=Intention()
    calls=iter(lines(check("private/robot/model_calls.jsonl")))
    log=iter(lines(check("private/robot/scheduler.jsonl")))
    at="H"
    motion=0.
    leg=None
    rows=[]
    for e in flight:
        if e["event"]=="move_start":
            if leg or e["key"] not in ledger.sites:
                break
            leg=e
        if e["event"]=="move_end":
            if not leg or leg["key"]!=e["key"] or e["t"]<=leg["t"]:
                raise ValueError("Missing or different move")
            costs.update(at,e["key"],e["t"]-leg["t"])
            motion+=e["t"]-leg["t"]
            at=e["key"]
            leg=None
        if e["event"]!="camera_end":
            continue
        stem="private/flight/"+e["name"]
        photo=read(check(stem+".json"))
        if (leg or at!=e["key"] or at!=photo["key"] or photo["epoch"]!=start["epoch"]
                or not photo["camera_begin"]<photo["received"]<=e["t"]
                or not photo["sha256"]==e["sha256"]==digest(check(stem+".jpg"))):
            raise ValueError("Unverified fresh front")
        costs.update(at,at,0.,photo=photo["received"]-photo["camera_begin"])
        if at=="H":
            continue
        i=len(rows)+1
        reply=next(calls)
        grant=next(v for v in log if v["event"]=="work-update")
        receipt=next(v for v in log if v["event"]=="receipt")
        entry=next(v for v in log if v["event"]=="front-schedule-declined")
        live=entry["decision"]
        cut=entry["t"]-live["compute_s"]
        if (not i==grant["call"]==receipt["call"]==reply["logical_job_attempt"]
                or entry["step"]!=i+1 or live["at"]!=at or e["t"]>cut or reply.get("error")
                or not reply["dispatched_monotonic_seconds"]<reply["return_monotonic_seconds"]
                <=grant["t"]<=receipt["t"]<=cut):
            raise ValueError("Prefix with an unsettled grant or an unissued image")
        shown=exposures(check,reply)
        prior=shown[reply["input"]["current_image_id"]]["key"]
        added=ledger.accept(reply["output"],shown,reply["return_monotonic_seconds"])
        intent=intent.update(ledger.sites,reply["output"],ledger.facts,ledger.conflict)
        ledger.offer=intent.order
        if (ledger.violations or ledger.conflict or intent.order[i-1]!=at
                or intent.on_finish!=grant["finish"] or intent.on_owed!=grant["on_owed"]
                or list(intent.order)!=receipt["offer"] or receipt["accepted"]!=added
                or [x.name for x in ledger.outstanding]!=receipt["remaining"]
                or added!=([] if i==1 else [intent.order[i-2]])):
            raise ValueError("Different accepted work or grant")
        if i>1:
            elapsed=reply["return_monotonic_seconds"]-reply["dispatched_monotonic_seconds"]
            if added!=[prior] or abs(receipt["feedback_s"]-elapsed)>1.e-7:
                raise ValueError("Missing or inconsistent single service")
            costs.feedback.append((prior,elapsed))
        state=State(intent.order,ledger.facts,at,0.,start["until"]-cut,cfg["per_arm"]-i,3,
                    cfg["motion_budget"]-motion,verified_finish=intent.on_finish,
                    local_detail=bool(opt.get("standing_offer") and opt.get("unique_closeup") and intent.on_record))
        choices={}
        for k,overrides in variants.items():
            d=propose(state,costs,dict(opt,**overrides),"flexed",intent.on_owed)
            choices[k]=dict(projection(d),compute_s=d["compute_s"],
                         single_shift_s=next((v["single_shift_s"] for v in d.get("estimates",())
                                              if "single_shift_s" in v),None),
                         release_limits=[v.get("continuation_upper_s") for v in d.get("estimates",())])
        finished=next(v for v in log if v["event"]=="survey-choice")
        old=choices["old"]
        before=projection(live)["estimates"]
        if (finished["step"]!=i+1 or finished["selected"]!="single"
                or live["selected"]!=old["selected"] or live["why"]!=old["why"]
                or len(before)!=len(old["estimates"])
                or any(a["widths"]!=b["widths"] or abs(a["gain_s"]-b["gain_s"])>.001
                       for a,b in zip(before,old["estimates"]))):
            raise ValueError("Did not reproduce the logged choice")
        rows.append(dict(at=at,cutoff_s=cut-start["t"],calls=i,observations=len(costs.feedback),
                      pending=state.work(),facts=state.facts,grant=intent.on_owed,
                      motion_s=motion,choices=choices))
        if choices["full"]["selected"]!=live["selected"]:
            break
    return dict(history=digest(path),registration=digest(manifest),seals=digest(ep/"digests.json"),
             source=digest(Path(__file__)),sends=0,rows=rows,delays=h["front_release_delays"],
             description="Decisions at real prefixes only. No counterfactual action, time saved or task score.")


def single_trace(ep,n):
    """Issue order, including incomplete fronts. No later answer gates an earlier row."""
    cfg=read(ep.parent/"registration.json")["config"]
    check=verified(ep)
    if read(check("start.json"))["registration"]!=digest(ep.parent/"registration.json"):
        raise ValueError("Mismatched dispatch registration")
    calls=lines(check("private/robot/model_calls.jsonl"))
    check_attempts(lines(check("private/robot/sends.jsonl")),calls,cfg["per_arm"])
    if calls[0].get("error"):
        return [],None,"interrupted-start"
    log=lines(check("private/robot/scheduler.jsonl"))
    receipts={r["call"]:r for r in log if r["event"]=="receipt"}
    first=next((r["call"] for r in log if r["event"]=="work-update" and r["on_owed"]),None)
    steps=[]
    previous=calls[0]["return_monotonic_seconds"]
    for i,job in enumerate(calls[1:n+1],1):
        data=job["input"]
        station="S%d"%i
        if (data["geometry"]["station"]!=station or data.get("pending_surveys")
                or data.get("pending_recheck") or data.get("pending_details")):
            return steps,first,"other-work"
        if (job["logical_job_attempt"]!=i+1 or previous>job["dispatched_monotonic_seconds"]
                or job["model"]!="gpt-6.1-terra" or job["reasoning_effort"]!="medium"
                or len(job["image_sha256"])!=(2 if i==1 else 3)
                or exposures(check,job)[data["current_image_id"]]["key"]!=station):
            raise ValueError("Non-comparable single")
        d=job["return_monotonic_seconds"]-job["dispatched_monotonic_seconds"]
        if not d>0:
            raise ValueError("Missing service duration")
        receipt=receipts.get(i+1)
        status=(job.get("error") or {}).get("code")
        if not status:
            status="complete" if (receipt and receipt["accepted"]==[station]
                    and not receipt["violations"] and not receipt["conflict"]) else "incomplete"
        steps.append(dict(stage=i,seconds=d,status=status))
        if status!="complete":
            return steps,first,status
        previous=receipt["t"]
    return steps,first,"finished" if len(steps)==n else "partial"


def prefix_records(groups):
    for group in groups:
        folder=BASE/group
        cfg=read(folder/"registration.json")["config"]
        for arm in cfg["order"]:
            if arm in ("typefly","srdrone","original"):
                continue
            ep=folder/arm
            rows,offer,reason=single_trace(ep,cfg["count"])
            yield dict(group=group,arm=arm,count=cfg["count"],grant=offer,reason=reason,
                       digest=digest(ep/"digests.json"),steps=rows)


def registered_service_profile(h,rows,until=None):
    """All ordinary first-pass observations present before the chosen cutoff."""
    prior=defaultdict(lambda:defaultdict(list))
    for earlier in rows:
        name=earlier["group"]
        if (not name.startswith("row-dev") or earlier["count"]!=6
                or until and until.startswith("row-dev") and name>=until):
            continue
        file=BASE/name/earlier["arm"]/"private/robot/model_calls.jsonl"
        if str(file) not in h["sources"]:
            continue
        if digest(file)!=h["sources"][str(file)]:
            raise ValueError("Unregistered timing source")
        for q in earlier["steps"]:
            if q["status"]=="complete":
                prior[q["stage"]][name].append(q["seconds"])
    return {str(i):dict(low=min(min(v) for v in samples.values()),
                       center=median(median(v) for v in samples.values()),
                       high=max(max(v) for v in samples.values()),groups=len(samples),
                       support=sorted(samples)) for i,samples in prior.items()}


def service_update():
    """Prequential diagnostic with the same dispatch cutoff for all rules.

    Predict the next successful single. Count losses apart. For each layout,
    use only earlier six-bay ordinary sources present in its registration.
    The final position has its own historical clock. Unfinished sweeps can
    contribute observations only before the first interruption or detour.
    """
    groups=ORDINARY[5:]+["row-dev21","row-dev22"]+PRESSURE
    rows=list(prefix_records(groups))
    predictions=[]
    frozen={}
    for group in groups:
        reg=read(BASE/group/"registration.json")
        path=Path(reg["config"]["history"])
        if digest(path)!=reg["files"][str(path)]:
            raise ValueError("Different forecast file")
        h=read(path)
        profile=registered_service_profile(h,rows,until=group)
        center={int(i):r["center"] for i,r in profile.items() if r["groups"]>=4}
        frozen[group]=dict(history=digest(path),centers=center,
                           support={i:r["support"] for i,r in profile.items()})
        for item in rows:
            if item["group"]!=group:
                continue
            residual=[]
            live=[]
            for receipt in item["steps"]:
                i=receipt["stage"]
                key=i if i!=item["count"] else 6
                if key not in center:
                    break
                c=center[key]
                if live:
                    forecast=dict(base=c,last=live[-1],updated=c+sum(residual)/(3+len(live)),
                                  pooled=(3*c+sum(live))/(3+len(live)))
                    updates=recent_prices(profile,live,[key])
                    forecast["clipped"]=c+updates[0] if updates else c
                    predictions.append(dict(group=group,arm=item["arm"],stage=i,
                            status=receipt["status"],seconds=receipt["seconds"],**forecast))
                if receipt["status"]!="complete":
                    break
                residual.append(receipt["seconds"]-c)
                live.append(receipt["seconds"])
    parts={}
    for kind,cohort in (("early",ORDINARY[9:14]),("late",ORDINARY[14:]+["row-dev21"]),
                        ("pressure",PRESSURE),("short",["row-dev22"])):
        subset=[r for r in predictions if r["group"] in cohort]
        scored=[dict(r,failed=r["status"]!="complete") for r in subset]
        stats=cost_scores(scored,("base","last","pooled","updated","clipped"))
        parts[kind]=dict(stats,runs=cohort)
    return dict(source=digest(Path(__file__)),sends=0,episodes=rows,forecasts=predictions,parts=parts,
                frozen=frozen,scope="Conditional next single service time. No imputation for outages, "
                "no new grades and no grouped response or flight cost inferred.")


def evaluate():
    config=Path("config/flexed_v8_mobile_21.json")
    cfg=read(config)
    opt=cfg["policy"]
    f=Path(cfg["history"])
    h=read(f)
    if any(digest(Path(k))!=v for k,v in h["sources"].items()):
        raise ValueError("Different timing sources")
    pairs,all_rows,seals=historical(h)
    subset=singles(h)
    stats={}
    for k,source in (("ordinary",h),("with_pressure",all_rows)):
        clocks,by=validated(source,4)
        raw=counts(by)
        stats[k]=dict(n=raw[0][1],loss=raw[0][2],stress=stress([1,2,2],raw))
    home=lines(BASE/"row-dev20/flexed/private/flight/flight.jsonl")[0]["goals"]["H"]
    c=Costs(dict(stops(5),H=home),dict(h,leg_span=opt["leg_span"]))
    s=State(ORDER,{},"S1",0.,709.,13,3,234.,verified_finish=True)
    initial=propose(s,c,opt,"flexed",True)
    item,=[x for x in initial["estimates"] if x["widths"]==[1,2,2]]
    if not item["opening_already_available"]:
        raise ValueError("Reference missing its first flight credit")
    high=item["worst_clock_s"][2]
    terminal=max(v["clock"] for v in pairs if not v["code"] and v["stage"]=="end" and v["source"] in ORDINARY)
    good=[x for x in subset if x["at_first"]]
    out={}
    for key,w,eligible in (("initial",(1,2,2),subset),("after",(2,2),subset),("arrived",(2,2),good)):
        out[key]=[sensitivity(c,opt,eligible,w,high,x,item["terminal_credit_s"],item["shared_interruption"])
                  for x in (high,terminal)]
    if abs(item["shared_s"]-out["initial"][0]["shared_s"])>1.e-7:
        raise ValueError("Original price not reproduced")
    gap=out["initial"][1]["shared_s"]-opt["margin"]
    return dict(history=digest(f),config=digest(config),source=digest(Path(__file__)),sends=0,
              limits="Sensitivity with unchanged route to H, no actual permission or new grade. "
              "Pressure history contributes to risk sensitivity only, not the initial price.",
              paired=pairs,clocks=[high,terminal],stats=stats,archives=seals,estimates=out,
              margin=opt["margin"],risk_to_erase=max(0.,gap)/s.remaining)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--five-prefix",action="store_true")
    p.add_argument("--movement",action="store_true")
    p.add_argument("--short-update",action="store_true")
    p.add_argument("--service-update",action="store_true")
    arg=p.parse_args()
    if arg.service_update:
        result=service_update()
        write(arg.out,result)
        for k,t in result["parts"].items():
            print(k,t["groups"],t["arms"],t["legs"],t["failed"],
                  [(name,round(v["abs_s"],5),round(v["bias_s"],5))for name,v in t["prices"].items()])
        raise SystemExit
    if arg.short_update:
        result=prefix_updates()
        write(arg.out,result)
        for x in result["rows"]:
            print(x["at"],x["pending"],[(k,c["why"],len(c["estimates"]),
                  round(max((v["gain_s"] for v in c["estimates"]),default=0),3))
                  for k,c in x["choices"].items()])
        raise SystemExit
    if arg.movement:
        result=movement()
        write(arg.out,result)
        for k,t in result["parts"].items():
            print(k,t["groups"],t["arms"],t["legs"],t["failed"],
                  [(name,round(v["abs_s"],5),round(v["bias_s"],5))for name,v in t["prices"].items()])
        raise SystemExit
    if arg.five_prefix:
        result=five_prefix()
        write(arg.out,result)
        for k in ("saved","same_last","same_last_and_visible_body"):
            print(k,result[k])
        raise SystemExit
    result=evaluate()
    write(arg.out,result)
    print(result["clocks"],result["risk_to_erase"])
    for k,entry in result["stats"].items():
        print(k,entry["n"],entry["loss"],entry["stress"]["maximum"])
    for k,v in result["estimates"].items():
        print(k,v[0]["support"],v[0]["groups"],[item["shared_s"] for item in v])
