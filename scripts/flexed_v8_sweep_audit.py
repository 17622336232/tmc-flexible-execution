"""Post-seal control and clock checks. No live planning or factual labels."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import audit,compare,BASE
from scripts.flexed_v8_mobile_clocks import model,transfer
from scripts.flexed_v8_mobile_integrity import timing_and_adoption


def audit_spares(ep,g,journal):
    """Reconcile spare count, real camera times, and actual use in the report."""
    root=ep/"private/flight"
    raw=lines(root/"flight.jsonl")
    originals=set()
    pictures={e["name"]:e for e in raw if e["event"]=="camera_end"}
    used={v["exposure"] for v in g["evidence"].values()}
    waiting=paid=0.
    services=lines(ep/"private/robot/model_calls.jsonl")
    intervals=[(q["dispatched_monotonic_seconds"],q["return_monotonic_seconds"]) for q in services]
    for event in journal:
        if event["event"]!="sweep-spare":
            continue
        k=event["exposure"]
        one=read(root/(event["original"]+".json"))
        two=read(root/(k+".json"))
        shot=pictures[k]
        if (k in originals or two["camera_begin"]<=one["received"]
                or two["ros_stamp"]<=max(one["ros_stamp"],two["after"])
                or two["epoch"]!=one["epoch"] or two["key"]!=one["key"]
                or event["site"]!=two["key"] or shot["t"]>event["t"]
                or two["sha256"]!=digest(root/(k+".jpg")) or shot["sha256"]!=two["sha256"]):
            raise ValueError("Unconfirmed extra photograph")
        originals.add(k)
        start=next(e["t"] for e in reversed(raw) if e["event"]=="camera_start" and e["t"]<shot["t"])
        paid+=shot["t"]-start
        waiting+=sum(max(0,min(shot["t"],b)-max(start,a)) for a,b in intervals)
    return dict(captures=len(originals),in_report=len(originals&used),camera_s=paid,overlap_s=waiting,
                exposed_s=paid-waiting)


def milestones(ep,g):
    """Reconcile the prefix and tail clocks at identical completion conditions.

    Only complete deliveries have valid boundaries. Two controllers can have
    different remaining work at their final front receipt. List IDs already
    read and allow comparisons at the final required receipt, too.
    """
    from scripts.flexed_v8_mobile_analysis import clock_data
    if not g["strict"]:
        return dict(complete=False,charged_s=g["restricted_s"])
    jobs,body,open_action=clock_data(ep)
    d=g["evidence"]
    run=read(ep/"result.json")
    start=run["started"]
    first=next(v[1] for v in body if v[2]=="photo" and v[3].startswith("S"))
    surveys=max(v["returned"] for k,v in d.items() if k.startswith("S"))
    at_return=max(v["returned"] for v in d.values())
    end=start+g["elapsed_s"]
    h=next(v[1] for v in body if v[2]=="move" and v[3]=="H" and v[1]>=at_return)
    marks=(start,first,surveys,at_return,h,end)
    if open_action or any(x>y for x,y in zip(marks,marks[1:])):
        raise ValueError("Unsupported delivery boundary")
    summary=[]
    for name,left,right in zip(("to_first_photo","remaining_fronts","remaining_ids","return","report"),
                                marks,marks[1:]):
        def cut(a,b):
            return max(0.,min(right,b)-max(left,a))
        service=sum(cut(a,b) for a,b,*_ in jobs)
        actual=sum(cut(a,b) for a,b,*_ in body)
        busy=sum(cut(max(a,u),min(b,v)) for a,b,*_ in jobs for u,v,*_ in body)
        blocked=service-busy
        idle=right-left-actual-blocked
        if min(idle,blocked,actual)<-.00001:
            raise ValueError("Unaccounted milestone time")
        summary.append(dict(segment=name,start_s=left-start,end_s=right-start,
             elapsed_s=right-left,body_s=actual,service_s=service,wait_s=blocked,overlap_s=busy,other_s=idle,
             starts=sum(left<=t<right for t,*_ in jobs)))
    if (sum(z["starts"] for z in summary)!=g["sends"] or any(abs(sum(z[k] for z in summary)-g[k])>.00001
          for k in ("elapsed_s","service_s","overlap_s","wait_s"))):
        raise ValueError("Mismatch between aggregate and phase timing")
    receipt={key:dict(step=q["call"],accepted_s=q["returned"]-start,
                    live_photo_s=q["camera"]-start) for key,q in d.items()}
    early_ids=[k for k,z in d.items() if k.startswith("D") and z["returned"]<=surveys]
    return dict(complete=True,phases=summary,at_last_front_s=surveys-start,earlier_ids=sorted(early_ids),
                at_all_facts_s=at_return-start,issued=receipt,
                remaining_after_first_s=at_return-first)


def stage(ep,cfg):
    a=audit(ep,cfg)
    g=read(ep/"grade.json")
    s=timing_and_adoption(ep,cfg,g)
    log=lines(ep/"private/robot/scheduler.jsonl")
    first=next((v for v in log if v["event"]=="survey-choice" and
                v.get("proof",{}).get("mode") in ("sweep","variable-fronts")),None)
    rejections=[v.get("reason") for v in log if v["event"] in ("sweep-cancel","sweep-rejected")]
    shifts=[v["site"] for v in log if v["event"]=="postponed"]
    credits=[v for v in s["advances"] if v["delivered"] and a["passed"]]
    moves=sum(v["real_overlap_s"] for v in credits)
    spare=audit_spares(ep,g,log)
    if moves+spare["overlap_s"]>a["overlap_s"]+.002:
        raise ValueError("Incorrectly credited simultaneous body work")
    billed=sum(v["both_delivered"] for v in s["combined"] if "both_delivered" in v)
    logs=dict(arm=ep.name,group=cfg["id"],entered=bool(first),declined=rejections,milestones=milestones(ep,g),
        estimate=first.get("value") if first else None,postponed=shifts,
        spares=spare,triples_delivered=sum(v.get("all_delivered",False) and v["exposure_count"]==3 for v in s["combined"]),paired_delivered=billed,all_pairs=s["combined"],details=s["detail_pairs"],
        useful_wait_s=moves,early=[v["site"] for v in credits],preparation_s=s["setup_s"],
        survey_moves=s["survey_transfers"],survey_wait_s=s["adopted_survey_transfer_s"],
        compute_ms=a["decision_ms"],slow_checks=s["overruns"],paid_s=a["restricted_s"])
    return a,logs


def calibrated(m,prior,n):
    """Matched role prices. Keep extra asks at their own actual times.

    Same-price sensitivity for an observed route. It does not claim that
    a different response clock would leave the controller behavior intact.
    """
    mobile=prior["mobile"]
    available=[v for v in mobile if not v["block"].endswith("/original") and v["status"]=="complete"]
    relevant={kind:median(v["duration"] for v in available if v["role"]==kind)
              for kind in ("S","D")}
    # Use a neutral grid for the first prompt, then compare at the same
    # role prices specified without access to the new results.
    def roles(name):
        return [k[0] for k in name.split("+")]
    merged=sorted(v["duration"] for v in prior["adjacent_surveys"] if v["ok"])
    details=sorted(v["duration"] for v in prior["released_detail_pairs"] if v["ok"])
    triple=sorted(v["duration"] for v in prior.get("triple_surveys",()) if v["ok"])
    grid=[]
    for aggregate in (min,median,max):
        prices={"entry":n}
        for name in m["durations"]:
            if name=="entry":
                continue
            kinds=roles(name)
            if len(kinds)==1:
                prices[name]=relevant[kinds[0]]
            elif kinds==["S","S"] and merged:
                prices[name]=aggregate(merged)
            elif kinds==["S","S","S"] and triple:
                prices[name]=aggregate(triple)
            elif kinds==["D","D"] and details:
                prices[name]=aggregate(details)
            else:
                return dict(supported=False,why="unpriced-judgment-group")
        scenario=transfer(m,prices)
        grid.append(dict(price=aggregate.__name__,seconds=scenario["seconds"],wait=scenario["blocking"]))
    return dict(supported=True,static=grid,first=n,single=relevant,unreplaced_s=m["extra_s"])


def review(group):
    path=BASE/group
    manifest=read(path/"registration.json")
    cfg=manifest["config"]
    if (path.name!=cfg["id"] or not path.name.startswith("row-dev")
            or cfg.get("calibration_cracks") is not None):
        raise ValueError("Only ordinary development")
    f=Path(cfg["history"])
    if digest(f)!=manifest["files"][str(f)]:
        raise ValueError("Historical pricing changed")
    history=read(f)
    rows=[]
    data=[]
    schedules={}
    for tag in cfg["order"]:
        ep=path/tag
        if not (ep/"digests.json").is_file():
            raise ValueError("Not all positions are sealed")
        row,controls=stage(ep,cfg)
        m=model(ep,cfg)
        if row["passed"]:
            controls["role_clock"]=calibrated(m,history,6.)
            controls["optimistic_floor_s"]=m["bound"]["with_entry_setup_s"]
            controls["accepted_groups"]=list(m["roles"].values())
            schedules[tag]=m
        controls["seals"]=digest(ep/"digests.json")
        data.append(controls)
        rows.append(row)
    comparison=compare(rows)
    for q in comparison:
        ref=q["reference"]
        if not q["both_passed"]:
            continue
        a=schedules["flexed"]
        b=schedules[ref]
        if set(a["durations"])==set(b["durations"]):
            # Split the actual observed gap, keeping every extra turn.
            part=q["decomposition"]
            shared=sum(b["durations"].values())-sum(a["durations"].values())
            q["observed_terms"]=dict(common_role_service_s=shared,extra_turns_s=b["extra_s"]-a["extra_s"],
                    body_s=part["body_s"],miscellaneous_s=part["other_s"],overlap_s=-part["overlap_s"])
            if abs(sum(q["observed_terms"].values())-part["restricted_s"])>1e-5:
                raise ValueError("Overlapping explanation terms")
            q["swapped"]=[dict(donor=v["name"],new=transfer(a,v["durations"])["seconds"],
                                 other=transfer(b,v["durations"])["seconds"]) for v in (a,b)]
    return dict(group=group,script=digest(Path(__file__)),registration=digest(path/"registration.json"),
        calibration=manifest["files"][str(f)],controls=data,pairs=comparison,
        evidence="One registered ordinary development block. Every failed attempt retained. Clock transfers are conditional retimings, not new estimates of deployable outcomes.")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("group")
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    if args.out.exists():
        p.error("Existing result")
    out=review(args.group)
    write(args.out,out)
    for v in out["controls"]:
        print(v["arm"],v["entered"],v["declined"],v["early"],v["paired_delivered"],v["spares"]["captures"],
              [round(q["seconds"],2) for q in v.get("role_clock",{}).get("static",[])])
