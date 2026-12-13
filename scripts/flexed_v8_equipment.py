"""Measure shared-source opportunity and a conditional saving ceiling, no new requests.

Only robot observation archives enter discovery. The first stage seals proposals
before consulting later calls or grades. The second measures which matching
requests were actually executed; the classifier's returned value is NEVER used
to substitute for another reply. These are earlier max traces, not V8 trials.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from research.flexed_v8.history import digest,stats
from research.flexed_v8.referee import read,lines
from research.flexed_v8.row import Region,SharedRead,candidate
from research.flexed_v8.schedule import union,Route,route_options
from scripts.flexed_v8_diagnostics import write

DEFAULT=Path("outputs/flexed-v8/mechanism-01/index.json")

def source(robot,first,events):
    name=first["input"].get("onboard_image_id")
    matches=[e for e in events if e.get("event")=="frozen_photo" and e.get("frame_id")==name
             and e["monotonic_seconds"]<=first["dispatched_monotonic_seconds"]]
    if len(matches)!=1:
        return None
    sig=matches[0]["image_sha256"]
    for file in robot.glob("probe_????.json"):
        meta=read(file)
        if (meta.get("frame_id")==name and meta["sha256"]==sig and file.with_suffix(".jpg").exists()
                and digest(file.with_suffix(".jpg"))==sig):
            return dict(frame=name,verified=True,digest=sig,available=matches[0]["monotonic_seconds"])
    return None

def discover(index,out):
    files={r["file"] for r in index["requests"]}
    rows=[]
    frozen={}
    encounters=[]
    for f in sorted(files):
        path=Path(f)
        if digest(path)!=index["manifest"][f]:
            raise ValueError("Previous model trace changed")
        tasks={}
        frames={}
        timeline=path.with_name("timeline.jsonl")
        stamps=[]
        if str(timeline) in index["manifest"]:
            if digest(timeline)!=index["manifest"][str(timeline)]:
                raise ValueError("Previous timeline changed")
            stamps=lines(timeline)
        for i,item in enumerate(lines(path)):
            request=item.get("input") or {}
            if item.get("role")!="robot":
                continue
            instruction=request.get("authorized_task","")
            if ("裂纹" in instruction and (item.get("output") or {}).get("conditional")):
                tasks[0]=(instruction,item)
            if "裂纹" in request.get("question","") and "target_id" in request:
                frames.setdefault(request.get("frame_id"),0)
                frames[request.get("frame_id")]+=1
            if ("onboard_image_id" not in request or "裂纹" not in request.get("question","")):
                continue
            if item.get("model")!="gpt-6.1-terra" or item.get("reasoning_effort")!="max":
                raise ValueError("Do not mix model strata")
            task,plan=tasks.get(0,("",{}))
            picture=source(path.parent,item,stamps) if "dispatched_monotonic_seconds" in item else None
            offer=candidate(task,plan,item,picture)
            key=sha256((f+"#"+str(i)).encode()).hexdigest()[:16]
            rows.append(dict(key=key,entry=asdict(offer)))
            frozen[key]=dict(path=f,row=i)
        if frames:
            encounters.extend(frames.values())
    write(out/"offers.json",rows)
    write(out/"locations.json",frozen)
    return dict(sources_with_judgments=len(encounters),requests=sum(encounters),
                multi=sum(n>1 for n in encounters),groups=dict(Counter(encounters)))


def first_reads(offer,rows):
    chosen={}
    repeats=0
    for i,request in enumerate(rows):
        key=offer.matches(request.get("dispatched_monotonic_seconds",-1),request["input"],
                          request["image_sha256"])
        if key is None:
            continue
        if key in chosen:
            repeats+=1
            continue
        chosen[key]=(i,request)
    return list(chosen.values()),repeats


def observed_roles(items,episode):
    """Measured service time by role. Intersect with physical occupancy
    separately; these numbers are not a set of removable requests.
    """
    duration=Counter()
    spend=Counter()
    timing=read(episode/"clean_timing.json")["intervals"]
    busy=union([(u["start"],u["finish"]) for k in ("action","observation")
                for u in timing.get(k,[]) if u.get("finish") is not None])
    for row in items:
        if row["role"]!="robot":
            continue
        data=row["input"]
        name=next((m for k,m in (("supported_fields","task_program"),
            ("onboard_image_id","localize"),("target_id","judgment"),
            ("reference_target","follow_"+str(data.get("field"))),("current_image_id","native"),
            ("proposed_report","report_review")) if k in data),"other")
        if name=="native" and "next_view_check" in (row.get("output") or {}) and not (row.get("output") or {}).get("action"):
            name="segmented_comment"
        if "dispatched_monotonic_seconds" not in row or "return_monotonic_seconds" not in row:
            raise ValueError("Unsupported successful service clock")
        a,b=(row[k] for k in ("dispatched_monotonic_seconds","return_monotonic_seconds"))
        overlap=sum(max(0.,min(b,y)-max(a,x)) for x,y in busy)
        duration[name]+=b-a
        spend[name]+=max(0.,b-a-overlap)
    return dict(service=dict(duration),blocking=dict(spend),busy_s=sum(b-a for a,b in busy))


def motion_only_calls(index):
    """Audit apparent redundancies; no downstream decision can create its own offer.
    Only consecutive robot dispatches in the same task are considered. An
    unchanged view does not imply unchanged state or a safe route.
    """
    counts=Counter()
    predecessors=Counter()
    seconds=Counter()
    files=sorted({r["file"] for r in index["requests"] if r["phase"]=="native"})
    for path in files:
        stream=lines(Path(path))
        def stamp(r):
            return r.get("dispatched_monotonic_seconds",float("inf"))
        stream=sorted([r for r in stream if r.get("role")=="robot"],key=stamp)
        for i,row in enumerate(stream):
            inp=row["input"]
            if "裂纹" not in inp.get("authorized_task","") or "current_image_id" not in inp or "view_history" not in inp:
                continue
            out=row.get("output") or {}
            kind=(out.get("action") or {}).get("type")
            counts["all_controller_family"]+=1
            if not kind:
                counts["no_control_action"]+=1
                continue
            counts["action_replies"]+=1
            if kind not in ("move","approach") or out.get("records") or out.get("report"):
                continue
            counts["movement_without_new_record"]+=1
            if i==0 or not row["image_sha256"]:
                continue
            earlier=stream[i-1]
            prior=earlier.get("output") or {}
            prev=(prior.get("action") or {}).get("type")
            if (earlier.get("return_monotonic_seconds",float("inf"))>stamp(row)
                    or earlier["input"].get("authorized_task")!=inp["authorized_task"] or
                    "current_image_id" not in earlier["input"]):
                continue
            if earlier["image_sha256"][-1:]!=row["image_sha256"][-1:]:
                continue
            counts["same_current_photo"]+=1
            if earlier["image_sha256"]!=row["image_sha256"]:
                counts["different_history_attachments"]+=1
                continue
            counts["same_full_photo_sequence"]+=1
            predecessors[prev or "no-action"]+=1
            duration=row["return_monotonic_seconds"]-stamp(row)
            seconds[prev or "no-action"]+=duration
            if (inp.get("last_tool_feedback") or {}).get("ok") is False:
                counts["negative_tool_feedback"]+=1
                continue
            if prev!="record" or not prior.get("records"):
                continue
            counts["after_record"]+=1
            if (not prior.get("work") or not row["input"].get("scene_conditions",{}).get("state_version")):
                continue
            counts["needs_individual_witness"]+=1
    return dict(counts=dict(counts),predecessors=dict(predecessors),service_by_predecessor_s=dict(seconds),
                changed_without_witness=0,limitation="Only screens for the registered record-activation rule. "
                "Does not preclude other opportunities. No unobserved subsequent view used.")


def adjudicate(index,out):
    frozen=read(out/"locations.json")
    results=[]
    for data in read(out/"offers.json"):
        key=data["key"]
        location=frozen[key]
        v=data["entry"]
        regions=tuple(Region(tuple(r["box"]),r["description"]) for r in v.pop("regions"))
        proposal=SharedRead(regions=regions,**v)
        result=dict(key=key,status=proposal.reason,regions=len(regions),
                    offered=proposal.total_proposed,filtered=proposal.rejected,
                    possible=proposal.actionable(),can_close_row=False)
        results.append(result)
        if not proposal.actionable():
            continue
        path=Path(location["path"])
        if digest(path)!=index["manifest"][str(path)]:
            raise ValueError("Source changed between phases")
        reads,duplicates=first_reads(proposal,lines(path)[location["row"]+1:])
        spans=[]
        outcomes=[]
        for j,r in reads:
            spans.append((r["dispatched_monotonic_seconds"],r["return_monotonic_seconds"]))
            outcomes.append((r.get("output") or {}).get("outcome") or (r.get("error") or {}).get("code"))
        total=sum(b-a for a,b in union(spans))
        if len(spans)!=len(union(spans)) or any(a<proposal.available or b<a for a,b in spans):
            raise ValueError("Overlapping or invalid model clocks")
        result.update(matched=len(reads),repeated=duplicates,outcomes=outcomes,
              serial_judgment_s=total,multiple_positives=outcomes.count("positive")>=2,
              closeable_reads=all(x in ("negative","positive") for x in outcomes) and len(reads)>1)
        if len(reads)<2:
            continue
        episode=path.parents[2]
        clock=episode/"job_clock.json"
        audit=episode/"clean_coverage.json"
        # Only terminal Boolean flags are needed in this isolated audit.
        # Never export an expected ID or answer to the proposal stage.
        mission=read(episode/"result.json")
        if not clock.is_file():
            result["grade"]="missing-clock"
            continue
        control=read(clock)
        verdict=read(audit) if audit.is_file() else {}
        result["missing_coverage_file"]=not audit.is_file()
        result["scored_failure"]=not mission["execution_completed"] or not mission["score"]["correct"]
        result["prior_study"]=path.parts[2]
        t=control["elapsed_seconds"]
        if not t>0 or total>t+.02:
            result["grade"]="unusable-clock"
            continue
        complete=bool(not result["scored_failure"] and verdict.get("complete")
                      and verdict.get("report_correct") and t<=control["allowance_seconds"])
        if complete:
            result["roles"]=observed_roles(lines(path),episode)
        result.update(grade="strict-history" if complete else "failed-history",elapsed=t,
            zero_charge_ceiling=total/t,retain_fastest_charge=(total-min(b-a for a,b in spans))/t)
    write(out/"matches.json",results)
    return results

def route_boundary():
    p=Path("outputs/continuing/inspection-travel-dev01/calibration")
    stamps=lines(p/"equipment/calibration/mission_events.jsonl")
    travel=[x for x in stamps if x["event"]=="travel_end"]
    end=next(x for x in stamps if x["event"]=="task_finish")
    receipt=next(x for x in read(p/"summary.json")["cases"] if x["case"]=="equipment")
    if not travel or receipt["sends"] or receipt["route_ok"]!=end["returned"]:
        raise ValueError("Inconsistent earlier route availability")
    results=route_options(route=Route(return_allowed=bool(end["returned"])))
    return dict(previous_sends=0,reached=[x["stop"] for x in travel],segments_s=receipt["motion_s"],
        returned=end["returned"],reason=receipt["failure"]["code"] if receipt["failure"] else None,
        admitted_with_paper_example_other_costs={m:p["admitted"] for m,p in results.items()},
        scope="Tests return capability only. Not a new measured W/G/P timing comparison.")

def run(path,out):
    out.mkdir(exist_ok=False,parents=True)
    index=read(path)
    distribution=discover(index,out)
    rows=adjudicate(index,out)
    matched=[r for r in rows if r.get("matched",0)>1]
    good=[r for r in matched if r.get("grade")=="strict-history"]
    bound=sum(x["serial_judgment_s"] for x in good)/sum(x["elapsed"] for x in good) if good else None
    elapsed=sum(r["elapsed"] for r in good)
    totals=Counter()
    for result in good:
        totals.update(result["roles"]["blocking"])
    if any(r["missing_coverage_file"] and not r["scored_failure"] for r in matched):
        raise ValueError("No terminal score for purported successful episode")
    identities=read(out/"offers.json")
    unique=len({row["entry"]["source"] for row in identities if row["entry"]["reason"]=="partial-local-candidate"})
    report=dict(motion_audit=motion_only_calls(index),source_images=unique,missing_coverage_with_recorded_failure=sum(
        x["missing_coverage_file"] and x["scored_failure"] for x in matched),
        previous_studies={k:dict(Counter(row["grade"] for row in matched if row["prior_study"]==k))
                          for k in sorted({row["prior_study"] for row in matched})},
        blocking_ratio={k:t/elapsed for k,t in totals.items()} if elapsed else {},
        successful_elapsed=elapsed,successful_judgment_seconds=sum(r["serial_judgment_s"] for r in good),
        scope="Earlier max work. Supplied evidence only. Never equate partial coverage with row completion.",
        new_requests=0,index=digest(path),proposals=digest(out/"offers.json"),
        detections=len(rows),judgment_groups=distribution,reasons=dict(Counter(x["status"] for x in rows)),
        eligible=sum(x["possible"] for x in rows),matched=len(matched),eligible_regions=sum(x["regions"] for x in rows if x["possible"]),
        matching_reads=sum(x.get("matched",0) for x in rows),matched_read_groups=sum(x["closeable_reads"] for x in matched),
        at_least_two_positive=sum(x["multiple_positives"] for x in matched),
        later_outcomes=dict(Counter(y for x in matched for y in x["outcomes"])),
        history=dict(Counter(x["grade"] for x in matched)),full_row_claims=sum(x["can_close_row"] for x in rows),
        successful_history=dict(zero_cost_pooled=bound,zero_cost_ratio=stats(row["zero_charge_ceiling"] for row in good),
        at_least_twenty=sum(x["zero_charge_ceiling"]>=.2 for x in good),
        retain_fastest_ratio=stats(row["retain_fastest_charge"] for row in good)),
        route=route_boundary())
    write(out/"summary.json",report)
    print(report)
    return report

if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--index",type=Path,default=DEFAULT)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    run(args.index,args.out)
