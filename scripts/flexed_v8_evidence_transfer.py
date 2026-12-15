"""No requests. Project the language outputs onto matching old, actual observations.

Only exact public instruction matches. Nothing learned from the judge or the
future trajectory is fed to progress(). We have no closed roster certificate
in this archive. Exposed subjects are *not* the original task scope.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
import json
import re

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from research.flexed_v8.requirements import Goal,valid
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_language import ROOT,HISTORY,SLOTS,BASE


OUT=BASE/"cross-evidence-01"


def proposals():
    out={}
    reg=read(ROOT/"registration.json")
    for slot in SLOTS:
        f=ROOT/slot
        if not (f/"digests.json").exists():
            continue
        if any(digest(f/k)!=v for k,v in read(f/"digests.json").items()):
            raise ValueError("Changed language batch")
        r,=lines(f/"model_calls.jsonl")
        original=reg["inputs"][slot]
        if (r.get("input")!=original["payload"] or r["image_sha256"]
                or r["instructions_sha256"]!=original["prompt"]
                or r["model"]!="gpt-6.1-terra" or r["reasoning_effort"]!="medium"):
            raise ValueError("Changed text request")
        items=r["input"]["tasks"]
        draft=r.get("output") or {}
        jobs=draft.get("jobs") if isinstance(draft,dict) else None
        if (not isinstance(jobs,list) or len(jobs)!=len(items) or set(draft)!={"jobs"}
                or any(not isinstance(j,dict) or j.get("key")!=t["key"] for j,t in zip(jobs,items))):
            continue
        for job,task in zip(jobs,items):
            text=task["instruction"]
            if text in out:
                raise ValueError("Repeated request")
            try:
                goal=Goal.parse({k:v for k,v in job.items() if k!="key"},text)
            except ValueError:
                goal=None
            out[text]=goal
    return out


def binding(folder,request):
    data=request["input"]
    names=shown_ids(data)
    if (not data.get("current_image_id") or len(names)!=len(set(names))
            or any(not isinstance(name,str) or not re.fullmatch("[a-zA-Z0-9_-]+",name)
                   or not (folder/(name+".jpg")).is_file() for name in names)
            or [digest(folder/(name+".jpg")) for name in names]!=request["image_sha256"]):
        return set()
    return set(names)


def project(goal,receipts):
    """No offline scope. Only an admitted observation can add an object."""
    roster=[]
    observed=[]
    seen=set()
    groups=defaultdict(set)
    work=Counter()
    points=[]
    for index,rows in receipts:
        before=goal.progress(roster,observed)
        for name,field,value,pic in rows:
            if field not in goal.sensed or not valid(field,value):
                continue
            if name not in roster:
                roster.append(name)
            groups[pic].add(name)
            key=(name,field,value,pic)
            if key in seen:
                work["repeated_same_reply_fact_and_frame"]+=1
                continue
            seen.add(key)
            observed.append(key)
        now=goal.progress(roster,observed)
        if now.settled and not goal.target:
            raise ValueError("Artificially closed coverage")
        cleared=(set(before.pending)-set(now.pending))&(set(now.selected)|set(now.rejected))
        work["resolved_later"]+=len(cleared)
        points.append(dict(index=index,subjects=len(roster),accepted=len(observed),
                           positive=len(now.selected),negative=len(now.rejected),
                           pending=len(now.pending),conflicts=len(now.conflicts),closed=now.known_scope))
    end=goal.progress(roster,observed)
    work.update(bound_facts=len(observed),subjects=len(roster),selected=len(end.selected),
                excluded=len(end.rejected),unresolved=len(end.pending),
                conflicts=len(end.conflicts),complete=int(end.settled),
                shared_sources=sum(len(ids)>1 for ids in groups.values()),
                sources=len(groups))
    return dict(counts=dict(work),points=points,observed=observed)


def archive(folder,goal,task,calls):
    seen=Counter()
    receipts=[]
    steps=lines(folder/"decisions.jsonl")
    for n,r in enumerate(calls):
        data=r.get("input",{})
        out=r.get("output")
        if not data.get("current_image_id") or not isinstance(out,dict):
            continue
        seen["turns"]+=1
        if data.get("authorized_task")!=task:
            continue
        provided=binding(folder,r)
        if not provided:
            continue
        seen["files_verified"]+=1
        matches=[d for d in steps if d.get("image_id")==data["current_image_id"]
                 and d.get("decision")==out and not d.get("late_not_executed")]
        if len(matches)!=1:
            continue
        seen["applied"]+=1
        rows=[]
        for block in [out]+([out.get("report")] if (out.get("action") or {}).get("type")=="submit" else []):
            if not isinstance(block,dict) or not isinstance(block.get("records"),list):
                continue
            for item in block["records"]:
                if not isinstance(item,dict):
                    continue
                val=item.get("facts")
                name=item.get("object_id")
                pic=item.get("evidence_image_id")
                if (not isinstance(val,dict) or not isinstance(name,str) or not name.strip()
                        or not isinstance(pic,str) or pic not in provided):
                    seen["unbound_rows"]+=1
                    continue
                rows.extend((name,k,v,pic) for k,v in val.items())
        receipts.append((n+1,rows))
    result=project(goal,receipts)
    result["counts"].update(seen)
    return result


def check_prior(result,path):
    """Only *after* projection. Independent historical reviewer, no rescoring.

    Earlier coverage audited just its specified fields. Count coincidences,
    not relabeled success or a new visual quality guarantee.
    """
    if not path.exists():
        return None
    old=read(path)
    support=old.get("supported_by_frame",{})
    counted=set()
    for obj,k,v,pic in result["observed"]:
        if pic in support.get(obj,{}).get(k,[]):
            counted.add((obj,k,pic))
    shared=defaultdict(set)
    for obj,k,pic in counted:
        shared[pic].add(obj)
    return dict(report_correct=old.get("report_correct") is True,
                recorded_coverage=old.get("complete") is True,
                verified_subject_field_frame=len(counted),
                shared_sources=sum(len(ids)>1 for ids in shared.values()))


def run():
    approved={r["source"]:r for r in read(HISTORY/"inventory.json")["rows"]}
    plans=proposals()
    data=[]
    for kind in ("continuing","natural-pilot","existing-gpt-pilot","revision-study","flexed-v6"):
        for log in sorted((Path("outputs")/kind).rglob("model_calls.jsonl")):
            if "robot" not in log.parts:
                continue
            manifest=log.parents[2]/"manifest.json"
            if not manifest.is_file() or read(manifest).get("study_stage")!="development":
                continue
            h=digest(log)
            if h not in approved:
                continue
            old=approved.pop(h)
            calls=lines(log)
            task=calls[0]["input"]["authorized_task"]
            text=task.partition(" 报告中以 object_id")[0]
            row=dict(source=h,family=old["family"])
            if text not in plans:
                row.update(status="different-instruction")
            elif plans[text] is None:
                row.update(status="unsupported")
            else:
                result=archive(log.parent,plans[text],task,calls)
                review=check_prior(result,log.parents[2]/"clean_coverage.json")
                row.update(status="projected",review=review,counts=result["counts"],trace=result["points"])
            data.append(row)
    if approved:
        raise ValueError("Missing registered historical source")
    return data


def rebind_name(goal,template,current):
    """Controlled test of a changed ID only. Never supplies an online instruction."""
    if (not goal or not goal.target or goal.orders or goal.rank or template.count(goal.target)!=1
            or not isinstance(current,str)):
        raise ValueError("An isolated target replacement is required")
    left,_,right=template.partition(goal.target)
    if not left or not right or not current.startswith(left) or not current.endswith(right):
        raise ValueError("Task wording changed")
    token=current[len(left):-len(right)]
    if not token or left+token+right!=current:
        raise ValueError("Ambiguous reference")
    return Goal.parse(dict(target=token,orders={},fields=list(goal.fields),rank=None,
                           tests=[list(v) for v in goal.tests]),current)


def view_state(goal,rows,roster=(),*,covered=False):
    """Derive outstanding evidence without making an open inventory exhaustive."""
    present=tuple(roster) if roster else tuple(sorted({v[0] for v in rows}))
    if covered and (not roster or set(roster)!={v[0] for v in rows}):
        raise ValueError("Coverage needs a witnessed inventory")
    g=goal.progress(present,rows,closed=covered)
    return dict(positive=list(g.selected),excluded=list(g.rejected),waiting=list(g.pending),
                missing={n:list(fields) for n,fields in g.needs},settled=g.settled)


def verify_boolean_projection(goal,spec,rows,result):
    """Post hoc oracle for missing fields. Enumerate, never impute a reading."""
    from itertools import product
    from experiments.task_attack.evaluate import _selected
    if (set(goal.fields)!=set(spec["required"]) or goal.target!=spec.get("target")
            or not set(goal.fields)<={"blocked","extinguisher_present"}):
        raise ValueError("Not the registered Boolean task")
    represented={n for name in ("positive","excluded","waiting") for n in result[name]}
    scope={goal.target} if goal.target else {r[0] for r in rows}|represented
    if goal.target and represented!=scope:
        raise ValueError("Out-of-scope target result")
    for name in scope:
        seen={}
        for n,k,v,pic in rows:
            if n!=name or k not in spec["required"]:
                continue
            if type(v) is not bool or not pic or k in seen and seen[k]!=v:
                raise ValueError("Ambiguous support")
            seen[k]=v
        missing=sorted(set(spec["required"])-set(seen))
        possible=[_selected(dict(seen,**dict(zip(missing,values))),name,spec)
                  for values in product((False,True),repeat=len(missing))]
        label="excluded" if not any(possible) else ("waiting" if missing else "positive")
        if [k for k in ("positive","excluded","waiting") if name in result[k]]!=[label]:
            raise ValueError("Missing value was used as a fact")
    if result["settled"] and (not scope or result["waiting"]):
        raise ValueError("Cannot certify incomplete observations")


def hide_one_source(goals,rows):
    """Hold the witnessed identities fixed. Remove all claims from one photo.

    The roster remains open, even when a picture was the only supporting
    source for a subject. Measure logical dependence, never travel saved.
    """
    from scripts.flexed_v8_language import example
    roster=sorted({r[0] for r in rows})
    results=[]
    for key in ("fire_and_access","fire_safety"):
        goal=goals[key]
        original=view_state(goal,rows,roster)
        for pic in sorted({r[3] for r in rows}):
            keep=[r for r in rows if r[3]!=pic]
            partial=view_state(goal,keep,roster)
            verify_boolean_projection(goal,example(key,0)[2],keep,partial)
            if (partial["settled"] or not set(partial["positive"])<=set(original["positive"])
                    or not set(partial["excluded"])<=set(original["excluded"])):
                raise ValueError("Removing evidence produced a new finding")
            lost=sorted(set(partial["waiting"])-set(original["waiting"]))
            results.append(dict(task=key,hidden=pic,reopened=lost,
                                subjects=sorted({r[0] for r in rows if r[3]==pic})))
    return results


def campus_geometry():
    """Postflight only. Masks and hidden scene labels never enter the projection."""
    from research.flexed_v8.inspection_referee import visibility
    from research.flexed_v8.mobile_referee import geometry
    from scripts.continuing_crossworld_views import copied_renderer
    from scripts.continuing_sensor_visibility import bodies,camera
    cal=BASE/"row-cross-cal02"
    world=cal/"simulation"
    robot=world/"private/robot"
    run=read(world/"probe.json")
    frames=read(cal/"gates-01.json")
    if (not run["complete"] or run["sends"] or len(frames)!=8
            or geometry(world,robot,transfer=dict(scene="campus"))!=frames
            or geometry(world,robot,transfer=dict(scene="campus",mode="survey"))!=read(cal/"survey-gates-01.json")):
        raise ValueError("Changed calibration evidence")
    devices=read(world/"private/truth.json")["devices"]
    accepted=[]
    with copied_renderer(world) as (w,r):
        registry=bodies(w,r)
        for pic,frame in frames.items():
            meta=read(robot/(pic+".json"))
            k=meta["key"]
            if not frame["valid"] or k!=frame["site"]:
                raise ValueError("Invalid calibration photo")
            _,mask=camera(r,meta)
            def supports(role):
                return visibility(registry,mask,role+k[1:],devices[int(k[1:])-1],
                                  "campus",survey=role=="S")[0]
            accepted.append(dict(station=k,source=frame["sha256"],identity_and_access=supports("S"),
                                 mount=supports("D")))
    return accepted


def transfer_campus(*,attachments=None):
    """New instructions applied only to admissible earlier readings. No service."""
    from scripts.flexed_v8_cross import first_readings
    from scripts.flexed_v8_language import example
    families=("fire_and_access","fire_safety","locate_extinguisher")
    tasks=proposals()
    text={k:example(k,0)[0] for k in families}
    goals={k:tasks[v] for k,v in text.items()}
    # Record observations first. No correctness bit or mask determines membership.
    records=[]
    for i in (14,17):
        root=BASE/("row-cross%d"%i)
        cfg=read(root/"registration.json")["config"]
        names=cfg["transfer"]["public_names"]
        for method in cfg["order"]:
            sites=first_readings(root,method,cfg,names,"blocked")
            rows=[(r["name"],"blocked",r["measurement"],r["fingerprint"]) for r in sites.values()]
            complete=(len(rows)==len(names) and set(names)=={r[0] for r in rows}
                      and set(sites)=={"S%d"%(j+1) for j in range(len(names))})
            if len({r[0] for r in rows})!=len(rows):
                raise ValueError("Ambiguous physical identity")
            status={k:view_state(goals[k],rows,names,covered=complete) for k in families}
            records.append(dict(group=root.name,method=method,covered=complete,rows=rows,results=status))
    approved={v["source"]:v for v in read(OUT/"trace.json") if v["family"] in (*families,"clear_exit")}
    older=[]
    reviews=[]
    for kind in ("continuing","natural-pilot","existing-gpt-pilot","revision-study","flexed-v6"):
        for path in sorted((Path("outputs")/kind).rglob("model_calls.jsonl")):
            meta=path.parents[2]/"manifest.json"
            if "robot" not in path.parts or not meta.is_file() or read(meta).get("study_stage")!="development":
                continue
            h=digest(path)
            if h not in approved:
                continue
            prior=approved.pop(h)
            calls=lines(path)
            task=calls[0]["input"]["authorized_task"]
            plain=task.partition(" 报告中以 object_id")[0]
            family=prior["family"]
            renamed=family=="locate_extinguisher"
            if (plain!=example(family,0)[0] and not renamed or
                    any(c["reasoning_effort"]!="max" or c["model"]!="gpt-6.1-terra" for c in calls)):
                raise ValueError("Wrong historical scope")
            rule=rebind_name(goals[family],text[family],plain) if renamed else tasks[plain]
            trace=archive(path.parent,rule,task,calls)
            # Never stitch different trials, even for the same public identifier.
            rows=[(n,f,v,digest(path.parent/(pic+".jpg"))) for n,f,v,pic in trace["observed"]]
            if attachments is not None:
                for row,original in zip(rows,trace["observed"]):
                    attachments[h,row[3]]=path.parent/(original[3]+".jpg")
            samples={}
            for key in ("fire_and_access","fire_safety"):
                samples[key]=view_state(goals[key],rows)
            if renamed:
                samples[family]=view_state(rule,rows)
            older.append(dict(log=h,source=family,renamed=renamed,subject=rule.target,
                              rows=rows,results=samples))
            reviews.append((prior,trace,path.parents[2]/"clean_coverage.json"))
    if approved or len(older)!=16:
        raise ValueError("Historical study incomplete")
    # Independent checks follow all projections. No result selects a new action.
    for entry in records+older:
        entry["removals"]=hide_one_source(goals,entry["rows"])
        for key,result in entry["results"].items():
            rule=goals[key]
            spec=example(key,0)[2]
            if key=="locate_extinguisher" and entry.get("renamed"):
                rule=rebind_name(rule,text[key],text[key].replace(rule.target,entry["subject"]))
                spec=dict(spec,target=entry["subject"])
            verify_boolean_projection(rule,spec,entry["rows"],result)
    for entry,(old,trace,audit_path) in zip(older,reviews):
        verified=check_prior(trace,audit_path)
        if (not verified or verified["verified_subject_field_frame"]!=len(trace["observed"])
                or not entry["renamed"] and (verified!=old["review"] or trace["points"]!=old["trace"])):
            raise ValueError("Reported source not supported by original review")
        entry["old_verification"]=verified
    return dict(sends=0,medium=records,old_max=older,
                scope="Observation and condition transfer only. The historical camera contracts differ. "
                      "No new permission, photo, measured time saving or mission score.")


def aggregate(data):
    included=[r for r in data if r["status"]=="projected"]
    review=[r["review"] for r in included if r["review"]]
    def total(rows):
        c=Counter()
        for r in rows:
            c.update(r)
        return dict(c)
    return dict(status=dict(Counter(r["status"] for r in data)),
                families=len({r["family"] for r in included}),counts=total(r["counts"] for r in included),
                with_facts=sum(bool(r["counts"]["bound_facts"]) for r in included),
                with_shared=sum(bool(r["counts"]["shared_sources"]) for r in included),
                with_later=sum(bool(r["counts"].get("resolved_later")) for r in included),
                with_disagreement=sum(bool(r["counts"]["conflicts"]) for r in included),
                reviewed=len(review),old_audit=total(review))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("mode",choices=("run","verify","campus"))
    ap.add_argument("--out",type=Path)
    ap.add_argument("--camera",action="store_true",help="After projections, recheck the local simulator calibration")
    args=ap.parse_args()
    if args.mode=="campus":
        if not args.out:
            ap.error("Provide an unused local analysis path")
        data=transfer_campus()
        if args.camera:
            data["calibration"]=campus_geometry()
        write(args.out,data)
        print("Prior observations only",len(data["medium"]),len(data["old_max"]))
        raise SystemExit(0)
    if args.out or args.camera:
        ap.error("Only campus analysis uses a new output path or calibration")
    rows=run()
    summary=aggregate(rows)
    if args.mode=="run":
        OUT.mkdir()
        write(OUT/"trace.json",rows)
        write(OUT/"summary.json",summary)
    elif read(OUT/"trace.json")!=rows or read(OUT/"summary.json")!=summary:
        raise ValueError("Changed evidence")
    print(json.dumps(summary,indent=2))
