"""Independent grade after simulation; never import the grade in the controller."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
import json

from experiments.flexible_execution.public_audit import _grade_segmentation
from experiments.task_attack.runtime import write_json
from research.flexed_v8.schedule import metrics
from research.flexed_v8.field_changes import LostTask
from research.flexed_v8.referee import read,lines,where
from scripts.flexed_v8_revisit_loop import (Body,Sensor,ARMS,EVENTS,TASKS,BASE,template,prior,
                                      operate,digest)
from scripts.flexed_v8_revisit_render import house,dispatch
from scripts.flexed_v8_width_control import engine
from scripts.flexed_v8_context_measure import save


def source_grade(episode,body,ref,token,field):
    root=episode/"private/robot"
    meta=read(root/(token+".json"))
    stamp=meta["ros_stamp"]
    name,category,pose=field
    sig=digest(root/(token+".jpg"))
    if not (meta["sha256"]==body.frames[stamp][1]==sig and where(meta,body.origin)==pose):
        raise ValueError("Invalid physical source")
    if body.live:
        folder=episode/"scoring"
        prefix=token
    else:
        original=body.raw[pose]
        if digest(original)!=sig:
            raise ValueError("Different simulated image")
        folder=original.parents[2]/"scoring"
        prefix=original.stem
    key=prefix+"_"+category
    mask=read(folder/(key+".json"))
    if mask["minimum_instance_pixels"]!=36:
        raise ValueError("Different visibility criterion")
    return (_grade_segmentation(folder,key)=="positive"),stamp


def grade(episode,body,sensor,report,case):
    ref=case["referee"]
    if body.live:
        cam=body.live
        native_frames=cam.camera_events
        cam.camera_events={x:native_frames[y] for x,y in body.original_times.items()}
        try:
            cam.archive_scoring(episode,{key:tag for key,tag,_ in ref["fields"]})
        finally:
            cam.camera_events=native_frames
        write_json(episode/"real-exposures.json",body.original_times)
    root=episode/"private/robot"
    expected={x[0]:x for x in ref["fields"]}
    pending=set(expected)
    problems=[]
    settled=[]
    submitted=set()
    if report.get("outcome")!="accepted":
        problems.append("incomplete")
    if body.epoch!="public-static-room":
        problems.append("epoch")
    if where(body.snapshot(),body.origin)!=ref["finish"]:
        problems.append("orientation")
    if sensor.calls>6 or body.now-body.start>300:
        problems.append("resources")
    for row in report.get("records",()):
        name=row["object_id"]
        if name not in pending:
            problems.append("duplicate")
            continue
        pending.remove(name)
        pic=row["evidence_image_id"]
        submitted.add(pic)
        actual,when=source_grade(episode,body,ref,pic,expected[name])
        returned=[c for c in sensor.checked if row in c["read"] and pic in c["shown"] and
                  body.frames[when][3]<=c["start"]<c["end"]<=body.now]
        if not returned:
            problems.append("unissued")
        if actual is not row["facts"]["visible"]:
            problems.append("wrong-"+expected[name][1])
        if name in body.valid_from:
            if body.frames[when][2]<=body.valid_from[name]:
                problems.append("obsolete")
            else:
                settled.append((name,when))
    if pending:
        problems.append("missing")
    if len(submitted)!=len(report.get("records",())):
        problems.append("unbound")
    if body.cut is not None and body.cut<=body.now and body.notice!="reset" and not settled:
        problems.append("change-unresolved")
    usage=metrics(body.spans)
    duration=body.now-body.start
    if abs(duration-usage["wait_s"]-usage["physical_s"])>sum(body.elapsed_checks)+.0001:
        raise ValueError("Unaccounted time")
    log=lines(root/"flex.jsonl")
    price=[v for v in log if v["event"]=="refresh-price"]
    if len(price)>1 and not getattr(body,"continuous_camera",False):
        raise ValueError("Duplicated pricing")
    early=0
    for name,when in settled:
        if any(t+sensor.write_elapsed()<=body.frames[when][2]<=when<end
               for t,end in sensor.sets.values()):
            early+=1
    if early and (sensor.phase=="no-window" or body.notice=="unchanged"):
        raise ValueError("Impossible overlap")
    if (body.notice=="reset" and (not problems or any(k in ("move","photo") and t>=body.cut
                                                      for t,v,k,q in body.spans))):
        raise ValueError("Movement or submission after reset")
    return dict(strict=not problems,errors=" ".join(sorted(set(problems))),elapsed=duration,
             capped=duration if not problems else 300.,engine_accept=report.get("outcome")=="accepted",
             **usage,pictures=len(body.frames),revalidated=len(settled),early_cited=early,
             early_strict=early if not problems else 0,repairs=len(settled),decision_ms=sum(body.elapsed_checks)*1000,
             selected=price[0]["selected"] if price else "",why=price[0]["why"] if price else "",
             stale=sum(v=="obsolete" for v in problems),observed_change=bool(body.valid_from))


def trial(root,job,interp,sim=None,*,fault=None,slots=6):
    i,name,event,phase,arm=job
    cfg,case,b=template(i,name)
    out=root/("-".join(map(str,job)))
    folder=out/"private/robot"
    folder.mkdir(parents=True,exist_ok=False)
    body=Body(b,event,sim)
    sensor=Sensor(b,folder,body,arm,phase)
    sensor.fault=fault
    sensor.request_budget.limit=slots
    start=process_time()
    try:
        result=operate(body,sensor,b.task,folder,arm,cfg["policy"],prior(),interp,b.lead)
    except LostTask:
        result=dict(outcome="incomplete",records=[],summary="scope ended")
    diagnostic=(process_time()-start)*1000
    body.pulse()
    # Keep the reserved service interval on a reset, even if the
    # observer already knows that the result cannot be adopted.
    body.now=max([body.now]+[b for a,b in sensor.sets.values()])
    write_json(folder/"delivered.json",result)
    write_json(folder/"clock.json",dict(spans=body.spans,notice=body.cut,observed=body.revision_observed,
                                       until=body.now,updates=body.valid_from,events=sensor.checked,
                                       writes=sensor.writes,omissions=sensor.removed))
    row=grade(out,body,sensor,result,case)
    row.update(block=i,form=name,house=case["house"],event=event,phase=phase,method=arm,
               live_render=bool(sim),cpu_ms=diagnostic,actual_requests=0)
    if fault or arm in ("pose","poll"):
        first=next((n for n,(start,end) in enumerate(sensor.sets.values())
                    if body.cut is not None and start<=body.cut<=end),None)
        row.update(fault=fault,target_omissions=len(sensor.removed),slots=slots,effective=body.cut,
                   written=sensor.writes[first] if first is not None else None,
                   observed=body.revision_observed,checkpoints=" ".join(body.views))
    write_json(out/"grade.json",row)
    return row


def program(render):
    if render:
        for n,k,pair in ((1,"three-views",("common","experience")),
                         (5,"end-right",("experience","common"))):
            for arm in pair:
                yield n,k,"side","steady",arm
    else:
        for i,(n,k) in enumerate(TASKS):
            for phase in ("steady","no-window"):
                for j,event in enumerate(EVENTS):
                    if phase=="no-window" and event not in ("side","terminal"):
                        continue
                    for l in range(len(ARMS)):
                        arm=ARMS[(l+i+j)%len(ARMS)]
                        if phase=="no-window" and arm not in ("experience","eager"):
                            continue
                        yield n,k,event,phase,arm


def collect(path,render):
    rows=lines(path/"results.jsonl")
    done=[(v["block"],v["form"],v["event"],v["phase"],v["method"]) for v in rows]
    expected=list(program(render))
    if done!=expected[:len(done)]:
        raise ValueError("Unrecognized checkpoint")
    interp=None if render else engine()
    try:
        with (path/"results.jsonl").open("a") as f:
            for job in expected[len(done):]:
                folder=path/("-".join(map(str,job)))
                if folder.exists():
                    if not (folder/"grade.json").is_file():
                        raise ValueError("Interrupted case retained. Do not overwrite.")
                    row=read(folder/"grade.json")
                else:
                    sim=None
                    try:
                        if render:
                            cfg,case,b=template(*job[:2])
                            sim,sig=house(case["house"])
                            if sig!=read(BASE/cfg["id"]/case["id"]/"original/result.json")["world"]:
                                raise ValueError("World mismatch")
                        row=trial(path,job,interp,sim)
                    finally:
                        if sim:
                            sim.stop()
                print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=f,flush=True)
                if render:
                    print(job,row["strict"],row["elapsed"],row["errors"],flush=True)
    finally:
        if interp:
            interp.close()
    rows=lines(path/"results.jsonl")
    save(path/"study","RESULTS",rows)
    print(len(rows),"strict",sum(v["strict"] for v in rows),"stale",sum(v["stale"] for v in rows),flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("path",type=Path)
    parser.add_argument("--render",action="store_true")
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--resume",action="store_true")
    options=parser.parse_args()
    if not options.worker:
        options.path.mkdir(parents=True,exist_ok=options.resume)
    if options.render and not options.worker:
        dispatch("scripts.flexed_v8_revisit_missions",options.path,"--render")
    else:
        collect(options.path,options.render)
