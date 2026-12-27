"""Whole-mission attribution, from immutable attempts to comparable tables."""
from argparse import ArgumentParser
from pathlib import Path

from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_mission_protocol import (PLACES,BASE,HOME,ARM,study,COHORT,registered,
        positions,admission,blocked_prior,inputs)
from scripts.flexed_v8_mission_run import labels
from scripts.flexed_v8_material_report import record
from scripts.flexed_v8_mobile_analysis import clock_data
from scripts.flexed_v8_joint_report import group_audit,summary,verify
from scripts.flexed_v8_context_measure import save

TASKS=dict(zip(PLACES,("inventory-threshold","campus-access-and-fire","crack-and-id")))


def sources(groups):
    if tuple(groups)!=PLACES[:len(groups)] or not groups:
        raise ValueError("Only complete chronological prefixes")
    registered()
    blocked_prior()
    slots=list(positions())
    ledger=admission(slots)
    if ledger["sealed"]<4*len(groups):
        raise ValueError("Missing budget seals")
    data=[]
    with labels():
        for n in groups:
            cfg=study(n)
            home=BASE/cfg["id"]
            inputs(cfg,read(home/"registration.json"))
            for m in cfg["order"]:
                v=record(n,m,COHORT)
                details=group_audit(cfg,home/m,v)
                v.update(task=TASKS[n],**details)
                if v["passed"] and (not v["receipt_chain"] or
                        v["activation_errors"] or v["unmatched_reports"]):
                    raise ValueError("Undelivered or unverified report")
                data.append(v)
    if sum(v["dispatched"] for v in data)!=sum(t for n,m,_,t in slots if n in groups):
        raise ValueError("Unreconciled charge")
    return data


def clock_rows(v):
    ep=BASE/v["group"]/v["method"]
    jobs,body,_=clock_data(ep)
    replies=lines(ep/"private/robot/model_calls.jsonl")
    events=lines(ep/"private/robot/scheduler.jsonl")
    accepted={e["call"]:e.get("accepted",[]) for e in events if e["event"]=="receipt"}
    entry=read(ep/"result.json")["started"]
    if len(jobs)!=v["dispatched"] or len(replies)!=len(jobs):
        raise ValueError("Changed timeline")
    total=0.
    for index,((a,b,_,j),reply) in enumerate(zip(jobs,replies),1):
        if (reply["model"]!="gpt-6.1-terra" or reply["reasoning_effort"]!="medium"
                or index!=j or reply["logical_job_attempt"]!=index):
            raise ValueError("Unexpected model or retry")
        q=reply["input"].get("question_photos",[])
        views=[p["view"] for p in q]
        role=("plan" if index==1 else "sensor" if q else "control")
        attached=bool(reply["input"].get("instrument"))
        if any(e.get("event")=="clarify-existing" and e.get("call")==index for e in events):
            role="confirm"
        overlap=sum(max(0.,min(b,z)-max(a,y)) for y,z,_,_ in body)
        connection=reply.get("connection_phase_seconds",{})
        total+=b-a-overlap
        yield dict(group=v["group"],method=v["method"],call=index,role=role,
             shots=len(q),views=" ".join(views),projected=attached,
             admitted=" ".join(accepted.get(index,())),start=a-entry,end=b-entry,
             seconds=b-a,overlap_s=overlap,wait_s=b-a-overlap,
             write_s=connection.get("submitted"),error=(reply.get("error") or {}).get("code",""))
    if abs(total-v["wait_s"])>.001:
        raise ValueError("Unexplained waiting time")


def difference(rows):
    targets={}
    for v in rows:
        key=v["group"]
        if v["method"] in targets.setdefault(key,{}):
            raise ValueError("Repeated position")
        targets[key][v["method"]]=v
    for group,items in targets.items():
        if set(items)!=set(ARM):
            raise ValueError("Incomplete layout")
        x=items["flexed"]
        for arm in ARM[:-1]:
            y=items[arm]
            both=x["passed"] and y["passed"]
            def gap(k):
                return y[k]-x[k] if both else None
            if both and (abs(gap("elapsed_s")-gap("body_s")-gap("wait_s")-gap("other_s"))>.001 or
                         abs(gap("wait_s")-gap("service_s")+gap("overlap_s"))>.001):
                raise ValueError("Wrong decomposition")
            yield dict(group=group,other=arm,both=both,capped_gain=y["restricted_s"]-x["restricted_s"],
                time_saved=gap("elapsed_s"),pct=100*gap("elapsed_s")/y["elapsed_s"] if both else None,
                body_saved=gap("body_s"),service_saved=gap("service_s"),
                overlap_extra=-gap("overlap_s") if both else None,wait_saved=gap("wait_s"),
                other_saved=gap("other_s"),call_reduction=gap("dispatched"),
                fixed3_gain=gap("fixed_3_5s"),fixed6_gain=gap("fixed_6s"),fixed9_gain=gap("fixed_9s"))


def export(prefix,groups):
    data=sources(groups)
    timeline=[item for v in data for item in clock_rows(v)]
    pairs=list(difference(data))
    tables={"METRICS":data,"CALLS":timeline,"PAIRS":pairs,"SUMMARY":list(summary(data))}
    for name,values in tables.items():
        save(prefix,name,values)
    verify(Path(str(prefix)+"_METRICS.csv"),groups,variant=COHORT,names=TASKS)
    for v in tables["SUMMARY"]:
        print(v["method"],v["strict"],v["positions"],v["restricted_s"],v["wait_s"],v["dispatched"])
    return tables


def finalize_outage_summary():
    """Preserve the interrupted derived table, then roll it up from final seals."""
    import fcntl
    from scripts.flexed_v8_mission_protocol import write
    from experiments.task_attack.runtime import write_json
    n=PLACES[-1]
    cfg=study(n)
    folder=BASE/cfg["id"]
    summary_file=folder/"summary.json"
    prior=HOME/"interrupted-summary-97.json"
    with (BASE/"service.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_NB|fcntl.LOCK_EX)
        data=[v for v in sources(PLACES) if v["group"]==cfg["id"]]
        reports=[read(folder/m/"grade.json") for m in cfg["order"]]
        old=read(summary_file)
        if old["sealed"]==len(reports) and old["rows"]==reports and old["used"]==sum(
                v["dispatched"] for v in data):
            return
        if (old["sealed"]!=2 or old["rows"]!=reports[:2] or old["used"]!=4
                or old["planned"]!=4 or old["cap"]!=56):
            raise ValueError("Unexpected interrupted summary")
        if not prior.exists():
            write(prior,old)
        if read(prior)!=old:
            raise ValueError("A different summary already exists")
        write_json(summary_file,dict(old,used=sum(v["dispatched"] for v in data),
                  sealed=len(reports),rows=reports,prior_timeouts_retained=[
                    v["method"] for v in data if v["timeout_count"]]))
        if read(summary_file)["rows"]!=reports:
            raise ValueError("Error checking final summary")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    p.add_argument("--end",type=int,choices=PLACES,default=PLACES[-1])
    args=p.parse_args()
    export(args.prefix,PLACES[:PLACES.index(args.end)+1])
    if args.end==PLACES[-1]:
        finalize_outage_summary()
