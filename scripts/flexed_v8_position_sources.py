"""Post-execution evidence audit. Never imported by the scheduling policy."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
from scripts.flexed_v8_context_measure import save
from scripts.flexed_v8_position_clocks import HOME,REG
from scripts.flexed_v8_position_resume import collect
from scripts.flexed_v8_calibrated_follow import independent,overlaid
from scripts.flexed_v8_mixed_results import filled
from scripts.flexed_v8_choice_history import lines
from scripts.flexed_v8_body_history import BASE
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read

CASES=(60,66,*range(74,88))


def audit(n):
    root=BASE/("row-cross%02d"%n)/"flexed"
    raw=root/"private/robot"
    proof=read(root/"digests.json")
    def check(p):
        if digest(p)!=proof[str(p.relative_to(root))]:
            raise ValueError("Changed historical source")
    for source in (raw/"model_calls.jsonl",raw/"scheduler.jsonl",root/"grade.json",
                   root/"private/flight/flight.jsonl"):
        check(source)
    g=read(root/"grade.json")
    events=lines(raw/"scheduler.jsonl")
    jobs=lines(raw/"model_calls.jsonl")
    visits=lines(root/"private/flight/flight.jsonl")
    if any((r["model"],r["reasoning_effort"])!=("gpt-6.1-terra","medium") for r in jobs):
        raise ValueError("Mixed camera responses")
    row=dict(group=n,passed=g["strict"],capped=g["restricted_s"],duration=g["elapsed_s"],
             attempts=g["sends"],stage="",width=0,prefix="",ordered="",selected="",observed="",
             possible_camera="",actually_captured=False,service=None,setup=None,residual=None,
             max_gain=None,max_fraction=None,issued="",via="",advance_time=None,arrived=None)
    pending=[e for e in events if e.get("stage")=="pending" and e.get("at")=="S4"
             and "S4" in e["incumbent"]["group"]]
    if not pending:
        row.update(stage="no-last-window")
        return row
    q=pending[0]
    before=q["incumbent"]
    step=q["step"]
    if len({e["step"] for e in pending})!=1 or set(before["order"])!={"S1","S2","S3","S4"}:
        raise ValueError("Wrong intervention point")
    if set(before["order"])-set(before["visible"])!=set(before["group"]):
        row.update(stage="earlier-phase")
        return row
    job=jobs[step-1]
    fields=job["input"]["question_photos"]
    if len(job["image_sha256"])!=len(fields) or {v["view"] for v in fields}!=set(before["group"]):
        raise ValueError("Unverified evidence count")
    for v,sha in zip(fields,job["image_sha256"]):
        key=v["image_id"]
        pic=raw/(key+".jpg")
        meta=raw/(key+".json")
        check(pic)
        check(meta)
        m=read(meta)
        if (m["sha256"]!=sha or digest(pic)!=sha or m["key"]!=v["view"] or
                m["received"]>job["dispatched_monotonic_seconds"]):
            raise ValueError("Not actually photographed before dispatch")
    late=[e for e in events if e.get("call")==step and e["event"]=="receipt"]
    goes=[e for e in events if e.get("step")==step and e["event"]=="pair-follow"]
    launch=[e for e in events if e.get("step")==step and e["event"]=="advance"]
    hands=[e for e in events if e.get("step")==step and e["event"]=="advance-photo"]
    start=job["dispatched_monotonic_seconds"]
    up=job["connection_phase_seconds"].get("submitted")
    end=job.get("service_phase_seconds",{}).get("accepted")
    public=[e for e in visits if e["event"]=="move_end" and e["key"].startswith("S")
            and e["t"]<=start]
    deployed=next((e for e in events if e["event"]=="pair-delegation" and e["t"]<=start),None)
    if (not deployed or not deployed["accepted"] or not set(before["order"])<={e["key"] for e in public}
            or public[-1]["key"]!="S4"):
        raise ValueError("No authorized completed exposure sequence")
    signs="".join(("1" if before["visible"][k] else "0") if k in before["visible"] else "?"
                  for k in before["order"])
    row.update(width=len(fields),prefix=signs,ordered=" ".join(before["order"]),
               issued=" ".join(e["site"] for e in launch),selected=q["selected"],
               actually_captured=bool(hands),stage="waiting",service=end,setup=up,
               possible_camera=" ".join(before["group"]))
    if (up is None or end is None or len(late)!=1 or len(goes)!=1 or
            not set(before["group"])<=set(late[0]["accepted"])):
        row.update(stage="incomplete")
        return row
    if not (0.<=up<=end and start+up-.001<=q["t"]<=start+end+.001
            and abs(up-q["setup_s"])<.002):
        raise ValueError("Unknown time origin")
    if launch:
        first=launch[0]
        if not start+up<=first["t"]<=start+end:
            raise ValueError("Invalid departure")
        row["advance_time"]=first["t"]-start-up
    for v in visits:
        if v["t"]>start and v["event"]=="move_end":
            row.update(arrived=v["t"]-(start+up),via=v["key"])
            break
    bound=max(0.,end-up)
    row.update(observed=goes[0]["next"],residual=bound,max_gain=bound,
               max_fraction=bound/g["elapsed_s"])
    return row


def paired_cost(rows,clocks):
    """Same first target and subsequent actions, immediately after receipt.

    An optimistic opportunity given known timing, never a policy input.
    Extra or missing shutters, reorderings and recovery are not imputed.
    """
    by={(a["scene"],a["source"],a["target"]):a for a in clocks if a["kind"]=="move"}
    for observed in rows:
        n=observed["group"]
        if observed["stage"]!="waiting":
            continue
        old=read(BASE/("row-cross%02d"%n)/"registration.json")
        field=old["config"]["transfer"]["scene"]
        target=observed["observed"]
        for middle in ("S2","S3"):
            triple=[by.get((field,a,z)) for a,z in (("S4",target),("S4",middle),(middle,target))]
            item=dict(group=n,scene=field,next_after_return=target,alternative=middle,first=None,
                      remain=None,reference=None,residual=observed["residual"],savings=None,
                      actual_first=observed["issued"],status="unsupported")
            old,part,tail=triple
            if all(v and v["layouts"]>=4 for v in triple) and not part["indirect"]:
                a,b,c=[v["median_s"] for v in triple]
                item.update(reference=a,first=b,remain=c,savings=a-c-max(0.,b+.04-observed["residual"]),
                            status="conditional")
            yield item


def failed_routes():
    """Report whole failed trajectories. Never add their partial times to the panel."""
    plan=read(REG)
    for key,data in collect(plan,False)["rows"].items():
        if "failure" not in data:
            continue
        base=HOME/key
        item=read(base/"movement.json")
        ends=[q["key"] for q in lines(base/"private/robot/flight.jsonl") if q["event"]=="move_end"]
        if item["ok"] or item["calls"] or item["group"]!=key:
            raise ValueError("Unrecognized motion failure")
        yield dict(run=key,calls=item["calls"],completed_legs=len(ends),
                   last_move=ends[-1] if ends else "-",error=item["error"],
                   exit_bytes=data.get("exit_log",{}).get("after",0)-
                              data.get("exit_log",{}).get("before",0),
                   movement_sha=digest(base/"movement.json"))


def calibrations():
    plan=read(REG)
    result=collect(plan,False)
    local=defaultdict(lambda:dict(calls=0,intervals=[]))
    menu=[]
    for key,data in result["rows"].items():
        if "failure" in data:
            continue
        layout=data["source"]
        source=local[layout]
        source.update(scene=data["scene"])
        source["intervals"].extend(dict(r,circuit=1,kind="move") for r in data["legs"])
        ticks=lines(HOME/key/"private/robot/flight.jsonl")
        menu.append(dict(run=key,scene=data["scene"],time=data["total"],calls=data["calls"],
                    halted=sum(x["event"]=="native_stop" for x in ticks),
                    hovered=sum(x["event"]=="measured_hover" for x in ticks),
                    check_ms=sum(r["seconds"] for r in data["admission"].values())*1000,
                    **{n:r["open"] for n,r in data["admission"].items()}))
    additions=list(independent(local))
    previous=filled()[1]
    return menu,additions,overlaid(previous,additions,"backfill")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("prefix",type=Path)
    parser.add_argument("--calibrated",action="store_true")
    opt=parser.parse_args()
    opt.prefix.parent.mkdir(exist_ok=True,parents=True)
    archive=[audit(n) for n in CASES]
    panel=filled()[1]
    if opt.calibrated:
        statuses,extra,panel=calibrations()
        save(opt.prefix,"MAP",statuses)
        save(opt.prefix,"COST",extra)
        save(opt.prefix,"FAILURES",list(failed_routes()))
    prices=list(paired_cost(archive,panel))
    save(opt.prefix,"PAST",archive)
    save(opt.prefix,"BOUND",prices)
    print("past",Counter(v["stage"] for v in archive),"cover",Counter(v["status"] for v in prices))
    for v in prices:
        if v["group"] in (60,66,82,86) and v["savings"] is not None:
            print(v["group"],v["alternative"],round(v["savings"],3))
