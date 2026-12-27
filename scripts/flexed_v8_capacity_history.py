"""What could be known before dispatch of a second batch? Read sealed records only."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.mobile import proposal
from scripts.flexed_v8_mixed_history import ROOT,read,lines,robot,sealed,digest,save

LOCK="fd9fe26c23d84034c040eacb0eafbdbc4b3189d49be7225a28a88e4edb5b1f75"
NAMES=("original","srdrone","typefly","flexed")
SIX=tuple("S%d"%i for i in range(1,7))


def view(ep,call):
    data=call["input"]
    ids=shown_ids(data)
    if len(ids)!=len(call["image_sha256"]) or len(set(ids))!=len(ids):
        raise ValueError("Camera association")
    valid={}
    for key,h in zip(ids,call["image_sha256"]):
        frame=read(robot(ep,key+".json"))
        if (frame["sha256"]!=h or digest(robot(ep,key+".jpg"))!=h or
                frame["received"]>call["dispatched_monotonic_seconds"]):
            raise ValueError("Unbound attachment")
        valid[key]=frame["key"]
    return valid


def issue(ep,call):
    photos=view(ep,call)
    if len(photos)!=4 or list(photos.values())[0]!="H":
        raise ValueError("Different transport")
    group=call["input"]["pending_surveys"]
    keys=tuple(q["station"] for q in group)
    if (tuple(photos.values())[1:]!=keys or any(
            q["field"]!="cracked" or photos.get(q["image_id"])!=q["station"] for q in group)):
        raise ValueError("Other camera question")
    return keys


def physical(events):
    stack=None
    for v in events:
        if v["event"] not in ("move_start","move_end","camera_start","camera_end"):
            continue
        item,part=v["event"].split("_")
        if part=="start":
            if stack:
                raise ValueError("Incompatible actuators")
            stack=(item,v["key"],v["t"])
        else:
            if not stack or stack[:2]!=(item,v["key"]) or v["t"]<=stack[2]:
                raise ValueError("Incomplete action clock")
            yield (*stack,v["t"])
            stack=None
    if stack:
        raise ValueError("Unfinished physical action")


def opening(n,arm):
    directory=ROOT/("row-dev%02d"%n)
    ep=directory/arm
    reg=directory/"registration.json"
    config=read(reg)["config"]
    calls=lines(robot(ep,"model_calls.jsonl"))
    grade=read(sealed(ep,"grade.json"))
    meta=read(sealed(ep,"start.json"))
    first=calls[0]
    if (meta["registration"]!=digest(reg) or config["count"]!=6 or grade["sends"]!=len(calls)
            or first["input"]["authorized_task"]!=config["instruction"] or len(first["image_sha256"])!=1
            or any(c["model"]!="gpt-6.1-terra" or c["reasoning_effort"]!="medium" for c in calls)):
        raise ValueError("Different initial task")
    content=first.get("output") or {}
    if not first.get("error") and list(view(ep,first).values())!=["H"]:
        raise ValueError("Opening under another view")
    work=content.get("work",{})
    route=proposal(work,SIX)
    order=(len(route)==len(SIX) and content.get("action")==dict(type="move",goal=route[0]))
    explicit=[c for c in calls if c["input"].get("question_photos")]
    packet=max([len(c["input"]["question_photos"]) for c in explicit] or [0])
    result=dict(task=n,arm=arm,strict=grade["strict"],cap=config["deadline"],
                capped=grade["restricted_s"],wall=grade["elapsed_s"],wait=grade["wait_s"],
                issued=len(calls),initial=not bool(first.get("error")),failed=sum(bool(c.get("error")) for c in calls),
                questions=len(explicit),max_questions=packet,full_sweep=order,
                local=work.get("on_record")=="local_detail",close=work.get("on_finish")=="return_verified",
                defer=work.get("on_owed")=="on_return",reorder=work.get("on_order")=="any_released",
                released_pair=work.get("on_pair")=="released_pair")
    return result,ep,calls


def stages(n,ep,calls,elapsed):
    first,second=calls[1:3]
    groups=[issue(ep,z) for z in (first,second)]
    if groups[0]+groups[1]!=SIX or not all(len(g)==3 for g in groups):
        raise ValueError("Unobserved transfer")
    timeline=lines(robot(ep,"scheduler.jsonl"))
    def event(key,j):
        v,=[x for x in timeline if x["event"]==key and x.get("call")==j]
        return v
    receipt=event("receipt",2)
    t=second["dispatched_monotonic_seconds"]
    end=second["return_monotonic_seconds"]
    if (not first["return_monotonic_seconds"]<=receipt["t"]<=t<end or receipt["conflict"]
            or receipt["violations"] or set(receipt["accepted"])!=set(groups[0])):
        raise ValueError("No authorized first receipt")
    due=sorted(x for x in receipt["remaining"] if x.startswith("D"))
    records=second["input"]["records"]
    if (len(records)!=3 or {r["object_id"] for r in records}!=set(groups[0]) or
            sorted("D"+r["object_id"][1:] for r in records if r["facts"]["cracked"] is True)!=due or
            any(r["evidence_image_id"] not in receipt["source_ids"] for r in records)):
        raise ValueError("Later arrivals mixed with known work")
    update=event("work-update",2)
    log=lines(sealed(ep,"private/flight/flight.jsonl"))
    moves=list(physical(log))
    def overlap(c):
        a,b=c["dispatched_monotonic_seconds"],c["return_monotonic_seconds"]
        return sum(max(0.,min(b,y)-max(a,x)) for kind,site,x,y in moves)
    immediate=next(v for v in moves if v[0]=="move" and v[2]>=end)
    detail=next(v for v in moves if v[0]=="move" and v[2]>=end and v[1].startswith("D"))
    accepted=event("receipt",3)
    if immediate[2]<accepted["t"]:
        raise ValueError("Order starts before the second reply")
    # Hold that physical order fixed. A newly released detail cannot move
    # before the second receipt. A via point still needs prior approval.
    known=detail[1] in due
    ceiling=min(end-t,immediate[-1]-immediate[2]) if known and update.get("on_order") else 0.
    choice,=[v for v in timeline if v["event"]=="selection" and v["step"]==3]
    return dict(task=n,elapsed=elapsed,first=first["return_monotonic_seconds"]-first["dispatched_monotonic_seconds"],
          first_overlap=overlap(first),second=end-t,second_overlap=overlap(second),
          submitted="submitted" in second.get("connection_phase_seconds",{}),
          due=" ".join(due),defer=bool(update.get("on_owed")),reorder=bool(update.get("on_order")),
          mode=choice["selected"],why=choice["why"],next_leg=immediate[1],next_detail=detail[1],known=known,
          conditional_upper=ceiling,ideal_pct=100*(end-t)/elapsed)


def evaluate():
    if digest(Path("docs/FLEXED_V8_CAPACITY_PROTOCOL.md"))!=LOCK:
        raise ValueError("Changed development contract")
    tasks=[]
    snapshots=[]
    for n in range(4,21):
        for arm in NAMES:
            row,ep,calls=opening(n,arm)
            tasks.append(row)
            if arm=="flexed" and n>=15:
                snapshots.append(stages(n,ep,calls,row["wall"]))
    return tasks,snapshots


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    opts=p.parse_args()
    table,seq=evaluate()
    save(opts.prefix,"SIX",table)
    save(opts.prefix,"VISIBLE",seq)
    for arm in NAMES:
        group=[v for v in table if v["arm"]==arm]
        print(arm,sum(v["strict"] for v in group),mean(v["capped"] for v in group),
              sum(v["questions"] for v in group),sum(v["failed"] for v in group))
    print({k:mean(v[k] for v in seq) for k in ("first","first_overlap","second","second_overlap",
                                                "conditional_upper","ideal_pct")})
