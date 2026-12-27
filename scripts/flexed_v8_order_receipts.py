"""Audit observed full programs. No evaluation labels enter a program or its clock."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean

from research.flexed_v8.program_evidence import (verify,terminal,timing,check,Incomparable,
                                                  canonical)
from scripts.flexed_v8_program_order import (config,root,read,digest,lines,controls,study,
                  ARMS,GROUPS,save,order,SITES)
from scripts.flexed_v8_order_recheck import combine
from scripts.flexed_v8_stage_bank import instruction

SECOND="f41f25bf47c3143e560fe2da90f4a47cc3ad961ecd9b3cf37332d3e066ad3678"


def read_archived(ep):
    seals=read(ep/"digests.json")
    def file(name):
        path=ep/name
        if name not in seals or digest(path)!=seals[name]:
            raise ValueError("Lost a sealed measurement")
        return path
    flight=lines(file("private/flight/flight.jsonl"))
    robot="private/robot/"
    frames={r["name"]:r for r in flight if r["event"]=="camera_end"}
    check(len(frames)==sum(r["event"]=="camera_end" for r in flight),"exposure-collision")
    def attached(k,token,sha,start):
        x=read(file(robot+token+".json"))
        raw="private/flight/"+x["exposure"]
        y=read(file(raw+".json"))
        frame=frames[x["exposure"]]
        return (k==x["key"]==y["key"]==frame["key"] and x["epoch"]==y["epoch"] and
              x["received"]==y["received"]<=start and frame["t"]<=start and
              sha==x["sha256"]==y["sha256"]==frame["sha256"]==digest(file(raw+".jpg"))
              ==digest(file(robot+token+".jpg")))
    return flight,attached,file


def motion(events):
    queue={}
    data=[]
    for x in events:
        k=x["event"]
        if k in ("camera_start","move_start"):
            check(not queue,"motion-not-serial")
            queue[k.split("_")[0],x["key"]]=x["t"]
        if k in ("camera_end","move_end"):
            item=k.split("_")[0],x["key"]
            check(item in queue,"unmatched-physical-clock")
            data.append((queue.pop(item),x["t"]))
    check(not queue and data,"incomplete-physical-action")
    return data


def actual(n,a,schema,policy):
    src=config(n)
    home=root(n)/a
    events,attached,file=read_archived(home)
    robot="private/robot/"
    jobs=lines(file(robot+"model_calls.jsonl"))
    replies=[r for r in lines(file(robot+"scheduler.jsonl")) if r["event"]=="receipt"]
    acks={r["call"]:r for r in replies}
    check(len(acks)==len(replies) and set(acks)==set(range(1,len(jobs)+1)),"missing-ack")
    signed=read(file("result.json"))
    if "report" not in signed and signed.get("error"):
        check(False,"no-terminal-report")
    rpt=read(file(robot+"report.json"))
    check(canonical(signed["report"])==canonical(rpt) and
          signed["terminal"]["station"]=="H","incomplete-termination")
    twice=policy.startswith("repeat-")
    slots,items,facts=verify(jobs,acks,schema,src["instruction"],instruction(schema),
                 SITES,attached,repeated=twice)
    signal=terminal(schema,SITES,items,facts,rpt)
    observed=[list(q.views) for q in slots]
    check(policy!="other" and observed==([list(SITES)] if twice else [])+
                 order(policy[7:] if twice else policy,signal),"different-sequence")
    moves=motion(events)
    check(len(jobs)<=src["per_arm"] and 0<signed["elapsed"]<=src["deadline"] and
             moves[-1][1]<=signed["started"]+signed["elapsed"],"clock-bound")
    first=jobs[0]
    first_move=next(x["t"] for x in events if x["event"]=="move_start")
    pre=max(0.,first["return_monotonic_seconds"]-first_move)
    span=first["return_monotonic_seconds"]-first["dispatched_monotonic_seconds"]
    check(span>=pre and moves[0][1]<=first["dispatched_monotonic_seconds"],"invalid-stream")
    check(moves[-1][0]>=slots[-1].granted,"home-before-acceptance")
    result=timing(slots,moves)
    photos=sum(v["event"]=="camera_end" for v in events)
    check(photos>=1+len(items),"unobserved-camera")
    events=lines(file(robot+"timeline.jsonl"))
    check([(e["step"],e["event"]) for e in events]==
          [(i,"model_request_"+e) for i in range(1,len(jobs)+1) for e in ("started","finished")],
          "unstructured-timeline")
    bounds=[]
    for j,r in enumerate(jobs):
        x,y=(v["monotonic_seconds"] for v in events[2*j:2*j+2])
        check(x<=r["dispatched_monotonic_seconds"]<r["return_monotonic_seconds"]<=y
              and (not j or events[2*j-1]["monotonic_seconds"]<=x),"bad-request-interval")
        bounds.append(y-x)
    overlap=max(0.,events[1]["monotonic_seconds"]-first_move)
    setup=sum(first["preparation_seconds"].values())
    outside=signed["elapsed"]-sum(bounds)-result["physical"]+overlap
    check(outside>=-1.e-5,"unbilled-concurrency")
    result.update(initial=bounds[0],first_dispatch=span,initial_prep=setup,
       lead=overlap,seconds=signed["elapsed"],outside=outside,full_instrument=sum(bounds[1:]),
       completion=slots[-1].granted-first["return_monotonic_seconds"],
       shots=photos)
    return result,facts,slots


def reconstruct(home):
    path=home/"repeat01.jsonl"
    if digest(path)!=SECOND:
        raise ValueError("Unregistered supplement")
    roles=list(combine(home/"policy01.jsonl",lines(path)))
    costs={}
    local={}
    for u in roles:
        k,n,a,policy=[u[t] for t in ("template","task","arm","policy")]
        jobs=lines(root(n)/a/"private/robot/model_calls.jsonl")
        row=dict(template=k,task=n,arm=a,scope=u["compatible"],policy=policy,
                 sends=len(jobs),lost=sum(bool(x.get("error")) for x in jobs),
                 other=sum(not bool(x.get("input",{}).get("question_photos")) for x in jobs[1:]))
        try:
            stats,measurements,slot=actual(n,a,controls(study(k))["inspection"],policy)
            row.update(reason="observed",**stats)
            local[n,a]=(measurements,slot)
        except Incomparable as e:
            row.update(reason=str(e))
        costs[n,a]=row
    return roles,costs,local


def comparisons(roles,costs,local):
    for n in sorted({v["task"] for v in roles}):
        u,i=(costs[n,a] for a in ARMS)
        a,b=u["policy"],i["policy"]
        expected=a in ("batch-asc","batch-desc") and b=="immediate"
        result=dict(task=n,template=u["template"],tree=a,script=b,contract=u["scope"],compares=expected)
        if not u["scope"]:
            why="permission-unconfirmed"
        elif not expected:
            why="different-policy-pair"
        elif any((n,j) not in local for j in ARMS):
            why="unverified"
        elif canonical(local[n,ARMS[0]][0])!=canonical(local[n,ARMS[1]][0]):
            why="different-received-facts"
        else:
            why="matched"
        columns=("serial","known","physical","instrument","seconds","lead","initial",
                 "sends","initial_prep","first_dispatch","full_instrument","outside")
        row={f:i[f]-u[f] if why=="matched" else None for f in columns}
        if why=="matched":
            check(abs(row["seconds"]-(row["initial"]+row["full_instrument"]+
                  row["physical"]-row["lead"]+row["outside"]))<1.e-5,"unaccounted task time")
        yield dict(result,why=why,**row,
            script_ideal=i["lower"]-u["known"] if why=="matched" else None,
            tree_ideal=i["known"]-u["lower"] if why=="matched" else None)


def aggregate(entries):
    for k in GROUPS:
        for tree in ("batch-asc","batch-desc"):
            layer=[v for v in entries if v["template"]==k and v["tree"]==tree and v["compares"]]
            same=[v for v in layer if v["why"]=="matched"]
            def avg(tag):
                return mean(v[tag] for v in same) if same else None
            yield dict(template=k,tree=tree,possible=len(layer),full=len(same),
                 incomplete=sum(not v["why"]=="matched" for v in layer),
                 serial=avg("serial"),known=avg("known"),script_ideal=avg("script_ideal"),
                 tree_ideal=avg("tree_ideal"),natural=avg("seconds"),initial=avg("initial"),
                 requests=avg("sends"))


def report(home,out):
    roles,rows,book=reconstruct(home)
    pairs=list(comparisons(roles,rows,book))
    totals=list(aggregate(pairs))
    all_cols=dict.fromkeys({k for x in rows.values() for k in x})
    keys=list(rows[39,"typefly"])
    keys+=sorted(set(all_cols)-set(keys))
    for name,array in (("ARCHIVE",[{k:r.get(k) for k in keys} for r in rows.values()]),
                       ("PAIR",pairs),("SUPPORT",totals)):
        save(out,name,array)
    print(Counter(v["reason"] for v in rows.values()),Counter(v["why"] for v in pairs))
    for r in totals:
        if r["possible"]:
            print(r["template"],r["tree"],r["possible"],r["full"],r["known"],r["script_ideal"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("home",type=Path)
    p.add_argument("out",type=Path)
    cmd=p.parse_args()
    report(cmd.home,cmd.out)
