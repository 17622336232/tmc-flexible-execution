"""Account for the remaining model wait on the completed six-front sweeps.

The only counterfactual is to move once to an already visited front during
the last question, then reach the *same* first actual close-up. No alternate
permission, successful flight, answer, or delivered task is inferred here.
"""
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from statistics import mean
from research.flexed_v8.history import digest
from research.flexed_v8.intent import Intention
from research.flexed_v8.mobile import Ledger,State,detail
from research.flexed_v8.packet_stage import capacity
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_clock_range import sample,blocked
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,clock_data
from scripts.flexed_v8_packet_replay import exposures,verified

SITES=tuple("S%d"%j for j in range(1,7))
VIA=("S4","S5")
COHORT={"ordinary":["row-dev%d"%i for i in range(15,21)],
        "pressure":["row-pressure%02d"%i for i in range(5,9)]}


def components(item):
    if not item["passed"]:
        return None
    jobs=item["costs"]
    roles=[x["role"] for x in jobs]
    if (len(jobs)<4 or roles[:3]!=["entry","S3","S3"]
            or any(k not in ("D1","D2") for k in roles[3:])):
        raise ValueError("Service stages differ from the registered two triples")
    times=[blocked(x,x["time"]) for x in jobs]
    result=dict(entry=times[0],front_1=times[1],front_2=times[2],
                other_reads=sum(times[3:-1]),last_read=times[-1])
    if abs(sum(result.values())-item["observed_wait"])>1.e-5:
        raise ValueError("Not an exhaustive wait decomposition")
    return result


def prefix(check,cfg,closed,issued,moves,events,flight):
    """Only the first two responses and the open request at the spare."""
    if (set(issued)!={"dispatched_monotonic_seconds","input","image_sha256"}
            or len(closed)!=2):
        raise ValueError("No new outcome may cross this boundary")
    sent=issued["dispatched_monotonic_seconds"]
    spare={x["site"]:x for x in events if x["event"]=="sweep-spare"}
    now=spare["S6"]["t"]
    if (sent>=now or any(x["t"]>now for x in events+flight)
            or any(t>now for _,t,*_ in moves)
            or tuple(k for a,b,z,k in moves if z=="move")!=SITES
            or any(x.get("call",0)>=3 and x["event"]=="receipt" for x in events)):
        raise ValueError("Not at the open spare")
    ledger=Ledger(SITES,flight[0]["epoch"])
    intent=Intention()
    for j,v in enumerate(closed,1):
        receipt,=[e for e in events if e["event"]=="receipt" and e["call"]==j]
        back=v["return_monotonic_seconds"]
        got=ledger.accept(v["output"],exposures(check,v),back)
        intent=intent.update(SITES,v["output"],ledger.facts,ledger.conflict)
        ledger.offer=intent.order
        if (not back<=receipt["t"]<sent or got!=receipt["accepted"] or ledger.violations
                or ledger.conflict or tuple(receipt["offer"])!=ledger.offer):
            raise ValueError("Inconsistent original front receipts")
    due=[detail(k) for k in SITES[:3] if ledger.facts[k] is True]
    original=[e["site"] for e in events if e["event"]=="postponed" and e["step"]==2
              and e["reason"]=="confirmed-forward-sweep"]
    if (not due or not intent.on_owed or ledger.offer!=SITES
            or any(type(ledger.facts.get(k)) is not bool for k in SITES[:3])
            or set(ledger.facts)!=set(SITES[:3]) or any(not ledger.permits(k) for k in due)
            or set(receipt["remaining"])!=set(due).union(SITES[3:])
            or original and (original!=due[-1:] or closed[1]["output"]["action"]!=
                                {"type":"move","goal":original[0]})):
        raise ValueError("Outstanding work changed")
    attached=exposures(check,issued)
    fields=issued["input"]["pending_surveys"]
    if tuple(v["station"] for v in fields)!=SITES[3:]:
        raise ValueError("Different sweep")
    for v in fields:
        k=v["station"]
        first=attached[v["image_id"]]
        backup=spare[k]["exposure"]
        cap,=[x for x in flight if x["event"]=="camera_end" and x["name"]==backup]
        if (v["field"]!="cracked" or first["key"]!=k or first["exposure"]!=spare[k]["original"]
                or cap["key"]!=k or first["exposure"]==backup or cap["t"]<=first["received"]
                or digest(check("private/flight/"+backup+".jpg"))!=cap["sha256"]):
            raise ValueError("Not a distinct, received backup")
    used=sum(b-a for a,b,z,k in moves if z=="move")
    s=State(SITES,dict(ledger.facts),"S6",now-sent,flight[0]["until"]-now,
            cfg["per_arm"]-3,len(attached),cfg["motion_budget"]-used)
    carry=next(x for x in events if x["event"]=="survey-choice")["proof"]["tail"]
    outcomes={}
    for via in VIA:
        c=capacity(s,due[-1],via,cfg["policy"],carry)
        outcomes[via]=dict(covered=c["ok"],reason=c["why"],seconds=s.remaining-c["seconds"],
            motion=s.motion_left-c["motion"],sends=s.sends-c["sends"],branches=c["alternatives"])
    return dict(due=due,real_deferral=original,age=s.age,can_reorder_after=intent.on_order,
                resources=outcomes),ledger,attached


def gain(left,recorded,advance,remaining,fee):
    """Price through the same next destination. No credit beyond rejoining."""
    if not all(isfinite(x) and x>=0 for x in (left,recorded,advance,fee)) or recorded==0:
        raise ValueError("Invalid physical clock")
    if remaining is None:
        return None
    if not isfinite(remaining) or remaining<=0:
        raise ValueError("Invalid rejoin time")
    return recorded-remaining-max(0.,advance+fee-left)


def describe(folder,h):
    reg=folder.parent/"registration.json"
    cfg=read(reg)["config"]
    check=verified(folder)
    item=sample(folder,cfg)
    row=dict(group=folder.parent.name,registration=digest(reg),sealed=item["seal"],
             total_s=item["original"],wait_s=item["observed_wait"],passed=item["passed"])
    if not item["passed"]:
        return dict(row,failed=item["failed"])
    row["parts"]=components(item)
    qs=lines(check("private/robot/model_calls.jsonl"))
    log=lines(check("private/robot/scheduler.jsonl"))
    flight=lines(check("private/flight/flight.jsonl"))
    now,=[x["t"] for x in log if x["event"]=="sweep-spare" and x["step"]==3 and x["site"]=="S6"]
    q=qs[2]
    issued={k:q[k] for k in ("dispatched_monotonic_seconds","input","image_sha256")}
    _,b,unfinished=clock_data(folder)
    visible,ledger,photos=prefix(check,cfg,qs[:2],issued,[v for v in b if v[1]<=now],
                       [v for v in log if v["t"]<=now],[v for v in flight if v["t"]<=now])
    row["prefix"]=visible
    # Post hoc only. The actual first D need not match the raw GPT command.
    returned=q["return_monotonic_seconds"]
    left=returned-now
    bound=ledger.accept(q["output"],photos,returned)
    target=q["output"]["action"]["goal"]
    after=[(a,u,k) for a,u,z,k in b if z=="move" and a>=now]
    n=next(i for i,(_,_,k) in enumerate(after) if k.startswith("D"))
    first=after[n][2]
    if (unfinished or left<=0 or after[0][0]<returned or set(bound)!=set(SITES[3:])
            or ledger.violations or ledger.conflict or not ledger.permits(first)
            or not ledger.permits(target) or left>row["parts"]["front_2"]+.001):
        raise ValueError("Unverified suffix")
    travel=sum(u-a for a,u,_ in after[:n+1])
    row.update(left=left,suggested=target,actual=first,path=[k for _,_,k in after[:n+1]],
               flight_to_first=travel)
    via_cost={}
    for via in VIA:
        route=h["release_routes"]["6"]
        leg=route.get("S6>"+via) or route[via+">S6"]
        tip=route.get(via+">"+first)
        if leg["failed"] or tip and tip["failed"]:
            raise ValueError("Unsupported path with prior failure")
        per=[]
        for label in ("min","max"):
            per.append(gain(left,travel,leg[label],tip[label] if tip else None,
                       cfg["policy"]["compute_ms"]/1000.))
        via_cost[via]=dict(fast=per[0],slow=per[1],direction="out" if "S6>"+via in route else "reverse",
                          supported=bool(tip),resource_room=visible["resources"][via]["covered"])
    row["estimates"]=via_cost
    return row


def summarize(rows):
    kept=[v for v in rows if v["passed"]]
    sums={k:mean(r["parts"][k] for r in kept) for k in kept[0]["parts"]}
    future=[]
    for row in kept:
        # Unknown connecting time gets a deliberately favorable zero cost.
        # Do not use this upper envelope to rank any online action.
        future.append(max([0.]+[x["fast"] if x["supported"] else row["flight_to_first"]
                     for x in row["estimates"].values() if x["resource_room"]]))
    return dict(count=len(rows),delivered=len(kept),waiting_s=sum(sums.values()),parts=sums,
         total_s=mean(v["total_s"] for v in kept),deferred=sum(bool(v["prefix"]["real_deferral"]) for v in kept),
         budget_room={k:sum(r["prefix"]["resources"][k]["covered"] for r in kept) for k in VIA},
         changed_goal=sum(v["suggested"]!=v["actual"] for v in kept),
         hindsight_max_mean_s=mean(future),hindsight_max_ratio=sum(future)/sum(r["total_s"] for r in kept))


def early_response(ep,cfg):
    """All enhanced arms with a first issued triple, including interruptions."""
    check=verified(ep)
    calls=lines(check("private/robot/model_calls.jsonl"))
    if len(calls)<2:
        return None
    q=calls[1]
    if [x["station"] for x in q["input"].get("pending_surveys",[])]!=list(SITES[:3]):
        return None
    check("private/flight/flight.jsonl")
    _,body,_=clock_data(ep)
    events=lines(check("private/robot/scheduler.jsonl"))
    grade=sample(ep,cfg)
    sent,back=q["dispatched_monotonic_seconds"],q["return_monotonic_seconds"]
    stamp=next(((a,b) for a,b,z,k in body if z=="photo" and k=="S4" and a>=sent),None)
    result=q.get("output") or {}
    action=result.get("action") or {}
    goal=action.get("goal") if action.get("type")=="move" else None
    failure=(q.get("error") or {}).get("code")
    postpone=[v for v in events if v["event"]=="postponed" and v["step"]==2]
    actual=None
    if not failure and stamp:
        # A camera end is not enough. Check the actual read buffer arrival
        # and subsequent use of the same exposure, even for old versions.
        for later in calls[2:]:
            for rec in exposures(check,later).values():
                if (rec["key"]=="S4" and sent<=rec["camera_begin"]<=stamp[0]
                        and stamp[0]<=rec["received"]<=stamp[1]):
                    actual=rec
                    break
            if actual:
                break
    arrived=bool(actual and actual["received"]<back)
    if postpone and (len(postpone)!=1 or not arrived or action.get("immediate")
            or goal!=postpone[0]["site"] or postpone[0]["exposure"]!=actual["exposure"]):
        raise ValueError("No contingent front with verified arrival")
    return dict(group=ep.parent.name,method=ep.name,goal=goal,postponed=bool(postpone),
          error=failure,received=arrived,
          margin_s=back-actual["received"] if actual else None,passed=grade["passed"],
          seal=grade["seal"],camera_before=bool(stamp and stamp[1]<back))


def early_panel():
    rows=[]
    for g in COHORT["ordinary"]+["row-pressure%02d"%i for i in range(2,9)]:
        cfg=read(BASE/g/"registration.json")["config"]
        for method in cfg["order"]:
            if method in ("original","common","typefly","srdrone"):
                continue
            row=early_response(BASE/g/method,cfg)
            if row:
                rows.append(row)
    return rows


def run(history):
    h=read(history)
    if any(digest(Path(path))!=key for path,key in h["sources"].items()):
        raise ValueError("Historical timing source changed")
    out=dict(history=digest(history),calls=0,limits="Post-hoc route sensitivity only. "
        "Earliest movement after the actual S6 spare. Same first close-up and "
        "suffix, same old answer, no map guarantee. Pressure is separate. "
        "S5 uses a reverse estimate of the outward traverse; no D4 imputation.")
    out['early']=early_panel()
    for key,groups in COHORT.items():
        rows=[describe(BASE/g/"flexed",h) for g in groups]
        out[key]=dict(rows=rows,summary=summarize(rows))
    return out


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--history",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=run(a.history)
    write(a.out,result)
    for k in COHORT:
        print(k,result[k]["summary"])
