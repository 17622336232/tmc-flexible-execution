"""Two released D visits in the unmodified GPT loop with local scripted replies.

No downloaded images or natural outcomes. The synthetic agent may withhold a
field, withdraw an optional permission or request an immediate action. After
withdrawal it observes the reached pose before giving a fresh instruction.
"""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from itertools import product
from pathlib import Path
from unittest.mock import patch
from time import monotonic

from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_packet_controls import Proposal
from scripts.flexed_v8_same_grant import Corridor
from scripts.flexed_v8_sweep_lab import trial


def exercise(history,policy,case="live",*,first=1,last=4,method="without-history",guarded=True):
    events=[]
    full=[]
    body=[]
    calls=[]
    begin=monotonic()
    seen=[]
    commands=[]
    origin="D%d"%last
    end="D%d"%first
    pair=[origin,end]
    blocked=[]
    class Rig(Corridor):
        committed=False
        def move(self,k,**kw):
            if kw.get("waypoint") is not None and self.active==origin:
                self.committed=True
            t=monotonic()
            super().move(k,**kw)
            body.append((t,monotonic(),"move",self.route[-1]))
        def photograph(self):
            t=monotonic()
            key=super().photograph()
            body.append((t,monotonic(),"photo",self.active))
            return key
        def query(self,p):
            if (case=="second-denied" and self.committed and self.active.startswith("S")
                    and p==self.goals[end] and not blocked):
                blocked.append(self.active)
                raise ValueError("Simulated refusal of next goal")
            super().query(p)

    class Traced(control.RowRobot):
        def log(self,event,**data):
            full.append(dict(event=event,t=monotonic(),**deepcopy(data)))
            if event.startswith(("detail-","collect-detail","not-directly-admitted","transit-")):
                events.append(dict(event=event,**deepcopy(data)))
            super().log(event,**data)

    class Agent(Proposal):
        def request(self,prompt,data,images):
            result=self.decide(prompt,data,images)
            calls.append(dict(output=deepcopy(result),return_monotonic_seconds=monotonic()))
            return result
        def decide(self,prompt,data,images):
            at=data["geometry"]["station"]
            pending=data.get("pending_details")
            seen.append(at)
            if commands and commands[-1] in ("released","second-record") and at==end and at in self.done:
                # The old agent retained the valid second record only. Now
                # it issues a real new action instead of re-reading that ID.
                self.requests.append(data)
                self.calls+=1
                commands.append("fresh")
                return dict(action=dict(type="move",goal=origin))
            reply=super().request(prompt,data,images)
            if self.calls==1:
                self.scope.update(on_order="any_released")
                if case!="no-grant":
                    self.scope["on_pair"]="released_pair"
                reply["work"]=dict(self.scope)
            if at=="S6" and data.get("pending_surveys"):
                if case.startswith("cancel-"):
                    reply["work"]=dict(self.scope,**{"on_"+case[7:]:"cancel"})
                if case=="immediate":
                    reply["action"]["immediate"]=True
            if case=="both-missing" and pending:
                reply["action"]=dict(type="record")
                commands.append("double")
            elif case=="both-missing" and commands and commands[-1]=="double":
                reply["action"]=dict(type="record")
                commands.append("second-record")
            elif pending and case.startswith("revoke-"):
                reply.update(work=dict(self.scope,**{"on_"+case[7:]:"cancel"}),action=dict(type="record"))
                commands.append("released")
            elif case=="single-record" and pending:
                reply["action"]=dict(type="record")
                commands.append("single-record")
            else:
                commands.append(reply["action"].get("goal"))
            return reply
    omissions=((origin,end) if case=="both-missing" else (origin,) if case.startswith("revoke-")
               or case in ("one-missing","single-record") else ())
    opt=dict(policy,guarded_detail_route=guarded)
    # Capture the inputs to the decision, before knowing the terminal
    # response. The actor, mask, new photos and future receipt are absent.
    from research.flexed_v8 import packet_stage
    from dataclasses import asdict
    select=packet_stage.selection
    observed=[]
    def monitor(s,target,via,costs,opt,carry,mode,**guard):
        if costs.feedback:
            raise ValueError("Unexpected additional service clock in synthetic control")
        observed.append(dict(state=asdict(s),target=target,via=via,order_grant=opt["order_at_dispatch"],
                              carry=deepcopy(carry),guard=guard))
        return select(s,target,via,costs,opt,carry,mode,**guard)
    with patch.object(control,"RowRobot",Traced),patch.object(packet_stage,"selection",monitor):
        result=trial(history,bits=tuple(i in (first,last) for i in range(1,7)),
            missed=omissions,flight_type=Rig,actor_type=Agent,method=method,**opt)
    paired=pair in result["questions"]
    revoked=case.startswith("revoke-") and "released" in commands
    later=seen[commands.index("released")+1] if revoked else None
    violation=bool((paired and (case.startswith("cancel-") or case in ("immediate","no-grant")))
                   or (revoked and (later!=end or any(d["event"]=="detail-repair" for d in events))))
    from research.flexed_v8.detail_audit import validate
    def verify(log,queries,actions):
        return validate(log,queries,actions,opt,slots=14,until=begin+720.,motion=240.,strict=result["complete"])
    paths=verify(full,calls,body)
    corrupt=[]
    if guarded and case=="both-missing":
        if ("second-record" not in commands or "fresh" not in commands or
                seen[commands.index("second-record")+1]!=end):
            raise ValueError("Stale automatic repair from a previous question")
        fake=deepcopy(full)
        fake.append(dict(event="detail-repair",step=commands.index("second-record")+1,
                         origin=end,target=origin,t=monotonic()))
        try:
            verify(fake,calls,body)
        except ValueError:
            corrupt.append("late-authorization")
        else:
            raise ValueError("False permission on a later single question")
    if paths and paths[0]["via"]:
        for fault in ("issued","movement","branch","limit","visited","clearance","source"):
            copy=deepcopy(full)
            actions=list(body)
            queries=deepcopy(calls)
            start=next(e for e in copy if e["event"]=="detail-route-start")
            if fault=="issued":
                queries[0]["output"]["work"].pop("on_pair")
            if fault=="movement":
                actions=[x for x in actions if not(x[0]>=start["t"] and x[3].startswith("via-"))]
            if fault=="branch":
                start["proof"]["branches"]["restore"]["sends"]=5
                next(e for e in copy if e["event"]=="detail-choice")["contingency"]=deepcopy(start["proof"])
            if fault=="limit":
                start["proof"]["seconds"]=1.
            if fault=="visited":
                actions=[x for x in actions if x[2:]!=("photo",start["via"])]
            if fault=="clearance":
                next(e for e in copy if e["event"]=="detail-route-check")["t"]=start["t"]
            if fault=="source":
                next(e for e in copy if e["event"]=="detail-choice")["first"]="unobserved"
            try:
                verify(copy,queries,actions)
            except (KeyError,ValueError):
                corrupt.append(fault)
        if len(corrupt)!=7+int(guarded and case=="both-missing"):
            raise ValueError("Undetected mismatch "+str(corrupt))
    return dict(case=case,method=method,guarded=guarded,first=first,last=last,paths=paths,rejected=corrupt,
        paired=paired,complete=result["complete"],violation=violation,after_withdrawal=later,
        questions=result["questions"],seen=seen,actions=commands,route=result["order"],
        blocked=blocked,events=events,fields=result["records"],photos=result["photos"],
        observed=observed,deferred=result["deferred"],stages=result["packet_stages"],answers=[x.get("output",{}).get("action") for x in calls],
        calls=result["dispatches"],overhead_ms=sum(result["checks"]))


def source():
    reg=read(BASE/"row-dev19/registration.json")
    p=Path(reg["config"]["history"])
    if digest(p)!=reg["files"][str(p)]:
        raise ValueError("Changed development history")
    return read(p),reg["config"]["policy"]


def compare(guarded):
    history,opt=source()
    cases=["live","no-grant","immediate","cancel-order","cancel-owed","cancel-pair",
            "revoke-order","revoke-owed","revoke-pair","one-missing","single-record","both-missing"]
    runs=[exercise(history,opt,case,first=3,last=4,guarded=guarded) for case in cases]
    if guarded:
        runs.extend(exercise(history,opt,case,first=1,last=4) for case in cases+["second-denied"])
        runs.extend(exercise(history,opt,first=i,last=j,method=m) for i,j,m in
                    product(range(1,4),range(4,7),("without-history","flexed"))
                    if m!="without-history" or (i,j) not in ((1,4),(3,4)))
    return dict(script=digest(Path(__file__)),inputs={str(p):digest(p) for p in
          sorted(Path("research/flexed_v8").glob("*.py"))},runs=runs,
          scope="Local controller test. No model, actual movement or hidden ground truth supplied to a decision.")


def waypoint_delta(history,destination,residual,fee=0.):
    """Time saved by leaving S6 for S4 before the current reply arrives.

    After rejoining on the first close-up, keep all later work the same.
    Values are sensitivities over measured durations, not confidence limits.
    """
    from math import isfinite
    if destination not in ("D4","D5","D6") or not isfinite(fee) or fee<0 or not isfinite(residual) or residual<=0:
        raise ValueError("Unsupported time or changed rejoin")
    edges=history["release_routes"]["6"]
    routes=["S6>S4","S6>"+destination,"S4>"+destination]
    if any(k not in edges or edges[k]["failed"] or edges[k]["groups"]<1 or
           not 0<edges[k]["min"]<=edges[k]["max"]<float("inf") for k in routes):
        return dict(supported=False,edges=routes)
    cross,direct,redirect=(edges[k] for k in routes)
    # Upper charges no local calculation, lower charges one before the
    # pending leg and one after the still outstanding command is known.
    return dict(supported=True,edges=routes,groups=[edges[k]["groups"] for k in routes],
           lower_s=direct["min"]-redirect["max"]-max(0.,fee+cross["max"]-residual)-fee,
           upper_s=direct["max"]-redirect["min"]-max(0.,cross["min"]-residual))


def residuals(history):
    """All real terminal triple calls with an actual postponed command.

    The service clock after the spare is post-hoc only. Do not transport
    labels or GPT's old destination to a synthetic branch.
    """
    from scripts.flexed_v8_packet_replay import verified
    from scripts.flexed_v8_return_experience import delayed
    from research.flexed_v8.referee import lines
    samples=[]
    for x in history["return_instructions"]:
        group=x["group"]
        root=BASE/group
        matches=[]
        for block in read(root/"registration.json")["config"]["order"]:
            ep=root/block
            calls=ep/"private/robot/model_calls.jsonl"
            if str(calls) not in history["sources"]:
                continue
            file=verified(ep)
            q=lines(file("private/robot/model_calls.jsonl"))
            for i,e in enumerate(q):
                elapsed=e["return_monotonic_seconds"]-e["dispatched_monotonic_seconds"]
                if elapsed!=x["duration"]:
                    continue
                if ([v["station"] for v in e["input"].get("pending_surveys",[])]!=["S4","S5","S6"]
                        or delayed(ep,i,q,history)!=x["prior_command"]):
                    raise ValueError("Unverified command")
                spares=[z for z in lines(file("private/robot/scheduler.jsonl")) if
                    z["event"]=="sweep-spare" and z["site"]=="S6" and z["step"]==i+1]
                if len(spares)!=1 or not e["dispatched_monotonic_seconds"]<=spares[0]["t"]:
                    raise ValueError("No verified terminal spare")
                from scripts.flexed_v8_mobile_analysis import clock_data
                at=spares[0]["t"]
                cfg=read(root/"registration.json")["config"]
                spent=sum(b-a for a,b,mode,_ in clock_data(ep)[1] if b<=at and mode=="move")
                begun=read(file("result.json"))["started"]
                matches.append(dict(group=group,block=block,call=i+1,
                    age=at-e["dispatched_monotonic_seconds"],remaining=cfg["deadline"]-(at-begun),
                    motion_left=cfg["motion_budget"]-spent,seconds=e["return_monotonic_seconds"]-at,
                    complete=not e.get("error"),phase=x["branch"]))
        if len(matches)!=1:
            raise ValueError("Ambiguous historical clock")
        samples+=matches
    return samples


def compare_stages(rows,clocks,history,policy):
    out=[]
    for first,last in sorted({(r["first"],r["last"]) for r in rows}):
        group={r["policy"]:r for r in rows if (r["first"],r["last"])==(first,last)}
        a,b=group["experience"],group["fixed-separate"]
        if a["steps"]==b["steps"]:
            out.append(dict(first=first,last=last,status="same-path"))
            continue
        way="D%d"%last
        order=["S%d"%i for i in range(1,7)]
        valid=(all(e["complete"] and not e["violation"] for e in (a,b))
           and all(a[k]==b[k] for k in ("answers","asks","deferred","fields","sends"))
           and a["deferred"]==["D%d"%first] and a["answers"][2]==dict(type="move",goal=way)
           and a["steps"][:7]==order+[way] and b["steps"]==order+["via-S4"]+a["steps"][6:])
        if not valid:
            out.append(dict(first=first,last=last,status="different-delivery"))
            continue
        actions=[]
        for row in (a,b):
            choices=[x for x in row["stages"] if x["event"]=="packet-stage-choice" and x["step"]==3]
            choice,=choices
            if not choice["proof"]["ok"] or choice["via"]!="S4":
                raise ValueError("No same permission and reservation")
            actions.append((choice["selected"],choice["why"]))
        redirect,=[e for e in b["stages"] if e["event"]=="packet-stage-redirect" and e["step"]==3]
        if ([k[0] for k in actions]!=["wait","stage"] or redirect["requested"]!=way or
            redirect["added"]!=[way] or "S%d"%last not in redirect["sources"]):
            raise ValueError("No confirmed local rejoin")
        times=[dict(t,**waypoint_delta(history,way,t["seconds"],policy["compute_ms"]/1000.))
               for t in clocks if t["complete"] and t["seconds"]>0]
        out.append(dict(first=first,last=last,status="stage-only",choices=actions,conditional=times))
    return out


def blind_decisions(rows,clocks,h,policy,goals):
    """Hold the supplied ages and budgets equal before varying the unseen result.

    This does not resolve what a vision model could see before it returns.
    The controller under test only receives prior facts at this point.
    """
    from research.flexed_v8.packet_stage import selection
    from research.flexed_v8.mobile import State,Costs
    groups=[]
    for i in (1,2,3):
        known=None
        for j in (4,5,6):
            candidates=[r for r in rows if r["first"]==i and r["last"]==j and
                        r["policy"] in ("experience","fixed-separate")]
            if len(candidates)!=2:
                raise ValueError("Incomplete task family")
            for r in candidates:
                x,=deepcopy(r["observed"])
                s=x["state"]
                # Standardize these three quantities using prior action
                # clocks. The synthetic local runtime is not a robot clock.
                for k in ("age","remaining","motion_left"):
                    del s[k]
                if (known and x!=known or set(s["facts"])!={"S1","S2","S3"}
                        or not s["facts"]["S%d"%i] or x["target"]!="D%d"%i):
                    raise ValueError("Changed pre-decision facts")
                known=x
        choices=[]
        for k in clocks:
            s=State(**dict(known["state"],age=k["age"],remaining=k["remaining"],motion_left=k["motion_left"]))
            answers={}
            for mode in ("flexed","without-history"):
                opts=dict(policy,order_at_dispatch=known["order_grant"])
                result=selection(s,known["target"],known["via"],Costs(goals,h),opts,
                                      known["carry"],mode,**known["guard"])
                answers[mode]=dict(selected=result["selected"],why=result["why"],admitted=result["proof"]["ok"])
            choices.append(dict(source=k["group"],age=k["age"],controls=answers))
        groups.append(dict(first=i,known=known,clocks=choices))
    return groups


def forecast(path):
    """Ordinary logs up to the cut, then all two-site combinations.

    No future service time is provided to a policy. The actor requests an
    allowed early visit if its first group identifies a crack. Its answers,
    with the same masks and grants in all variants, are synthetic.
    """
    from research.flexed_v8.detail_pair import live_support
    from research.flexed_v8.clock_support import checked
    from itertools import combinations
    h=read(path)
    manifest=path.parent/"manifest.json"
    audit=read(manifest)
    history_end=audit["through"]
    config=Path("config/flexed_v8_mobile_%02d.json"%history_end)
    cfg=read(config)
    policy=cfg["policy"]
    if (not policy.get("guarded_detail_route") or h["sources"].get(str(manifest))!=digest(manifest)
            or any(digest(Path(f))!=v for mapping in
                   [h["sources"],audit["programs"],audit["earlier"],audit["stages"]] for f,v in mapping.items())
            or not checked(h,tuple("S%d"%i for i in range(1,7)),policy)
            or any(not q["layout"].startswith("row-dev") or int(q["layout"][7:])>history_end
                   for q in h["online_pair_trials"]+h["read_pairs"])):
        raise ValueError("Unregistered clocks, changed source, wrong scope or out-of-cut attempt")
    old={k:v for k,v in h.items() if k!="online_pair_trials"}
    regimes=[("no-live-risk","flexed",old,policy),("experience","flexed",h,policy),
             ("fixed-separate","without-history",h,dict(policy,fixed_separate=True)),
             ("fixed-fewest","without-history",h,policy)]
    rows=[]
    for i,j in combinations(range(1,7),2):
        for variant,method,history,opt in regimes:
            r=exercise(history,opt,first=i,last=j,method=method)
            results=[e for e in r["events"] if e["event"]=="detail-choice"]
            if len(results)>1:
                raise ValueError("Repeated choice in the no-omission control")
            choice=results[0] if results else {}
            price=choice.get("value") or {}
            rows.append(dict(first=i,last=j,policy=variant,paired=r["paired"],complete=r["complete"],
                    violation=r["violation"],steps=r["route"],asks=r["questions"],sends=r["calls"],
                    observed=r["observed"],deferred=r["deferred"],stages=r["stages"],answers=r["answers"],
                    fields=r["fields"],overhead_ms=r["overhead_ms"],at=choice.get("at"),
                    via=choice.get("via"),why=choice.get("why") or next((e["why"] for e in r["events"]
                        if e["event"]=="detail-route-declined"),"no-candidate"),
                    timing_gain_s=price.get("timing_gain_s"),gain_s=price.get("gain_s"),
                    charged_leg_s=price.get("body_s"),risk_delta=price.get("risk_delta")))
    clocks=residuals(h)
    goals=read(BASE/cfg["id"]/"registration.json")["goals"]
    return dict(script=digest(Path(__file__)),history=digest(path),config=digest(config),through=history_end,
            blind=blind_decisions(rows,clocks,h,policy,goals),
            clocks=clocks,contrasts=compare_stages(rows,clocks,h,policy),
            inputs={str(p):digest(p) for p in sorted(Path("research/flexed_v8").glob("*.py"))},
            support=live_support(h,policy["min_rows"]),runs=rows,scope="Synthetic six-device loop using "
            "past development clocks only. All 15 possible pairs. No empirical success or counterfactual score.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--legacy",action="store_true",help="Preserve the behavior seen before the consent fix")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--forecast",type=Path,help="Sealed ordinary history for a local policy contrast")
    args=p.parse_args()
    if args.forecast:
        if args.legacy:
            p.error("The paired forecast requires the corrected authority checks")
        result=forecast(args.forecast)
        write(args.out,result)
        print(result["support"])
        print(Counter((r["policy"],r["complete"],r["violation"],r["why"],r["paired"]) for r in result["runs"]))
        raise SystemExit(0)
    result=compare(not args.legacy)
    write(args.out,result)
    for r in result["runs"][:10]:
        print(r["case"],r["complete"],r["paired"],r["after_withdrawal"],r["violation"])
    print(Counter((r["method"],r["complete"],r["violation"],r["paired"]) for r in result["runs"]))
