"""Controlled V8 tests on measured flight times. Zero inference or simulator calls.

No model answers are inferred from counterfactual pictures. Action clocks and
a synthetic gate stream are inputs to this discrete-event mechanism test.
"""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from research.flexed_v8.history import percentile,digest
from research.flexed_v8.mobile import Costs, State, select, certificate, shell, detail
from research.flexed_v8.referee import read,lines
from research.flexed_v8.schedule import metrics
from scripts.flexed_v8_diagnostics import write


ROOT=Path("outputs/flexed-v8")
CFG=Path("config/flexed_v8_mobile_02.json")
ROLES=("common","prefetch","without-early","without-defer","without-history","flexed")


def explicit(state,target,opts,positive):
    """Independent expansion of the fixed fallback used by certificate().

    One recovery reserve, a single model slot, one vehicle and a final
    delivery. Enumerating all latent readings is offline only.
    """
    remaining=state.work()
    if (not state.shutter or state.at not in remaining or target not in remaining
            or target==state.at or target=="H"):
        return None
    move,ask,pic,home,check=(opts[k+"_bound"] for k in ("move","service","photo","home","check"))
    t=max(ask-state.age,move+pic)+check
    flight=move
    sends=0
    def add(commands):
        nonlocal t,flight,sends
        for kind in commands:
            if kind=="m":
                flight+=move
                t+=move
            elif kind=="h":
                flight+=home
                t+=home
            elif kind=="p":
                t+=pic
            elif kind=="a":
                t+=ask
                sends+=1
            elif kind=="c":
                t+=check
    order=[state.at,target]+[k for k in remaining if k not in (state.at,target)]
    for i,k in enumerate(order):
        if i==1:
            add("ac")
        elif i>1:
            add("mpac")
        if k in positive:
            add("mpacmc")
    add("mpacm")
    add("hpac")
    return t,flight,sends


def resource_audit(opts,costs):
    cases=[]
    sites=("S1","S2","S3")
    reference=State(sites,{},"S1",0.,540.,8,2,160.)
    for flags in ((),("S1",),("S1","S2")):
        facts={k:True for k in flags}
        s=replace(reference,at=sites[len(flags)],facts=facts)
        target=next(k for k in s.work() if k!=s.at)
        pending=[k for k in s.work() if k[0]=="S"]
        alternatives=[explicit(s,target,opts,tuple(k for k,b in zip(pending,bits) if b))
                      for bits in product((False,True),repeat=len(pending))]
        maxima=tuple(map(max,zip(*alternatives)))
        solo=[explicit(s,target,opts,(k,)) for k in pending]
        for deadline,flight,slots in product((maxima[0]-1,maxima[0],maxima[0]+1,540.),
                                            (maxima[1]-1,maxima[1],160.),(4,5,6,7,8)):
            u=replace(s,remaining=deadline,motion_left=flight,sends=slots)
            proof=certificate(u,target,costs,opts)
            def feasible(path):
                a,b,c=path
                return a<=deadline and b<=flight and c<=slots
            full=all(map(feasible,alternatives))
            separate=all(map(feasible,solo))
            cases.append(dict(open=len(pending),at=s.at,target=target,all_bounds=maxima,
                    slots=slots,time=deadline,motion=flight,generic=full,independent=separate,
                    joint=proof["ok"],reason=proof["why"]))
    return dict(rows=cases,count=len(cases),reference="all outcome expansions of the same causal fallback, not optimal routing",
                viable=sum(c["generic"] for c in cases),
                missed=sum(c["generic"] and not c["joint"] for c in cases),
                unsafe=sum(not c["generic"] and c["joint"] for c in cases),
                separate_errors=sum(not c["generic"] and c["independent"] for c in cases))


def simulate(method,costs,cfg,faults,service,decisions,entry,compute,site_count=3,verified_finish=False):
    """Reactive serial sensing, with at most one early move per busy service.

    The decision key and state contain no unrevealed faults or current service
    length. The simulator alone sees these when processing the reply.
    """
    order=tuple("S%d"%(i+1) for i in range(site_count))
    at="H"
    facts={}
    t=0.
    spans=[]
    shots=median(costs.shots)
    flight=0.
    calls=0
    selected=[]
    actions=[]
    receipts=[]
    def go(k,begin):
        nonlocal flight,at
        if k.startswith("D") and facts.get(shell(k)) is not True:
            raise AssertionError("Premature conditional close-up")
        if k==at:
            return begin
        leg=costs.travel(at,k)
        start=begin
        begin+=leg
        flight+=leg
        spans.append((start,begin,"move",k))
        actions.append(k)
        if k!="H":
            spans.append((begin,begin+shots,"photo",k))
            begin+=shots
        at=k
        return begin
    spans.append((0.,shots,"photo","H"))
    spans.append((shots,shots+entry,"model","entry"))
    calls+=1
    t=go("S1",shots+entry)
    while True:
        current=at
        calls+=1
        # The selector is called before consulting any simulated terminal event.
        state=State(order,dict(facts),current,0.,cfg["deadline"]-t,cfg["per_arm"]-calls,
                    min(4,calls),cfg["motion_budget"]-flight,verified_finish=verified_finish)
        if current not in state.work():
            raise AssertionError("Scripted actor attempted a settled check")
        key=(method,verified_finish,current,tuple(sorted(facts.items())),round(state.remaining,6),state.sends,
             round(state.motion_left,6))
        if key not in decisions:
            q=select(state,costs,cfg["policy"],method)
            decisions[key]=q
            compute.append(q["compute_s"])
        q=decisions[key]
        selected.append(q["selected"])
        # Use the entire declared calculation allowance for any intervention.
        delay=cfg["policy"]["compute_ms"]/1000.
        moving=q["selected"]!="wait" and service>delay
        future=go(q["target"],t+delay) if moving else t
        spans.append((t,t+service,"model",current))
        t=max(future,t+service)
        facts[current]=(current in faults) if current.startswith("S") else "synthetic-read"
        receipts.append(current)
        unpaid=replace(state,facts=facts).work()
        if not unpaid:
            break
        immediate=(current.startswith("S") and facts[current] is True)
        if immediate and ((moving and q["selected"]=="backtrack") or not moving):
            t=go(detail(current),t)
        elif not moving:
            t=go(unpaid[0],t)
        if calls>cfg["per_arm"]+1:
            raise AssertionError("Unexpected decision cycle")
    if any(k not in facts or (facts[k] and detail(k) not in facts) for k in order):
        raise AssertionError("Missed coverage")
    t=go("H",t)
    ok=t<=cfg["deadline"] and calls<=cfg["per_arm"] and flight<=cfg["motion_budget"]
    return dict(method=method,conditions=sorted(faults),seconds_per_read=service,
                elapsed=t,restricted=t if ok else cfg["deadline"],passed=ok,route=actions,
                received=receipts,decisions=selected,**metrics(spans))


def clocks():
    history=read(ROOT/"row-history-01.json")
    goals=lines(ROOT/"row-cal02/simulation/private/robot/flight.jsonl")[0]["goals"]
    return history,Costs(goals,history)


def study(cfg,history,costs):
    audit=resource_audit(cfg["policy"],costs)
    if audit["unsafe"] or audit["missed"]:
        raise ValueError("Joint feasibility disagrees with explicit outcome expansion")
    valid=[r["duration"] for r in history["service"] if r["ok"] and r["phase"]=="continuation"]
    levels=[percentile(valid,f) for f in (.1,.5,.9)]
    entry=median(r["duration"] for r in history["service"] if r["ok"] and r["phase"]=="entry")
    cache={}
    compute=[]
    rows=[]
    for bits in product((False,True),repeat=3):
        faults=tuple("S%d"%(i+1) for i,b in enumerate(bits) if b)
        for service in levels:
            for method in ROLES:
                rows.append(simulate(method,costs,cfg,faults,service,cache,entry,compute))
    table={}
    focus=[r for r in rows if r["method"]=="flexed"]
    for method in ROLES:
        ours=[r for r in rows if r["method"]==method]
        deltas=[a["restricted"]-b["restricted"] for a,b in zip(ours,focus)]
        if any((a["conditions"],a["seconds_per_read"])!=(b["conditions"],b["seconds_per_read"])
               for a,b in zip(ours,focus)):
            raise ValueError("Unmatched trace")
        table[method]=dict(count=len(ours),successes=sum(q["passed"] for q in ours),
                  mean_cost=mean(q["restricted"] for q in ours),mean_wait=mean(q["wait_s"] for q in ours),
                  flexed_win_tie_loss=[sum(v>.001 for v in deltas),sum(abs(v)<=.001 for v in deltas),
                                      sum(v<-.001 for v in deltas)])
    return dict(interpretation="Discrete synthetic returns under three prior latency levels. No simulator renders, GPT requests or efficacy claims.",
                audit=audit,levels=levels,entry=entry,table=table,rows=rows,
                n_decisions=len(cache),cost_ms=[1000*t for t in compute])


def main():
    ap=ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--config",type=Path,default=CFG)
    args=ap.parse_args()
    h,c=clocks()
    result=study(read(args.config),h,c)
    result.update(program=digest(Path(__file__)),policy=digest(Path("research/flexed_v8/mobile.py")),
                  config=digest(args.config),history=digest(ROOT/"row-history-01.json"))
    write(args.out,result)
    print({k:v for k,v in result["audit"].items() if k!="rows"})
    print(result["levels"])
    for k,v in result["table"].items():
        print(k,v)


if __name__=="__main__":
    main()
