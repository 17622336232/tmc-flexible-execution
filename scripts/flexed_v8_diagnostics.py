"""Offline only. Authors' examples, independent order oracle and historical sensitivity."""
import argparse
from collections import Counter
from dataclasses import asdict,replace
from hashlib import sha256
from itertools import permutations
import json
from math import isfinite
from pathlib import Path
from statistics import mean,median
from time import perf_counter,process_time
import resource

from research.flexed_v8.experience import Sample, Price, choose, survival, empirical, windows
from research.flexed_v8.history import extract, summarize, stats, digest
from research.flexed_v8.oracle import enumerate_suffix, revelation_game
from research.flexed_v8.schedule import (itinerary,Scenario,Route,Camera,route_options,
    camera_proof,prefixes,metrics)


def write(path,x):
    with path.open("x",encoding="utf8") as f:
        json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write("\n")


def audit_cases():
    cases=[]
    for name,opts in [
        ("reference",{}),("mutually-exclusive",dict(exclusive=True)),("no-advance",dict(early=())),
        ("missing-answered",dict(uncertain=True,repair=1,max_sends=4)),
        ("reserve-and-hold",dict(max_energy=13,hold=.2,reserve=1)),
        ("dispatch-slack",dict(setup=.02))]:
        for deadline in (13,14,16,19):
            spec=Camera(deadline=deadline,**opts)
            # Independent candidate set, includes positions denied by policy.
            universe=[()] + [p for n in (1,2) for p in permutations(range(2),n)]
            generated=list(prefixes(spec))
            for pre in universe:
                possible=enumerate_suffix(spec,pre)
                full=camera_proof(spec,pre) if pre in generated else None
                separate=camera_proof(spec,pre,joint=False) if pre in generated else None
                cases.append(dict(group=name,deadline=deadline,prefix=list(pre),generated=pre in generated,
                    oracle=possible<=deadline,oracle_bound=possible if isfinite(possible) else None,
                    joint=bool(full and full.admitted), independent=bool(separate and separate.admitted),
                    bound=full.bound if full and isfinite(full.bound) else None,
                    rejected=full.reason if full else "permission"))
    def tally(k):
        return dict(true_accept=sum(x["oracle"] and x[k] for x in cases),
                    false_accept=sum(not x["oracle"] and x[k] for x in cases),
                    false_reject=sum(x["oracle"] and not x[k] for x in cases),
                    correct_reject=sum(not x["oracle"] and not x[k] for x in cases))
    return dict(contexts=len(set((r['group'],r['deadline']) for r in cases)),positions=len(cases),
                missing_legal=sum(not r["generated"] and r["oracle"] for r in cases),
                joint=tally("joint"),independent=tally("independent"),
                same_history_game=revelation_game()),cases


def distribution(p,u=.04,x=None):
    """Weights are input assumptions from the worked example, never observations."""
    long_pos=.5*p if x is None else x
    for t,pos in [(5,p-long_pos),(10,long_pos)]:
        for y,r,w in (("negative","",.5-pos-u/2),("positive","",pos),
                      ("unknown","negative",u/4),("unknown","positive",u/4)):
            if w>0:
                yield Sample(str(t)+y+r,"example",t,(y,r),weight=w)


def price_route(q,e=0.):
    def evaluate(mode,s):
        if s.status!="complete":
            return Price.unknown(q.horizon)
        y,r = s.outcome
        return Price.from_run(itinerary(mode,Scenario(s.duration-e,y,r),q))
    return evaluate


def compare(q,group,e=0.,options=("W","G","P"),margin=0.):
    price=price_route(q,e)
    choice=choose("W",options,{"joint":group},price,margin=margin)
    result={}
    for k in options:
        r=[(s.weight,itinerary(k,Scenario(s.duration-e,*s.outcome),q)) for s in group]
        total=sum(w for w,_ in r)
        result[k]={"cost_s":sum(w*t.cost for w,t in r)/total,
                   "failure":sum(w*t.fail for w,t in r)/total,
                   "calls":sum(w*metrics(t.spans)["calls"] for w,t in r)/total,
                   "blocking_s":sum(w*metrics(t.spans)["wait_s"] for w,t in r)/total}
    return {"choice":choice,"by_mode":result}


def appendix():
    dev=[]
    for p in (.05,.60,.11):
        for x in ((0.,.055,.11) if p==.11 else (None,)):
            history=list(distribution(p,x=x))
            q=Route()
            row=compare(q,history)
            row.update(p=p,x=x,without_advance=compare(q,history,options=("W","G"))["choice"]["selected"],
                       without_defer=compare(q,history,options=("W","P"))["choice"]["selected"])
            row["P_minus_G_s"]=row["by_mode"]["P"]["cost_s"]-row["by_mode"]["G"]["cost_s"]
            dev.append(row)
    return dict(rows=dev,deadline21=route_options(route=Route(horizon=21)),
                given_assumptions="Appendix B, illustrative costs from pending request to delivery only.")


def history_sensitivity(audit):
    """Chronological holdout. Rehydrate timing and observed threshold crossings only.

    An episode's first explicit crack return supplies an observable joint
    outcome and elapsed service, not an independent defect-rate observation.
    A is a two-station simulator, not a counterfactual replay of those tasks.
    """
    ordered=sorted(audit["requests"],key=lambda r:r["terminal_at"])
    streams={}
    for field in ("cracked","visible","blocked"):
        episodes={}
        for r in ordered:
            if r["status"]!="complete" or r["phase"]!="native":
                continue
            values=[v for f,v in r["fields"] if f==field]
            if not values or "unknown" in values:
                continue
            y="positive" if "positive" in values else "negative"
            episodes.setdefault(r["file"],Sample(r["key"],str(r["block"]),r["seconds"],(y,""),
                                                  completed=r["terminal_at"]))
        samples=list(episodes.values())
        cut=2*len(samples)//3
        if cut<4:
            continue
        # Whole time blocks, no service block straddles the cut.
        boundary=samples[cut].block
        train=[r for r in samples if r.block<boundary]
        test=[r for r in samples if r.block>=boundary]
        if not train or not test:
            continue
        conditions=[]
        for e in (0,10,20):
            support,unknown=survival(train,e)
            held,_=survival(test,e)
            if not held:
                continue
            g=windows(support)
            q=Route(horizon=150)
            decision=choose("W","WGP",g,price_route(q,e),margin=.10)
            observed=compare(q,held,e)["by_mode"]
            conditions.append(dict(elapsed=e,train=len(support),test=len(held),unknown=len(unknown),
                pr_positive_received_within_10s=empirical(support,e,10).get(("positive",""),0.) if support else None,
                selected=decision,held_out=observed,
                held_cost_s=observed[decision["selected"]]["cost_s"]))
        streams[field]=dict(first_returns=len(samples),blocks=len(set(s.block for s in samples)),
                            training_blocks=len(set(s.block for s in train)),outcome=dict(Counter(s.outcome[0] for s in samples)),
                            conditional=conditions)
    # All service attempts including failures, for bounds applicable when the request is still pending.
    distribution_report={}
    for phase in ("native","items"):
        pool=[Sample(r["key"],str(r["block"]),r["seconds"],(r["outcome"],),r["status"])
              for r in ordered if r["phase"]==phase]
        estimates=[]
        for e in (0,10,20,40):
            support,ambiguous=survival(pool,e)
            count=len(support)
            within=sum(s.status=="complete" and s.duration<=e+10 for s in support)
            estimates.append(dict(elapsed=e,known_survivors=count,earlier_censored=len(ambiguous),
                known_return_within_10s=within,
                complete_residual_s=stats(s.duration-e for s in support if s.status=="complete")))
        distribution_report[phase]=estimates
    return dict(simulation_only=True, episode_conditioned_on_visible_return=streams,
                all_service_including_failures=distribution_report,
                limitation="No labels for unreported physical conditions. Route times from the worked example. No medium transfer claim.")


def benchmark(n):
    # CPU, construction/verification, scoring, all branches and selection.
    cpu=process_time()
    wall=perf_counter()
    t=[]
    for i in range(n):
        t0=perf_counter()
        q=Route()
        options=route_options(route=q)
        rows=list(distribution(.05 if i%2==0 else .6))
        choose("W",[m for m,v in options.items() if v["admitted"]],{"example":rows},price_route(q),margin=.1)
        t.append((perf_counter()-t0)*1e3)
    return dict(ms=stats(t),over_25_ms=sum(s>25 for s in t),
                cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,
                process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run(out,with_history,n=300):
    out.mkdir(parents=True,exist_ok=False)
    summary,rows=audit_cases()
    write(out/"oracle.json",rows)
    result={"source":"offline discrete-event simulation only","new_sends":0,"oracle":summary,
            "worked_example":appendix(),"overhead":benchmark(n)}
    if with_history:
        index=extract(["outputs/continuing","outputs/protocol-v2-optimization"])
        write(out/"index.json",index)
        result["historical"]=summarize(index)
        result["sensitivity"]=history_sensitivity(index)
    sources=[Path(__file__),*sorted(Path("research/flexed_v8").glob("*.py"))]
    result["sources"]={str(p.name):digest(p) for p in sources}
    write(out/"summary.json",result)
    print(json.dumps({k:result[k] for k in ("oracle","overhead")},ensure_ascii=False))
    for item in result["worked_example"]["rows"]:
        print(item["p"],item["x"],item["choice"]["selected"],[round(v["cost_s"],5) for v in item["by_mode"].values()])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--history",action="store_true")
    args=p.parse_args()
    run(args.out,args.history)
