"""Prepare a signed-history input for V8's existing cost and legality model.

Promote only a whole request class that no longer needs elapsed time
from reservation as a proxy for elapsed time since a completed write.
Predictions and permission are still checked on the live path. This is
a preparation step, not an online data collector or an extra model.
"""
from argparse import ArgumentParser
from collections import Counter
from json import dumps
from itertools import product
from pathlib import Path

from research.flexed_v8.conditional_choice import post_write,reservation_basis
from research.flexed_v8.referee import read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_history_match import FORECAST,readers,sources
from scripts.flexed_v8_material_protocol import controls,trial
from scripts.flexed_v8_release_control import PHASES,masks,run

# One public contract per distinct observation and condition structure.
TEMPLATES=(66,68,69,70,71,72,73)
FACETS=("none","primary","follow","both")


def shape(v):
    return v["field"],v["n"]


def eligible(old,new,opt):
    """Choose a timing basis, without inspecting any simulated outcomes."""
    def inventory(a):
        return Counter(dumps(v,sort_keys=True,allow_nan=False) for v in a)
    if inventory(old)-inventory(new):
        raise ValueError("Changed/missing prior measurement")
    if not opt.get("require_write") or not opt.get("use_older_clocks"):
        return set()
    wanted=set()
    for key in {shape(x) for x in old}:
        exact={v["block"] for v in new if shape(v)==key and post_write(v) is not None}
        if (reservation_basis(old,*key,opt) and not reservation_basis(new,*key,opt)
                and len(exact)>=opt["min_rows"]):
            wanted.add(key)
    return wanted


def upgrade(old,new,opt,*,restrict=None):
    """Any restriction is an ablation. The caller cannot add a chosen key."""
    wanted=eligible(old,new,opt)
    if restrict is not None:
        wanted=wanted & set(restrict)
    if not wanted:
        return old
    return [v for v in old if shape(v) not in wanted]+[v for v in new if shape(v) in wanted]


def banks(n,tags,data):
    field,source=sources(n,tags,data)
    old,complete=source[0][1],source[1][1]
    opt=controls(trial(n))["policy"]
    changed=eligible(old,complete,opt)
    variants={"none":old,"both":upgrade(old,complete,opt)}
    for name in ("primary","follow"):
        variants[name]=upgrade(old,complete,opt,restrict=[
            key for key in changed if (key[0]==field)==(name=="primary")])
    return field,changed,variants


def tasks():
    tags,data=readers(),read(FORECAST)
    for n in TEMPLATES:
        field,changed,variants=banks(n,tags,data)
        if variants["both"]==variants["none"] and changed:
            raise ValueError("No effective new support")
        yield n,field,changed,variants


def summary(n,field,changed,variants):
    res=dict(group=n,primary=field,changed_roles=len(changed),
             changed=" ".join(k+"-"+str(w) for k,w in sorted(changed)))
    for name,rows in variants.items():
        for which in ("layouts","available"):
            res[name+"_"+which]=len({v["block"] for v in rows if v["field"]==field and v["n"]==1
                                  and (which=="layouts" or post_write(v) is not None)})
    return res


def trials(n,banks):
    cfg=trial(n)
    for bits,(duration,write_s) in product(masks(n),PHASES):
        old=None
        cache={}
        for mode in FACETS:
            h=banks[mode]
            key=dumps(h,sort_keys=True)
            if key not in cache:
                events=[]
                v=run(n,bits,duration,"full",dict(read(cfg["history"]),two_views=h),
                      upload=write_s,omit_order=True,examine=events.extend)
                if v["expired"] or write_s==duration and v["G"]+v["P"]:
                    raise ValueError("Timer budget exceeded or unwritten departure")
                cache[key]=v
            sample=cache[key]
            old=old or sample
            if sample["calls"]!=old["calls"]:
                raise ValueError("Changed service count in a timing-only control")
            yield dict(group=n,scenario=sample["case"],service=duration,upload=write_s,facet=mode,
                       seconds=sample["elapsed"],wait=sample["wait"],motion=sample["travel"],
                       calls=sample["calls"],shutters=sample["shots"],cpu_ms=sample["cpu_ms"],
                       P=sample["P"],G=sample["G"],W=sample["W"],unused=sample["unused"],
                       delta_s=round(sample["elapsed"]-old["elapsed"],6))


def joint_price(a,b,options,proposals,later):
    """Keep all historical stress cells. No credit from a missing quote."""
    from math import isfinite
    choice=dict(a)
    for k in ("visits","return_order","target","proof"):
        choice.pop(k,None)
    choice.update(selected="W",delayed=later,why="preserve",scores={},
                  history_choices=(a["selected"],b["selected"]))
    if a["alternatives"]!=b["alternatives"] or any(
            r.get("why")=="calculation-limit" for r in (a,b)):
        return dict(choice,why="unsupported-or-late")
    valid=[]
    for p in proposals:
        name=p.label
        records=[r["scores"].get(name,{}) for r in (a,b)]
        if not all(r["checks"].get(name,{}).get("ok") for r in (a,b)):
            continue
        if not all(all(isfinite(s.get(k,float("inf"))) for k in ("gain_s","risk_delta"))
                   for s in records):
            choice["scores"][name]={"excluded":"unsupported-clock"}
            continue
        gain=min(e["gain_s"] for e in records)
        risk=max(e["risk_delta"] for e in records)
        admitted=risk<=0. and gain>options["margin"] and all(e["accepted"] for e in records)
        choice["scores"][name]=dict(gain_s=gain,risk_delta=risk,accepted=admitted)
        if admitted:
            valid.append((-gain,len(p.visits),name,p))
    if valid:
        pick=min(valid,key=lambda item:item[:3])[-1]
        choice.update(selected=pick.label,why="paired-bound",delayed=pick.later,target=pick.visits[0],
                      visits=pick.visits,proof=choice["checks"][pick.label],return_order=pick.follow)
    return choice


def paired_probe(old):
    """Inject a history alternative into only the offline event experiment.

    At each real dispatch gate the controller already knows the elapsed
    upload of this request. Use it to set the second origin, not to invent
    upload times for any historical row. All safety, expiry and issuance
    checks are made by the existing program under the original shared limit.
    """
    from contextlib import contextmanager
    from copy import copy
    from time import perf_counter
    from unittest.mock import patch
    from research.flexed_v8 import material_execution as worker
    from research.flexed_v8.conditional_choice import candidates,select,role
    original=worker.MaterialWork.quote
    def quote(controller,known,frame,signal,stored=()):
        lag=signal.written_at-signal.sent_at
        def pressure(plan,facts,later,state,schema,costs,opt,age,allowed,**kw):
            start=perf_counter()
            one=select(plan,facts,later,state,schema,costs,opt,age,allowed,**kw)
            if not one["alternatives"] or not one["scores"] or one["why"]=="calculation-limit":
                return one
            job=plan.next(facts,later)
            kind=role(plan,schema,job)
            prior_total=reservation_basis(old,kind,len(job),opt)
            active_total=reservation_basis(costs.prior["two_views"],kind,len(job),opt)
            if prior_total==active_total:
                return one
            if not prior_total or not lag>=0.:
                raise ValueError("Changed time basis")
            other=copy(costs)
            other.prior=dict(costs.prior,two_views=old)
            two=select(plan,facts,later,state,schema,other,opt,age+lag,allowed,**kw)
            routes=[plan.route(facts,w,later) for w in plan.active_bits(facts)]
            programs=candidates(plan,job,facts,routes,allowed,state.at,later,kw.get("stored",()),opt)
            combined=joint_price(one,two,opt,programs,later)
            if perf_counter()>=kw["until"]:
                combined.update(selected="W",delayed=later,why="calculation-limit")
            return dict(combined,compute_s=perf_counter()-start)
        with patch.object(worker,"select",pressure):
            return original(controller,known,frame,signal,stored)
    @contextmanager
    def activation():
        with patch.object(worker.MaterialWork,"quote",quote):
            yield
    return activation()


def paired_trials(n,banks,existing):
    h=dict(read(trial(n)["history"]),two_views=banks["both"])
    for bits,(duration,upload) in product(masks(n),PHASES):
        events=[]
        with paired_probe(banks["none"]):
            v=run(n,bits,duration,"full",h,upload=upload,omit_order=True,examine=events.extend)
        prior,updated=[next(r for r in existing if r["group"]==n and r["facet"]==label
                            and (r["service"],r["upload"],r["scenario"])==(duration,upload,v["case"]))
                       for label in ("none","both")]
        steps=[e for e in events if "history_choices" in e]
        if v["calls"]!=prior["calls"] or duration==upload and v["G"]+v["P"]:
            raise ValueError("Changed task services or departure without a paid window")
        yield dict(group=n,scenario=v["case"],service=duration,upload=upload,checks=len(steps),
                   disagreement=sum(x["history_choices"][0]!=x["history_choices"][1] for x in steps),
                   elapsed=v["elapsed"],wait=v["wait"],motion=v["travel"],calls=v["calls"],shutters=v["shots"],
                   cpu_ms=v["cpu_ms"],expired=v["expired"],P=v["P"],G=v["G"],W=v["W"],
                   original_delta=round(v["elapsed"]-prior["seconds"],6),
                   updated_delta=round(v["elapsed"]-updated["seconds"],6))


def main():
    p=ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("--table",type=Path)
    p.add_argument("--roles",type=Path)
    p.add_argument("--pressure-from",type=Path)
    opt=p.parse_args()
    if opt.pressure_from:
        prior=read(opt.pressure_from)
        all_tasks=list(tasks())
        if prior["roles"]!=[summary(*parts) for parts in all_tasks]:
            raise ValueError("Changed role coverage")
        results=[v for n,field,changed,variants in all_tasks if changed
                 for v in paired_trials(n,variants,prior["cells"])]
        write(opt.raw,results)
        if opt.table:
            save_table(opt.table,results)
        print(len(results),sum(r["expired"] for r in results),"decision limits")
        return
    roles=[]
    runs=[]
    for n,field,changed,variants in tasks():
        role=summary(n,field,changed,variants)
        roles.append(role)
        print(n,field,sorted(changed),flush=True)
        if changed:
            runs.extend(trials(n,variants))
    write(opt.raw,dict(roles=roles,cells=runs))
    if opt.table:
        save_table(opt.table,runs)
    if opt.roles:
        save_table(opt.roles,roles)
    print(len(runs))


if __name__=="__main__":
    main()
