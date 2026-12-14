"""Recreate the eligible two-visit cuts with only pre-cut sealed observations.

The live controller receives no future time or direction from this audit.
The full cut uses archived pictures and replies until first divergence.
The 30 x 2 hypothetical positions are separate mechanism controls.
"""
from argparse import ArgumentParser
from pathlib import Path

from research.flexed_v8 import clock_support
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read
from research.flexed_v8.landed_order import choose
from research.flexed_v8.mobile import State
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_choice_points import available
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_pair_stress import annotate
from scripts.flexed_v8_policy_effect import grid,before
from scripts.flexed_v8_landing_replay import compare
from scripts.flexed_v8_double_reads import clocks

ORDER=tuple("S%d"%x for x in range(1,7))


def compile_sources(path,cut):
    h=read(path)
    if (not cut.startswith("row-dev") or any(
           "row-pressure" in str(k) or any(part.startswith("row-dev") and part[7:].isdigit()
                and int(part[7:])>=int(cut[7:]) for part in Path(k).parts)
                   for k in h["sources"])
            or any(not r["layout"].startswith("row-dev") or r["layout"]>=cut for r in h["read_pairs"])):
        raise ValueError("Out-of-cut observations")
    h["read_pairs"]=annotate(h)
    if not clock_support.checked(h,ORDER,{"service_bound":48.}):
        raise ValueError("Unverified comparable records")
    for f in (path,Path(__file__),Path("scripts/flexed_v8_pair_stress.py")):
        h["sources"][str(f)]=digest(f)
    return h


def archive(before17):
    results={}
    for group in ("row-dev17","row-dev18"):
        folder=BASE/group
        reg=read(folder/"registration.json")
        cfg=reg["config"]
        old=Path(cfg["history"])
        if digest(old)!=reg["files"][str(old)]:
            raise ValueError("Changed input prior")
        if group=="row-dev17" and read(before17)!=clocks(old):
            raise ValueError("Changed first pair source")
        path=before17 if group=="row-dev17" else old
        h=compile_sources(path,group)
        goals=dict(reg["goals"],H=dict(x=-6.,y=-3.,z=1.2,yaw=.74))
        opt=dict(cfg["policy"],pair_read_clocks=True,price_future_order=True,
                uniform_pair_policy=True,price_directed_parts=True)
        guarded=dict(opt,safe_pair_evidence=True)
        outcome=dict(history=digest(path),registry=digest(folder/"registration.json"),grids={})
        for at in ("S4","S6"):
            earlier=grid(goals,h,opt,at)
            current=grid(goals,h,guarded,at)
            changed=[]
            for a,b in zip(earlier["rows"],current["rows"]):
                first=a["suggestion"]
                x=a["chosen"]["both"]
                y=b["chosen"]["both"]
                if (first!=b["suggestion"] or a["sites"]!=b["sites"]
                    or (y!=x and y!=first)):
                    raise ValueError("Unexpected new movement")
                if x!=y:
                    changed.append(dict(sites=a["sites"],issued=first,old=x,new=y))
            s=State(ORDER,{k:k in ("S3","S6") for k in ORDER},at,0.,683.,11,4,212.)
            outcome["grids"][at]=dict(earlier=earlier,current=current,changes=changed,
                 focus=choose(s,"D3",goals,h,guarded,"flexed"))
        if group=="row-dev17":
            ep=folder/"without-history"
            cut=available(ep)
            if (cut["reason"]!="authorized" or cut["actual_at"]!="S4" or not cut["same_grant"]
                    or cut["suggested"]!="D3" or cut["call"]!=3):
                raise ValueError("Changed archived suggestion")
            outcome["branch"]=compare(ep,dict(cfg,policy=guarded),h,"paired",cut)
        else:
            outcome["cuts"]=[before(folder/k,h,guarded) for k in cfg["order"]
                         if k not in ("original","typefly","srdrone")]
        results[group]=outcome
    return dict(results=results,scope="Development only. Same input replay or hypothetical choices, "
        "never a new call, a new flight, or an observed alternative score.",programs={str(f):digest(f)
        for f in (Path(__file__),Path(clock_support.__file__),Path("research/flexed_v8/landed_order.py"),
                  Path("research/flexed_v8/paired_return.py"))})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("prior",type=Path)
    p.add_argument("--before",help="Attach prior observation metadata for this later development trial")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.before:
        history=compile_sources(a.prior,a.before)
        write(a.out,history)
        print(digest(a.out),len(history["read_pairs"]))
    else:
        result=archive(a.prior)
        write(a.out,result)
        for group,z in result["results"].items():
            for at,g in z["grids"].items():
                q=g["focus"]["price"]
                print(group,at,g["changes"],q.get("support",q["why"]),q.get("gain_s"))
            if "branch" in z:
                v=z["branch"]
                print(v["calls"],v["same_report"],v["answer"]["selected"],v["answer"]["local_s"])
            for r in z.get("cuts",()):
                print(r["method"],r["reason"],r.get("decision",{}).get("chosen",{}).get("both"))
