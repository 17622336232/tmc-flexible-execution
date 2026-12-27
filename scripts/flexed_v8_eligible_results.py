"""A declared calibration test, a shifted evaluation, and a numerical regression."""
from argparse import ArgumentParser
from pathlib import Path
from collections import defaultdict,Counter
from statistics import mean

from scripts.flexed_v8_witness import original,assignment,lines,digest,key,save
from scripts.flexed_v8_eligible import PHASES,calendar,DUOS,METHODS
from scripts.flexed_v8_design_support import design
from scripts.flexed_v8_branch_results import archive,summaries,seconds
from scripts.flexed_v8_bundle_results import prefix_check
from scripts.flexed_v8_eligible import setups

REVISED="45e3e8e73ce3f41defead459b5f5667a9e7ca5174d46478d5261fb1d81caf88f"


def verified(home):
    conditions,base=original(home)
    path=home/"gate01.jsonl"
    if digest(path)!=REVISED:
        raise ValueError("Wrong alternative")
    rows=lines(path)
    if list(map(key,rows))!=list(assignment(conditions)):
        raise ValueError("Missing comparison")
    panel=dict(base)
    panel.update({key(x):x for x in rows})
    trace={}
    outcome={}
    for k,v in panel.items():
        n,m,f,flip,arm=k
        if v["actual_requests"]:
            raise ValueError("Unexpected service")
        if not v["complete"]:
            continue
        facts=set()
        asked=[]
        for q,c,t,length in v["issued"]:
            kind=calendar(q[-1],flip)
            expected=(DUOS[kind] if len(q)==2 else PHASES[kind][2:] if len(q)>1 else PHASES[kind][:2])
            if (kind!=c or abs(t-expected[1])>1.e-6 or abs(length-expected[0])>1.e-6
                    or facts.intersection(q) or len(set(q))!=len(q)):
                raise ValueError("Different assigned time or repeated observation")
            for view in q:
                if view.startswith("D") and ("S"+view[1:] not in facts or m[int(view[1:])-1]!="1"):
                    raise ValueError("Unreleased request")
            facts.update(q)
            asked.append(q)
        if (asked!=v["observed"] or len(asked)+1!=v["calls"] or not v["reviewed"]
             or v["missing"] or v["thin"] or v["elapsed"]>720 or v["calls"]>14
             or v["legs"][-1]!="H" or v.get("supported")):
            raise ValueError("Unconfirmed result")
        sign=sorted(facts),v.get("reported")
        if outcome.setdefault(k[:-1],sign)!=sign:
            raise ValueError("Different coverage or report")
        if "lookups" in v:
            note=dict(v,arm="automatic",phase=str(flip),mask=m)
            prefix_check(note,{} if v["clipped"] else trace.setdefault(arm,{}))
    for k,v in rows_index(rows).items():
        if k[-1]=="quick":
            panel.setdefault(k[:-1]+("checked",),v)
    return panel


def rows_index(rows):
    return {key(x):x for x in rows}


def averages(panel):
    distributions={n:Counter(w) for n,w in design().items()}
    programs=[x for x in (*METHODS,"quick","checked") if any(k[-1]==x for k in panel)]
    for n in ("all",82,83,85):
        for law in ("design","uniform"):
            for profile in ("all",0,1):
                for version in programs:
                    items={k[:-1]:v for k,v in panel.items() if n in (k[0],"all") and k[-1]==version
                             and profile in ("all",k[3])}
                    measure={}
                    mass=Counter()
                    for k in items:
                        w=distributions[k[0]][k[1]] if law=="design" else 1
                        measure[k]=w
                        mass[k[0]]+=w
                    def expect(fn):
                        return sum(fn(k,v)*measure[k]/mass[k[0]] for k,v in items.items())/len(mass)
                    def diff(policy):
                        return expect(lambda k,v:seconds(panel[k+(policy,)])-seconds(v))
                    def avg(tag):
                        if all(tag in v for v in items.values()):
                            return expect(lambda k,v:v[tag])
                    def highest(tag):
                        if all(tag in v for v in items.values()):
                            return max(v[tag] for k,v in items.items() if measure[k]>0)
                    yield dict(task=n,law=law,clock=profile,policy=version,total=len(items),
                          included=sum(w>0 for w in measure.values()),passed=sum(r["complete"] for r in items.values()),
                          cost=expect(lambda k,r:seconds(r)),move=avg("travel"),wait=avg("wait"),calls=avg("calls"),
                          photos=avg("shots"),attempted=avg("P"),adopted=avg("used"),other=avg("G"),
                          cpu=avg("cpu_ms"),peak=highest("peak_ms"),
                          clips=sum(v.get("clipped",0) for k,v in items.items() if measure[k]>0),
                          vs_original=diff("old"),vs_clock=diff("unconditioned"),vs_filter=diff("eligible"),
                          vs_quick=diff("quick"),vs_srd=diff("srdrone"),vs_tf=diff("typefly"),
                          vs_strong=diff("reverse-srdrone"))


def pairs(panel):
    for record,q in panel.items():
        if record[-1]!="checked":
            continue
        k=record[:-1]
        ref,past,earlier,fast=[panel[k+(name,)] for name in ("unconditioned","old","eligible","quick")]
        def compare(a,b):
            return all(a[t]==b[t] for t in ("legs","calls","shots","pending_actions","observed","P","G","used"))
        yield dict(task=k[0],signal=k[1],other=k[2],flip=k[3],revision=q is not fast,
             gate=(q["last"] or [{}])[0].get("effect"),same_after_reduction=compare(earlier,fast),
             same_after_gate=compare(fast,q),original_timeout=earlier["clipped"],optimized_timeout=fast["clipped"],
             before_peak=earlier["peak_ms"],after_peak=fast["peak_ms"],after_check_peak=q["peak_ms"],
             vs_clock=seconds(ref)-seconds(q),vs_old=seconds(past)-seconds(q),
             gate_gain=seconds(fast)-seconds(q),after_moves=" ".join(q["pending_actions"]),
             applied=q["used"],before=ref["used"],calls=q["calls"])


def previous(old):
    data,*_=archive(old)
    _,_,cover=setups()
    # Verify the chosen full controller and settings are identical to
    # an observed switch arm, not just the resulting action label.
    data["checked"]={k:data[cover[k[0]]][k] for k in data["off"]}
    for r in summaries(data,("off","on","checked","srdrone","typefly","reverse-srdrone")):
        if r["clock"]=="all":
            yield r


def result(home,old,out):
    panel=verified(home)
    rows=list(averages(panel))
    differences=list(pairs(panel))
    earlier=list(previous(old))
    for label,records in (("RESULTS",rows),("PAIR",differences),("PREVIOUS",earlier)):
        save(out,label,records)
    for t in rows:
        if t["task"]=="all" and t["clock"]=="all":
            print(t["law"],t["policy"],round(t["cost"],3),round(t["wait"],3),round(t["calls"],3))
    print("previous",[(r["method"],round(r["capped"],4)) for r in earlier if
                    r["task"]=="all" and r["weight"]=="design"])
    print("difference",[(v["signal"],v["flip"],round(v["gate_gain"],3)) for v in differences
                  if not v["same_after_gate"] or not v["same_after_reduction"]])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("home",type=Path)
    p.add_argument("old",type=Path)
    p.add_argument("out",type=Path)
    opt=p.parse_args()
    result(opt.home,opt.old,opt.out)
