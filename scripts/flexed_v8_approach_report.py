"""Reveal outcomes only after all alternatives have received their own decisions."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from math import fsum
from pathlib import Path
from statistics import mean
from scripts.flexed_v8_approach_choice import (CHOICE,registered,selected,jobs,identity,
                                                lines,digest,k,event)
from scripts.flexed_v8_integrated import save
from scripts.flexed_v8_design_support import population

SEAL="d5779334f06cae6c04c8128f22e37a6bd7cf14615e074e73a068dea3b59774e1"
LABELS=(*CHOICE,"flexed")
ORDER="7aae9653c873fc27162cdaf281ab0d00468a826032478016d534a76456e4519d"


def pivot(r):
    return next(d for d in r["decisions_live"] if event(d))


def load(path):
    if digest(path)!=SEAL:
        raise ValueError("Wrong version")
    rows=lines(path)
    expected=selected()
    if [identity(r) for r in rows]!=list(jobs()):
        raise ValueError("Changed study")
    cells={q:{"flexed":r} for q,r in expected.items()}
    first=defaultdict(set)
    for r in rows:
        a=r["arm"]
        original=expected[k(r)]
        point=pivot(original)
        current=pivot(r)
        history=r["window"]
        if (not r["complete"] or r["actual_requests"] or not history["proof"] or
               r["missing"] or r["thin"] or r["clipped"] or r["legs"][-1]!="H"
               or r["calls"]>14 or r["travel"]>240 or not r["reviewed"] or
               r["elapsed"]>720 or len(r["observed"])!=r["calls"]-1):
            raise ValueError("Unsupported comparison")
        step=point["step"]
        if (current["step"]!=step or history["estimate"]!=point["selected"] or
              not history["observed"]==point["seen"]==current["seen"] or
              point["options"]!=history["offers"] or r["observed"][:step-1]!=original["observed"][:step-1]
              or current["selected"]!="W" and not current["proven"] or
              current["selected"]!=("W" if a=="stay" else CHOICE[a]) and
              (a not in ("arrive","commit") or current["why"]!="changed-or-unavailable"
               or current["selected"]!="W")):
            raise ValueError("Different assignment, pose or decision")
        for d in r["decisions_live"]:
            j=d["step"]-2
            if set(d["seen"])!={s for group in r["observed"][:j] for s in group}:
                raise ValueError("Unobserved fact")
        # Compare first moves at equal information. Never include the last
        # physical answer or the response duration in the signature.
        label=r["camera"],r["task"],a,r["phase"],r["tape"],history["age"],tuple(sorted(current["seen"].items()))
        first[label].add((current["selected"],current["at"],current["why"]))
        cells[k(r)][a]=r
    if any(len(q)>1 for q in first.values()):
        raise ValueError("Unequal action before result")
    if any(set(x)!=set(LABELS) for x in cells.values()):
        raise ValueError("Incomplete pair")
    return cells


def focus(row):
    return row["camera"],row["task"],row.get("tape",0)


def support(cells):
    record=Counter(focus(r) for r in registered())
    valid=Counter(focus(x["flexed"]) for x in cells.values())
    for key,count in record.items():
        v=[x for x in cells.values() if focus(x["flexed"])==key]
        yield dict(camera=key[0],task=key[1],tape=key[2],full=count,competing=valid[key],
              both_depart=sum(pivot(x["arrive"])["selected"]!="W" for x in v),
              local=sum(pivot(x["flexed"])["selected"].startswith("P") for x in v),
              confirmed=sum(pivot(x["flexed"])["selected"].startswith("G") for x in v),
              wait=sum(pivot(x["flexed"])["selected"]=="W" for x in v))


def compare(cells):
    g=defaultdict(list)
    weighting={n:Counter(population(n)) for n in (82,83,85)}
    for key,item in cells.items():
        name,n,m,f,t,i=key
        looks={("raw","all","*"),("design","all","*"),("design",t,"*"),("design","all",m[-1])}
        for view in sorted(looks):
            weight=1 if i or view[0]=="raw" else weighting[n][m]
            g[name,n,i,view].append((weight,item))
    for (name,n,i,(sample,phase,last)),values in g.items():
        for label in LABELS:
            rows=[r[label] for _,r in values]
            def estimate(metric):
                return fsum(w*metric(r[label],r) for w,r in values)/sum(u for u,_ in values)
            data={k:estimate(lambda x,_:x[k]) for k in ("elapsed","wait","travel","shots","calls")}
            yield dict(camera=name,task=n,tape=i,scheme=sample,phase=phase,last=last,arm=label,
               cases=len(values),reviewed=sum(v["reviewed"] for v in rows),**data,
               gain_s=estimate(lambda x,v:v["stay"]["elapsed"]-x["elapsed"]),
               late_veto=sum(pivot(r)["why"]=="changed-or-unavailable" for r in rows),
               departures=sum(pivot(r)["selected"]!="W" for r in rows),
               adopted=sum(r["used"] for r in rows),timely=sum(r["timely"] for r in rows),
               repeat_D=sum(any(k[0]=="D" and r["legs"].count(k)>1 for k in r["legs"]) for r in rows))


def boundaries(cells):
    blocks=defaultdict(list)
    for k,x in cells.items():
        if not k[-1]:
            blocks[k[0],k[1],k[2][:-1]].append((k,x))
    for (camera,n,first),values in sorted(blocks.items()):
        for mode in ("stay","arrive","commit"):
            active={pivot(x["flexed"])["selected"] for k,x in values}
            notes=dict(camera=camera,task=n,prefix=first,arm=mode,
                 trials=len(values),auto=" ".join(sorted(active)),
                 executed=sum(pivot(x[mode])["selected"]!="W" for _,x in values))
            deltas=[]
            for bit in "01":
                subset=[v for key,v in values if key[2][-1]==bit]
                # Positive: doing a pending local check is slower.
                delta=mean(v["photo"]["elapsed"]-v[mode]["elapsed"] for v in subset) if subset else None
                deltas.append(delta)
            a,b=deltas
            point=a/(a-b) if b is not None and a is not None and a*b<0 else None
            if mode!="stay" and notes["executed"]!=len(values):
                point=None
            yield dict(notes,local_cost_if_no=a,local_cost_if_yes=b,crossover=point)


def relabelled(items,cells):
    """All the changed choices were single, already executed interventions."""
    from scripts.flexed_v8_pending_order import labellings
    by={(c,n,t):[] for c,n,_,_,_,t in cells}
    if [tuple(v["key"]) for v in items]!=list(cells):
        raise ValueError("Different label test")
    # 'P+G' is not a measured one-step intervention.
    actions={"W":"stay","P-defer":"photo","G-defer":"arrive","G-defer-known":"commit"}
    for v in items:
        c,n,m,f,stage,t=v["key"]
        slot=cells[tuple(v["key"])]
        point=pivot(slot["flexed"])
        draws=v["reactions"]
        if (v["options"] or v["original"]!=point["selected"] or v["seen"]!=point["seen"] or
                v["original"]!=draws[0]["selected"] or
                any(r["limited"] or r["ms"]>=40 or r["selected"] not in actions for r in draws)
                or [r["index"] for r in draws]!=[i for i,_ in labellings(range(v["blocks"]))]):
            raise ValueError("Unmatched decisions")
        scores={x["selected"]:slot[actions[x["selected"]]]["elapsed"] for x in draws}
        by[c,n,t].append((v,scores))
    for (c,n,t),rows in by.items():
        views=[d for v,s in rows for d in v["reactions"]]
        yield dict(camera=c,task=n,tape=t,cases=len(rows),quotes=len(views),
                   changed=sum(len(s)>1 for v,s in rows),
                   unequal_weight=sum(v["unequal"] for v,s in rows),
                   changed_quotes=sum(d["selected"]!=v["original"] for v,s in rows for d in v["reactions"]),
                   layouts_min=min(v["blocks"] for v,s in rows),layouts_max=max(v["blocks"] for v,s in rows),
                   ms_mean=mean(z["ms"] for z in views),ms_max=max(z["ms"] for z in views),
                   max_supported_spread_s=max(max(s.values())-min(s.values()) for v,s in rows))


def summarize(path,prefix,order=None):
    cells=load(path)
    if order is not None:
        if digest(order)!=ORDER:
            raise ValueError("Different order study")
        save(prefix,"ORDER",relabelled(lines(order),cells))
    for name,items in (("COVERAGE",support(cells)),("COMPARE",compare(cells)),
                       ("THRESHOLDS",boundaries(cells))):
        save(prefix,name,items)
    print(len(cells),"positions",sum(len(v) for v in cells.values()),"including archive")
    for v in compare(cells):
        if (v["scheme"],v["phase"],v["last"],v["tape"])==("design","all","*",0):
            print(v["camera"][:3],v["task"],v["arm"],round(v["elapsed"],3),
                  v["late_veto"],v["adopted"],v["timely"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("prefix",type=Path)
    p.add_argument("--order",type=Path)
    a=p.parse_args()
    summarize(a.path,a.prefix,a.order)
