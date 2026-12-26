"""Intervene while the final primary judgment is pending. No real requests.

At this boundary the next field is optional or an earlier check is already
authorized. Force only one certified prefix. Roll out the original receiver,
final inspection, any released check, verified arrival and report afterward.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import product
import json
from pathlib import Path
from statistics import mean
from scripts.flexed_v8_window_control import (study,prior,TASKS,POLICIES,Camera,calibrated,designs,
                              mission,masks,snapshots,save_table)
from scripts.flexed_v8_width_distribution import observations,weight,PREVIOUS,SOURCES,GROUPS

PACE={
    "role":dict(local_series=True,local_deadline_s=45.),
    "recent":dict(local_series=True,local_deadline_s=45.,recent_pace=True)
}


def trials(platform,controls=PACE,*,measured=False):
    bank=dict(snapshots())["before-second"]
    for n,clock,phase,tape in designs():
        h=prior(n-7,bank)
        for bits,action in product(masks(n-7),(*POLICIES,*controls)):
            opt=dict(controls.get(action,{}),local_reduction=measured)
            v=mission(n,bits,phase,h,platform,"S4","current" if action in controls else action,
                        tape=tape,extra=opt)
            yield dict(v,method=action,clock=clock)
        print("assessed",n,clock,flush=True)


def check(rows,methods):
    book={(r["group"],r["clock"],r["mask"],r["method"]):r for r in rows}
    want={(n,c,"".join(str(int(x)) for x in b),a)
                      for n,c,_,_ in designs() for b,a in product(masks(n-7),methods)}
    if set(book)!=want or len(rows)!=len(book):
        raise ValueError("Missing or duplicate trial")
    prefixes={}
    for (n,c,m,a),r in book.items():
        base=book[n,c,m,"current"]
        if (not r["complete"] or not r["calls"]<=14 or r["calls"]!=base["calls"]
                or r["travel"]>240 or r["elapsed"]>720
                or r["adopted"]>int(m[3]) or r["sparse"] or r["formula"]
                or set(r["question_order"].split())!=set(base["question_order"].split())
                or a in POLICIES and r["primary_at"]!=base["primary_at"]):
            raise ValueError("Changed support or scope at %r"%((n,c,m,a),))
        key=n,c,m[:3],a
        if prefixes.setdefault(key,r["decisions"])!=r["decisions"]:
            raise ValueError("Noncausal or inconsistent timer at %r"%(key,))
        if a in PACE and r["past_clocks"]!=(0 if c=="no-window" else 4):
            raise ValueError("Incorrect count of positive post-write intervals")
        if c=="no-window" and (r["G"] or r["P"] or r["elapsed"]!=base["elapsed"]):
            raise ValueError("No motion should start before local submission")
    return book


def parts(book,methods,history):
    """Do not overweight the family that has two recorded service tapes."""
    eras={"prior":weight(history,PREVIOUS),"first":weight(history,SOURCES),"second":weight(history,GROUPS)}
    for report in ("observed","artificial"):
        for method in methods:
            data=[(r,book[n,c,m,"current"]) for (n,c,m,a),r in book.items()
                  if (a==method and c.startswith("record")== (report=="observed"))]
            sets={"all":data}
            for n in TASKS:
                sets[str(n)]=[(r,b) for r,b in data if r["group"]==n]
            for i,label in enumerate(("zero","one","many")):
                sets[label]=[(r,b) for r,b in data if min(r["mask"].count("1"),2)==i]
            for era in eras:
                sets[era]=data
            for name,pairs in sets.items():
                weights=Counter(r["group"] for r,b in pairs)
                def mass(v):
                    n=v["group"]
                    if name in eras:
                        w=eras[name][n]
                        return 16*w.count(v["mask"])/(len(w)*weights[n])
                    return 1./weights[n]
                norm=sum(mass(v) for v,b in pairs)
                if abs(norm-len(weights))>1e-6:
                    raise ValueError("Lost layout coverage")
                def avg(f):
                    return round(sum(mass(v)*f(v,b) for v,b in pairs)/norm,6)
                diff=lambda v,b:b["elapsed"]-v["elapsed"]
                supported=[(v,b) for v,b in pairs if mass(v)>0]
                yield dict(panel=report,scenario=name,method=method,positions=len(supported),
                       elapsed_s=avg(lambda v,b:v["elapsed"]),net_s=avg(diff),
                       with_cpu_s=avg(lambda v,b:diff(v,b)+.001*(b["cpu_ms"]-v["cpu_ms"])),
                       wait_s=avg(lambda v,b:v["wait"]),motion_s=avg(lambda v,b:v["travel"]),
                       calls=avg(lambda v,b:v["calls"]),photos=avg(lambda v,b:v["shots"]),
                       changed=avg(lambda v,b:(v["first"],v["second"])!=(b["first"],b["second"])),
                       upfront=avg(lambda v,b:v["first"]=="D4"),timely=avg(lambda v,b:v["local_shot"]),
                       used=avg(lambda v,b:v["adopted"]),faster=avg(lambda v,b:diff(v,b)>.0001),
                       slower=avg(lambda v,b:diff(v,b)<-.0001),expired=sum(v["expired"] for v,b in supported),
                       max_loss_s=round(max(0.,max(-diff(v,b) for v,b in supported)),6))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("table",type=Path)
    p.add_argument("--read",action="store_true")
    p.add_argument("--measured",action="store_true")
    opt=p.parse_args()
    if not opt.read:
        body=calibrated()
        if opt.measured:
            from scripts.flexed_v8_window_clocks import platform
            body=platform()
        with opt.data.open("x",encoding="utf-8") as f:
            for record in trials(body,measured=opt.measured):
                print(json.dumps(dict(record,extended=opt.measured),allow_nan=False),file=f)
    rows=[json.loads(line) for line in opt.data.read_text().splitlines()]
    if any(v.get("extended",False)!=opt.measured for v in rows):
        raise ValueError("Different physical instrument")
    actions=(*POLICIES,*PACE)
    info=check(rows,actions)
    table=list(parts(info,actions,list(observations())))
    save_table(opt.table,table)
    for r in table:
        if r["scenario"]=="all":
            print(*(r[k] for k in ("panel","method","elapsed_s","net_s","faster","slower","used","expired")))
