"""Independent conservative event count for an undo and a licensed return.

This is a proof-model cross-check, not a mission clock. Outcomes include all
last group Boolean assignments, all placements of up to three omitted fields,
independent exposure custody, and any legal first close-up. A deliberate
stress additionally frees all later permutations to show the limit.
"""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import combinations_with_replacement,permutations,product
from pathlib import Path

from research.flexed_v8 import packet_stage
from research.flexed_v8.mobile import State
from research.flexed_v8.referee import read
from research.flexed_v8.history import digest
from scripts.flexed_v8_diagnostics import write

ROW=tuple("S%d"%i for i in range(1,7))
CFG=Path("config/flexed_v8_mobile_16.json")
KEYS=("seconds","motion","sends")


def direct_cost(tasks,missed,travel,camera,model,home,review,*,save=True,parallel=True):
    """Issue the next question only after both its camera and the server.

    A distinct backup of each pending S is paid before the replay. If that
    also fails, the cost of the physical revisit is a normal route element.
    Any further retry consumes a new photo and a fresh model slot.
    """
    unique={k for k in missed if k.startswith("S")}
    repeats=sum(missed.count(k)>=2 for k in unique)
    other=len(missed)-repeats
    new=other-(len(unique) if save else 0)
    t=other*(model+review)+new*(camera+review)
    airborne=0.
    here="S6"
    for i,k in enumerate(tasks):
        diff=abs(int(here[1:])-int(k[1:]))
        legs=diff+int(k[0]=="D") if k!=here else 0
        legs=max(int(k!=here),legs)
        airborne+=legs*travel
        physical=legs*(travel+review)+camera
        if parallel and i>=2 and here[0]=="D" and diff<=1:
            # Overlap with the preceding model event only. Include a full
            # pre-departure allowance. No credit beyond the service wall.
            load=3*(camera+review)+physical
            if load<=model:
                physical=0.
        t+=physical+model+review
        here=k
    return (t+home+camera+model+2*review,airborne+home,len(tasks)+other+1)


def possible(positive,pending):
    ids=tuple("D"+s[1:] for s in positive)
    for n in range(4):
        for missing in combinations_with_replacement(pending+ids,n):
            if any(missing.count(s)>1 for s in pending):
                unpaid=next(k for k in pending if missing.count(k)>1)
            else:
                unpaid=None
            allowed=[d for d in ids if "S"+d[1:] not in missing]
            for start in [None]+allowed:
                todo=[start] if start else []
                for k in reversed(ROW):
                    if k==unpaid:
                        todo.append(k)
                    d="D"+k[1:]
                    if d in ids and d!=start:
                        todo.append(d)
                yield tuple(todo),missing


def independent(facts,pending,opt,save=True,parallel=True):
    args=[opt[k+"_bound"] for k in ("move","photo","service","home","check")]
    loads=[0.]*3
    count=0
    limiting=[None]*3
    for values in product((False,True),repeat=len(pending)):
        actual=dict(facts,**dict(zip(pending,values)))
        positive=tuple(s for s in ROW if actual[s] and "D"+s[1:] not in actual)
        for route,missing in possible(positive,pending):
            amounts=direct_cost(route,missing,*args,save=save,parallel=parallel)
            for k,value in enumerate(amounts):
                if value>loads[k]:
                    loads[k]=value
                    limiting[k]=dict(route=route,omitted=missing)
            count+=1
    return dict(checks=count,maximum=dict(zip(KEYS,loads)),limiting=dict(zip(KEYS,limiting)))


def conditional(opt):
    count=0
    failures=[]
    rows=[]
    carry=dict(seconds=541.25,motion=121.,sends=10)
    # False, confirmed positive still owing, and an ID already read.
    for entry in product((0,1,2),repeat=3):
        if 1 not in entry:
            continue
        facts={k:bool(v) for k,v in zip(ROW,entry)}
        facts.update({"D"+k[1:]:"verified" for k,v in zip(ROW,entry) if v==2})
        target="D"+str(3-entry[::-1].index(1))
        s=State(ROW,facts,"S6",0.,1000.,14,4,300.)
        for save,parallel in ((True,True),(False,True),(True,False)):
            oracle=independent(facts,ROW[3:],opt,save,parallel)
            count+=oracle["checks"]
            def verify(x):
                return packet_stage.capacity(x,target,"S4",opt,carry,backups=save,concurrent=parallel)
            proof=verify(s)
            if any(proof["tail"][k]<oracle["maximum"][k] for k in KEYS):
                failures.append([entry,save,parallel,proof["tail"],oracle["maximum"]])
            limits=dict(remaining=proof["seconds"],sends=proof["sends"]-1,motion_left=proof["motion"])
            reasons=[verify(replace(s,**{k:v}))["why"] for k,v in limits.items()]
            funded=replace(s,remaining=proof["seconds"]+.001,motion_left=proof["motion"]+.001,sends=proof["sends"])
            if reasons!=["time","requests","motion"] or not verify(funded)["ok"]:
                failures.append([entry,save,parallel,reasons])
            rows.append(dict(prefix=entry,save=save,parallel=parallel,oracle=oracle,reserve=proof["tail"],
                             bound={k:proof[k] for k in KEYS}))
    return dict(rows=rows,failures=failures,branches=count,boundary_checks=4*len(rows))


def stress(opt):
    args=[opt[k+"_bound"] for k in ("move","photo","service","home","check")]
    m,p,a,h,c=args
    ids=("D1","D3","D4","D5","D6")
    terminal=max(a,m+c)+c+2*(m+c)
    routes=[]
    for plan in permutations(ids):
        t,f,q=direct_cost(plan,("D1",)*3,*args,parallel=False)
        t+=terminal
        f+=3*m
        routes.append(dict(route=plan,seconds=t,motion=f,sends=q,breach=t>=687 or f>=217 or q>11))
    return dict(count=len(routes),unfunded=sum(v["breach"] for v in routes),
               min_time=min(routes,key=lambda v:v["seconds"]),max_time=max(routes,key=lambda v:v["seconds"]),
               max_motion=max(routes,key=lambda v:v["motion"]))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    opt=read(CFG)["policy"]
    x=conditional(opt)
    x.update(stress=stress(opt),scope="Declared local cost bounds and recovery actions only.",
          program=digest(Path(__file__)),policy=digest(Path(packet_stage.__file__)),config=digest(CFG))
    write(a.out,x)
    print(x["branches"],x["boundary_checks"],len(x["failures"]),x["stress"])
    if x["failures"]:
        raise ValueError("Uncovered scenario")
