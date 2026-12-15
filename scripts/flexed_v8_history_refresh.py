"""Refresh V8 observation clocks from completed development history only.

Never fit an evaluator label. Keep action time, actual transport duration,
returned condition, field width, and the layout block. Do not append an
unopened, amended-away or in-progress flight, even to the test partition.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from csv import DictWriter
from pathlib import Path
from statistics import median,mean

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from research.flexed_v8.mobile import Costs,distance
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_material_protocol import (
    PRIOR,GROUPS,RELATION_GROUPS,STRUCTURED_GROUPS,EXECUTED_SHARED,RECEIPT_GROUPS,OLDER,
    WRITES,PAIRS,OLDER_HASH,WRITE_HASH,PAIR_HASH,trial,ARM,BASE)
from scripts.flexed_v8_mobile_analysis import clock_data
from scripts.flexed_v8_timing_protocol import services

EXTENSION=GROUPS+RELATION_GROUPS+STRUCTURED_GROUPS+EXECUTED_SHARED+RECEIPT_GROUPS
BLOCKS=PRIOR+EXTENSION
SOURCE=WRITES.parent/"rolling-clocks-01.json"


def root(n):
    return BASE/("row-cross%02d"%n)


def block(n):
    return "layout-%02d"%BLOCKS.index(n)


def body_clock(home):
    frames=lines(home/"private/flight/flight.jsonl")
    if frames[0]["event"]!="start":
        raise ValueError("No initial state")
    g=frames[0]["goals"]
    current="H"
    marks=[]
    # Stop at the first physical failure. Its successful prefix and the
    # service failure mass remain part of the observation history.
    stop=min((e["t"] for e in frames if e["event"]=="move_failure"),default=float("inf"))
    elapsed=0.
    for a,b,kind,k in clock_data(home)[1]:
        if b>=stop:
            break
        if not b>a:
            raise ValueError("Invalid span")
        if kind=="photo":
            if elapsed or current!=k:
                raise ValueError("Unfinished path")
            marks.append((current,k,b-a))
            continue
        elapsed+=b-a
        if k.startswith(("via-","home-leg-")):
            continue
        if current==k or k not in g:
            raise ValueError("Invalid public leg")
        marks.append((current,k,elapsed))
        current,elapsed=k,0.
    return g,marks


def physical_history():
    for n in BLOCKS:
        for m in ARM:
            home=root(n)/m
            g,spans=body_clock(home)
            for a,b,t in spans:
                if a!=b:
                    yield dict(block=block(n),roles=a[0]+b[0],meters=distance(g[a],g[b]),seconds=t)


def build():
    regs=[read(root(n)/"registration.json") for n in BLOCKS]
    if (len({r["world"] for r in regs})!=len(BLOCKS)
            or any(r["config"]["order"]!=list(dict.fromkeys(r["config"]["order"]))
                   or set(r["config"]["order"])!=set(ARM) for r in regs)):
        raise ValueError("Repeated layout or wrong portfolio")
    if any(digest(p)!=expected for p,expected in ((WRITES,WRITE_HASH),(PAIRS,PAIR_HASH),(OLDER,OLDER_HASH))):
        raise ValueError("History snapshot changed")
    options=dict(history=BLOCKS,include_search=True,include_equipment=True)
    rows=services(**options,include_writes=True)
    samples=services(**options,paired=True)
    old={block(k) for k in PRIOR}
    if [v for v in rows if v["block"] in old]!=read(WRITES) or [
            v for v in samples if v["block"] in old]!=read(PAIRS):
        raise ValueError("The original pool must remain intact")
    equipment={block(n) for n,r in zip(BLOCKS,regs) if r["config"]["transfer"]["scene"]=="equipment"}
    def partition(data,keep):
        return [r for r in data if (r["block"] in equipment)==keep]
    return dict(other=partition(rows,False),equipment=read(OLDER)+partition(rows,True),
                ordinary_width=partition(samples,False),equipment_width=partition(samples,True),
                legs=list(physical_history()))


def summary(data):
    for k in ("other","equipment","ordinary_width","equipment_width","legs"):
        print(k,len(data[k]),len({e["block"] for e in data[k]}))
    for label in ("other","equipment"):
        rows=data[label]
        for field,size in sorted({(v["field"],v["n"]) for v in rows}):
            c=[v for v in rows if v["field"]==field and v["n"]==size]
            print(field,size,len(c),dict(Counter(v["status"] for v in c)))


def prior_for(data,cut,*,base=False,instruments=False):
    allowed={block(n) for n in (PRIOR if base else BLOCKS[:BLOCKS.index(cut)])}
    def available(row):
        return row["block"].startswith("older-") or row["block"] in allowed
    field="equipment" if instruments else "other"
    return [r for r in data[field] if available(r)]


def motion_errors(data):
    """Test each held action before it updates this flight's state."""
    from scripts.flexed_v8_material_protocol import mission_costs
    for n in EXTENSION:
        cfg=trial(n)
        earlier={block(x) for x in BLOCKS[:BLOCKS.index(n)]}
        fixed={block(x) for x in PRIOR}
        history=mission_costs(cfg,read(cfg["history"]))
        for m in ARM:
            goals,steps=body_clock(root(n)/m)
            old=Costs(goals,history)
            held,rolling=[Costs(goals,dict(history,role_legs=[
                r for r in data["legs"] if r["block"] in permitted])) for permitted in (fixed,earlier)]
            for a,b,s in steps:
                if a!=b:
                    losses=[abs(c.front_duration(a,b,4)-s) for c in (old,held,rolling)]
                    yield dict(group=n,feature=a[0]+b[0],scope="motion",age=0,
                            old=losses[0],fixed=losses[1],fresh=losses[2],
                            supported=int(rolling.role_prediction(a,b) is not None))
                for c in (old,held,rolling):
                    c.update(a,b,s if a!=b else 0.,s if a==b else None)


def forecast(row,old,lag,opt):
    """Use only the observed clock basis, role, rank, write and waiting age."""
    from research.flexed_v8.conditional_choice import support,reservation_basis
    role=row["field"]
    rank=row.get("rank",0)
    total=reservation_basis(old,role,1,opt)
    e=lag+row["write_s"] if total else lag
    prefix={"S%d"%i:False for i in range(1,rank)} if role=="identity_match" else {}
    groups,note=support(None,prefix,("S%d"%max(1,rank),),role,old,e,opt)
    h=groups.get("empirical")
    if not h:
        return {}
    yes=[r.outcome[0] for r in h if r.status=="complete" and len(r.outcome)==1]
    return dict(residual=median(r.duration-e for r in h),
                adverse=mean(r.status!="complete" for r in h),outcomes=yes)


def service_errors(data):
    """Prediction at fixed elapsed ages. One deployment block is held out each time.

    Timing error is in seconds. Brier values concern observed answers or
    terminal failures only. Neither metric estimates physical prevalence.
    Include pre-write failures separately: no at-write decision saw them.
    """
    from scripts.flexed_v8_material_protocol import controls
    from research.flexed_v8.conditional_choice import post_write
    for n in EXTENSION:
        cfg=trial(n)
        setup=controls(cfg)
        options=dict(setup["policy"],use_older_clocks=True,require_write=True)
        camera=setup["inspection"]
        instrument=cfg["transfer"]["scene"]=="equipment"
        frozen=prior_for(data,n,base=True,instruments=instrument)
        rolling=prior_for(data,n,instruments=instrument)
        label="equipment" if instrument else "other"
        for r in data[label]:
            if r["block"]!=block(n) or r["n"]!=1:
                continue
            service=post_write(r)
            def marks(scope,age,x=None,y=None):
                return dict(group=n,feature=r["field"],scope=scope,age=age,old=x,fixed=None,fresh=y,
                            supported=int(x is not None and y is not None))
            if service is None:
                yield marks("before_write",0)
                continue
            for lag in (0.,1.,3.):
                if service<=lag:
                    continue
                p,q=[forecast(r,source,lag,options) for source in (frozen,rolling)]
                actual=service-lag
                yield marks("residual_mae",lag,*[abs(pred["residual"]-actual) if pred else None for pred in (p,q)])
                yield marks("adverse_brier",lag,*[(pred["adverse"]-int(r["status"]!="complete"))**2
                                                   if pred else None for pred in (p,q)])
                name=r["field"]
                if (r["status"]!="complete" or len(r["outcome"])!=1 or name not in
                        ("blocked","identity_match","cracked","box_count") or camera.collective):
                    continue
                test=(camera.matches if name=="box_count" else bool)
                actual=float(test(r["outcome"][0]))
                errors=[(mean(float(test(y)) for y in pred["outcomes"])-actual)**2
                        if pred and pred["outcomes"] else None for pred in (p,q)]
                yield marks("answer_brier",lag,*errors)


def metric_rows(data):
    groups=defaultdict(list)
    for series in (motion_errors(data),service_errors(data)):
        for r in series:
            for k in (r["feature"],"all"):
                groups[r["scope"],r["age"],k].append(r)
    for (scope,age,role),values in sorted(groups.items()):
        paired=[r for r in values if r["old"] is not None and r["fresh"] is not None]
        def average(key):
            xs=[r[key] for r in paired if r[key] is not None]
            return round(mean(xs),7) if xs else None
        yield dict(metric=scope,age=age,role=role,n=len(values),
                   old_n=sum(r["old"] is not None for r in values),
                   fresh_n=sum(r["fresh"] is not None for r in values),paired=len(paired),
                   with_matching_history=sum(r["supported"] for r in values),
                   old=average("old"),role_fixed=average("fixed"),new=average("fresh"))


def export(rows,path):
    if path:
        with path.open("x",newline="") as f:
            writer=DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for row in rows:
        if row["role"]=="all":
            print(*row.values())


def weight_scores(data):
    """What changes if each old layout has the same mass before observing age?"""
    from research.flexed_v8.conditional_choice import support,post_write,reservation_basis
    from scripts.flexed_v8_material_protocol import controls
    cells=defaultdict(list)
    for n in EXTENSION:
        cfg=trial(n)
        setup=controls(cfg)
        sensor=setup["inspection"]
        if sensor.collective:
            continue
        equipment=cfg["transfer"]["scene"]=="equipment"
        for r in data["equipment" if equipment else "other"]:
            name=r["field"]
            if (r["block"]!=block(n) or r["n"]!=1 or r["status"]!="complete" or name not in
                    ("cracked","blocked","box_count","identity_match")):
                continue
            sign=sensor.matches if name=="box_count" else bool
            observed=sign(r["outcome"][0])
            for lag in (0.,1.,3.):
                if post_write(r) is None or post_write(r)<=lag:
                    continue
                errors=[]
                for source in (True,False):
                    old=prior_for(data,n,base=source,instruments=equipment)
                    for balanced in (False,True):
                        opt=dict(setup["policy"],require_write=True,use_older_clocks=True,balance_layouts=balanced)
                        age=lag+(r["write_s"] if reservation_basis(old,name,1,opt) else 0.)
                        index=max(1,r["rank"])
                        prefix={"S%d"%i:False for i in range(1,index)}
                        groups,_=support(None,prefix,("S%d"%index,),name,old,age,opt)
                        included=[(v.weight,sign(v.outcome[0])) for v in groups.get("empirical",())
                                  if v.status=="complete" and len(v.outcome)==1]
                        if not included:
                            continue
                        p=sum(w*x for w,x in included)/sum(w for w,x in included)
                        errors.append((p-observed)**2)
                if len(errors)==4:
                    for key in (name,"all"):
                        cells[lag,key].append(errors)
    for (lag,k),rows in sorted(cells.items()):
        means=[round(mean(column),7) for column in zip(*rows)]
        yield dict(age=lag,field=k,n=len(rows),frozen=means[0],frozen_equal=means[1],
                   expanding=means[2],expanding_equal=means[3])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--table",type=Path)
    p.add_argument("--weights",type=Path)
    args=p.parse_args()
    if args.freeze:
        data=build()
        if SOURCE.exists():
            if data!=read(SOURCE):
                raise ValueError("Conflicting prior")
        else:
            write(SOURCE,data)
    summary(read(SOURCE))
    print(digest(SOURCE))
    export(list(metric_rows(read(SOURCE))),args.table)
    if args.weights:
        rows=list(weight_scores(read(SOURCE)))
        with args.weights.open("x",newline="") as f:
            writer=DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
