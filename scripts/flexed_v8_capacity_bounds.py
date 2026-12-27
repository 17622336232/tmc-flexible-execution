"""A time bound over legal two-stage programs, separate from learned prices.

Only the evaluator sees complete masks and assigned service clocks. It can
measure the value of information but does not choose a control for deployment.
"""
from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import ceil
from pathlib import Path
from statistics import mean,median
from research.flexed_v8.capacity_cost import Job,RowClock,Service,head,choices,evaluate
from research.flexed_v8.inspection import stations
from research.flexed_v8.mobile import distance
from scripts.flexed_v8_capacity_history import SIX,LOCK,ROOT,NAMES,lines,sealed,save,digest
from scripts.flexed_v8_body_history import events
from scripts.flexed_v8_handoff_clocks import augmented
from scripts.flexed_v8_stage_control import PHASES
from scripts.flexed_v8_scalar_control import DUOS

KINDS=("W","P","G","separate","combine")
SCENES=("campus","equipment","warehouse")
STUDIES=tuple((s,early,False) for s in SCENES for early in (False,True))+(("warehouse",False,True),)


def goals(scene,count=6):
    return dict(stations(scene,count),H=dict(x=-6.,y=-3.,z=1.2,yaw=.74))


@lru_cache(None)
def records():
    if digest(Path("docs/FLEXED_V8_CAPACITY_PROTOCOL.md"))!=LOCK:
        raise ValueError("Protocol changed")
    result=[]
    for row in augmented():
        a,b,s=row["source"],row["target"],row["scene"]
        p=goals(s,4)
        result.append((s,4,a,b,distance(p[a],p[b]),row["median_s"]))
    observed=defaultdict(lambda:defaultdict(list))
    for n,m in product(range(4,21),NAMES):
        rows=lines(sealed(ROOT/("row-dev%02d"%n)/m,"private/flight/flight.jsonl"))
        for kind,a,b,elapsed,_ in events(rows,goals("equipment")):
            observed[a,b][n].append(elapsed)
    p=goals("equipment")
    for (a,b),groups in observed.items():
        result.append(("equipment",6,a,b,distance(p[a],p[b]),median(median(x) for x in groups.values())))
    return tuple(result)


def design(scene):
    p=goals(scene)
    # Use measured six-site clocks where present. Else use a median
    # residual per ordinary hop from movements available before this task.
    # An unobserved leg is an estimate, never a new flight measurement.
    rows=[(n,a,b,d,t) for s,n,a,b,d,t in records() if scene==s]
    def hops(d):
        return max(1,ceil(d/5.))
    delay=median((t-d)/hops(d) for n,a,b,d,t in rows if a!=b)
    direct={(a,b):t for n,a,b,d,t in rows if n==6}
    out=[]
    for a,b in product(p,p):
        length=distance(p[a],p[b])
        src="same-six"
        value=direct.get((a,b))
        if value is None:
            nearby=[t for n,x,y,d,t in rows if a[0]==x[0] and b[0]==y[0] and abs(d-length)<.01]
            if nearby:
                src="translated"
                value=median(nearby)
            elif a==b:
                src="shutter"
                value=median(t for n,x,y,d,t in rows if x==y)
            else:
                src="distance"
                value=length+delay*hops(length)
        out.append(dict(scene=scene,kind="photo" if a==b else "move",origin=a,target=b,
                        length=length,t=value,basis=src,launch=(a!=b and b!="H" and length<=5.)))
    return out


@lru_cache(None)
def geometry(scene):
    return tuple(design(scene))


def services(phase):
    one,up,many,setup=PHASES[phase]
    two,delay=DUOS[phase]
    clocks={1:Service(one,up),2:Service(two,delay),3:Service(many,setup),4:Service(many,setup)}
    return {(kind,n):x for kind in ("S","D","DS") for n,x in clocks.items()}


@lru_cache(None)
def calendar(scene,phase):
    g=geometry(scene)
    t={(v["origin"],v["target"]):v["t"] for v in g if v["kind"]=="move"}
    photos={v["origin"]:v["t"] for v in g if v["kind"]=="photo"}
    return RowClock(t,frozenset((v["origin"],v["target"]) for v in g if v["launch"]),
                    photos,services(phase))


def complete_sets(job,profile,lead="G",restore=True):
    start=head(job,profile,lead)
    for bits in product((False,True),repeat=len(job.order)):
        if job.collective and not any(bits):
            continue
        first=dict(zip(job.head,bits))
        if job.collective:
            # Prefix booleans encode release, not an unpublished final rank.
            first=dict.fromkeys(job.head,False)
        available=tuple(choices(job,first,start.at,profile.stops))
        answer=dict(zip(job.tail,bits[job.cut:]))
        if job.collective:
            # Unlike an ordinary predicate the last answer releases ALL ties.
            answer=dict(zip(job.order,bits))
        outcomes={}
        for edit in available:
            result=evaluate(job,profile,first,edit,answer,lead=lead,restore=restore)
            outcomes[edit.kind]=min(outcomes.get(edit.kind,720.),result.now)
            outcomes[edit.label]=result.now
        yield "".join("1" if b else "0" for b in bits),tuple(first.values()),outcomes


def compare(study,width,cut,phase,*,lead="G",restore=True):
    scene,early,collective=study
    job=Job(SIX,cut,width,early,collective)
    cases=list(complete_sets(job,calendar(scene,phase),lead,restore))
    by_seen=defaultdict(list)
    static={}
    for name in KINDS:
        # Fixed programs take the largest legal prefix of the selected type.
        def value(v):
            if name in ("separate","combine"):
                a=[x for x in v if x.startswith(name+"-")]
                return v[max(a)] if a else v["W"]
            return v.get(name,v["W"])
        static[name]=mean(value(v) for _,_,v in cases)
    for mask,seen,table in cases:
        by_seen[seen].append(table)
    ability=0.
    common=0.
    uses=defaultdict(int)
    for state,rows in by_seen.items():
        if any(set(r)!=set(rows[0]) for r in rows):
            raise ValueError("A future result changed the present candidate set")
        # Kind fees do not select the cheapest number of early reads in
        # hindsight. Only fully specified causal programs enter this bound.
        acts=[x for x in rows[0] if x not in ("separate","combine")]
        prices={k:mean(r[k] for r in rows) for k in acts}
        best=min(acts,key=prices.get)
        uses[best]+=len(rows)
        ability+=len(rows)*prices[best]
        common+=len(rows)*min(prices[k] for k in acts if not k.startswith("combine"))
    scale=len(cases)
    minimal=mean(min(v.values()) for _,_,v in cases)
    fixed=min(static.values())
    return dict(scene=scene,early=early,collective=collective,width=width,cut=cut,clock=phase,
               cases=scale,**static,fixed=fixed,with_prefix=ability/scale,no_mix=common/scale,
               future=minimal,headroom=fixed-ability/scale,hidden=ability/scale-minimal,
               chosen=" ".join(k+"="+str(v) for k,v in sorted(uses.items())))


def summary(details):
    for s,e,c in STUDIES:
        for width in (3,4):
            group=[r for r in details if (r["scene"],r["early"],r["collective"],r["width"])==(s,e,c,width)]
            groups={i:[r for r in group if r["cut"]==i] for i in sorted({r["cut"] for r in group})}
            fixed=min((mean(r[k] for r in rows),i,k) for i,rows in groups.items() for k in KINDS)
            aware=min((mean(r["with_prefix"] for r in rows),i) for i,rows in groups.items())
            known=mean(min(v["with_prefix"] for v in group if v["clock"]==t) for t in PHASES)
            yield dict(scene=s,early=e,collective=c,width=width,fixed=fixed[0],cut=fixed[1],arm=fixed[2],
                 prefix=aware[0],best_cut=aware[1],knows_clock=known,gain=fixed[0]-aware[0],
                 compare_wait=min(mean(r["W"] for r in subset) for subset in groups.values()))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    a=p.parse_args()
    save(a.prefix,"BODY",(v for s in SCENES for v in geometry(s)))
    rows=[compare(s,w,k,t) for s in STUDIES for w in (3,4) for k in range(6-w,w+1) for t in PHASES]
    save(a.prefix,"BOUNDS",rows)
    save(a.prefix,"LIMIT",summary(rows))
    print("Cells",len(rows),"positive conditional range",max(v["headroom"] for v in rows))
