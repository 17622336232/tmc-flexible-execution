"""Test one late opportunity against the price of buying earlier feedback.

Conditional and perfect-information figures are evaluator-only bounds. There
is no deployable controller, image request, seed or task answer in this file.
"""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import mean

from research.flexed_v8.capacity_cost import RowClock,Route,Service,return_path
from research.flexed_v8.history import digest
from research.flexed_v8.inspection import stations
from research.flexed_v8.mobile import resolve_station
from scripts.flexed_v8_design_support import design
from scripts.flexed_v8_dual_support import samples
from scripts.flexed_v8_handoff_clocks import augmented
from scripts.flexed_v8_stage_control import PHASES
from scripts.flexed_v8_field_protocol import study,controls
from scripts.flexed_v8_program_control import entry
from scripts.flexed_v8_context_measure import save

LOCK="4f8d658fcbf2f3f9141e36f909cb73dd0dcd6644f6972b0399ca46e6c41bf928"
S=("S1","S2","S3","S4")


@lru_cache(None)
def archive():
    return tuple(augmented())


def source(n):
    cfg=study(n)
    spec=controls(cfg)["inspection"]
    scene=cfg["transfer"]["scene"]
    message=entry(n,"flexed",protocol=study)
    work=message.get("work") or {}
    first=message["action"]
    dest=resolve_station(first["goal"],stations(scene,4))
    if (first["type"]!="move" or not dest or not dest.startswith("S") or work.get("finish")!="H" or
            work.get("coverage") not in ("one","all") or set(work)-{"finish","coverage","detail_if","keep_if"}):
        raise ValueError("Unbound offer")
    kind=("named" if getattr(spec,"single_target",False) else
          "collective" if spec.collective else "independent" if getattr(spec,"pair_sources",False) else
          "local" if getattr(spec,"precollect",False) else "other")
    if kind in ("independent","local") and dest!="S1":
        raise ValueError("Different first commitment")
    return scene,kind,dest


def observed_clock(data,scene,profile):
    subset=[r for r in data if r["scene"]==scene and r["layouts"]>=4]
    legs={(r["source"],r["target"]):r["median_s"] for r in subset if r["kind"]=="move"}
    photos={r["source"]:r["median_s"] for r in subset if r["kind"]=="photo"}
    stops=frozenset((r["source"],r["target"]) for r in subset if r["kind"]=="move" and not r["indirect"])
    s,w,b,x=PHASES[profile]
    services={("S",1):Service(s,w),("D",1):Service(s,w),("S",4):Service(b,x)}
    return RowClock(legs,stops,photos,services,setup=0.,fee=.04)


def start(clock,at,shot):
    r=Route(clock)
    r.at,r.now,r.shot=at,0.,shot
    return r


def end(clock,single,action,last):
    """After S1 shutter. Logically the result is emitted only AFTER read."""
    if action not in ("W","P","G") or not single and action=="G" or type(last) is not bool:
        raise ValueError("Missing authorization for third fixture")
    r=start(clock,S[0],True)
    go={"W":"","P":"D4","G":"D3"}[action]
    if single:
        for a,b in zip(S,S[1:]):
            r.read((a,),b)
    # The decision cannot distinguish the two values of last.
    moved=r.read(S[-1:] if single else S,go)
    todo=["D4","D3"] if last else ["D3"]
    # D3 is certain in this intervention even when it is released
    # by a four-photo observation only after the response.
    return return_path(r,"S4",todo,1,go if moved else "",required=set(S)|set(todo))


def side(clock,first,advance,hit):
    if first not in ("S4","D4") or type(hit) is not bool:
        raise ValueError("No registered orientation")
    second="S4" if first=="D4" else "D4"
    r=start(clock,"S3",True)
    moved=r.read((first,),second if advance else "")
    if hit:
        r.read((second,))
    r.visit("H",False)
    if len(r.sequence)!=1+int(hit):
        raise ValueError("Dropped the opposite source")
    return r.now


def branches(scenes,population):
    for phase in PHASES:
        for n,(scene,kind,dest) in scenes.items():
            dist=population[n]
            relevant=kind in ("local","independent")
            tails=Counter(m[-1]=="1" for m in dist if relevant and m.startswith("001"))
            mass=sum(tails.values())/len(dist)
            out=dict(profile=phase,task=n,family=kind,start=dest,weight=mass)
            c=observed_clock(archive(),scene,phase)
            def value(single,arm):
                return {x:end(c,single,arm,x).now for x in (False,True)}
            def expectation(pair):
                return sum(w*pair[b] for b,w in tails.items())/sum(tails.values()) if mass else None
            earlier={k:value(True,k) for k in "WPG"} if relevant else {}
            joint={k:value(False,k) for k in "WP"} if relevant else {}
            ideal={b:min(v[b] for v in earlier.values()) for b in (False,True)} if mass else {}
            alone={k:expectation(v) for k,v in earlier.items()}
            together={k:expectation(v) for k,v in joint.items()}
            cost=min(alone.values()) if mass else None
            def better(a,b):
                return max(0.,a-b)*mass if mass else 0.
            yield dict(out,**{k:alone.get(k) for k in "WPG"},batch_wait=together.get("W"),
                 batch_early=together.get("P"),early_choice=min(alone,key=alone.get) if mass else "",
                 vs_P=better(alone.get("P"),cost),vs_group_P=better(together.get("P"),cost),
                 vs_group_best=better(min(together.values()) if mass else None,cost),
                 perfect_vs_P=better(alone.get("P"),expectation(ideal)),
                 worse_if_last=earlier["G"][True]-earlier["P"][True] if mass else None)


def compatible(rows):
    """All compatible empirical frequency pairs given a 000 front prefix."""
    possibilities={(0,0,0)}
    for row in rows:
        if any(row.get(k) is True for k in S[:3]):
            continue
        if not all(v is False or v is True for v in row.values()):
            raise ValueError("A missing reading cannot be coded as a result")
        include={(1,a,b) for a,b in product((0,1),repeat=2)
                 if a==row.get("S4",a) and b==row.get("D4",b)}
        if set(S[:3])-set(row):
            include.add((0,0,0))
        possibilities={(i+x,j+y,k+z) for i,j,k in possibilities for x,y,z in include}
    if any(i==0 for i,_,_ in possibilities):
        raise ValueError("No comparable prefix")
    return sorted(possibilities)


def orientation(rows):
    possible=compatible(rows)
    for phase in PHASES:
        clock=observed_clock(archive(),"campus",phase)
        costs={k+str(int(a)):[side(clock,k+"4",a,b) for b in (False,True)]
               for k,a in product("SD",(False,True))}
        def select(k,z):
            return min(x+(y-x)*z for name,(x,y) in costs.items() if name[0]==k)
        low,high=0.,1.
        for i in range(50):
            m=.5*(low+high)
            if select("D",m)<select("S",.25):
                low=m
            else:
                high=m
        shift=[select("S",p/i)-select("D",q/i) for i,p,q in possible]
        yield dict(profile=phase,possible=len(possible),least_support=min(i for i,p,q in possible),
            most_support=max(i for i,p,q in possible),range_low=min(shift),range_high=max(shift),
            **{k+"_"+str(last):v[last] for k,v in costs.items() for last in (0,1)},
            front=select("S",.25),side=select("D",.5),threshold=(low+high)*.5)


def summarize(rows):
    for phase in PHASES:
        a=[r for r in rows if r["profile"]==phase]
        if len(a)!=7:
            raise ValueError("Missing comparator")
        yield dict(profile=phase,**{k:mean(r[k] for r in a) for k in
               ("weight","vs_P","vs_group_P","vs_group_best","perfect_vs_P")})


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("prefix",type=Path)
    path=parser.parse_args().prefix
    if digest(Path("docs/FLEXED_V8_LATE_BRANCH_PROTOCOL.md"))!=LOCK:
        raise ValueError("Different branch protocol")
    scenes={k:source(k) for k in range(81,88)}
    rows=list(branches(scenes,design()))
    check=list(orientation(list(samples())))
    table=list(summarize(rows))
    save(path,"BRANCH",rows)
    save(path,"BOUNDS",table)
    save(path,"SIDE",check)
    for r in table:
        print(r)
    print(check[1])
