"""Independent physical work enumeration for the registered two-read prefixes."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from math import sqrt
from pathlib import Path
from scripts.flexed_v8_custody_control import setup,CASES,visible,root,controls,live,read,lines
from scripts.flexed_v8_retained_record import history,save
from research.flexed_v8.paired_choice import Window
from research.flexed_v8.conditional_choice import Prefix,reserve


def hops(g,x,y):
    """Enumerate the potential prior S positions within the platform bound."""
    def norm(a):
        return sqrt(sum((g[a][c]-g[y][c])**2 for c in ("x","y","z")))
    if x==y:
        return 0
    return 1+len([k for k in g if k.startswith("S") and k!=x and k!=y
                       and norm(k)+.5<=norm(x)+.21])


def reference(g,opt,head,work,spare,*,preserve=True):
    """Independent counts of all spent, returned and unfinished work.

    No controller scheduling or resource-check subroutine is called here.
    This is a check of the published finite calendar, not a physics guarantee.
    """
    load=[]
    for end in range(len(head)+1):
        visits=head[:end]
        state="S4"
        legs=0
        for i,target in enumerate(visits):
            legs+=hops(g,state,target) if i else 1
            state=target
        load.append((legs+hops(g,state,"S4"),len(visits)+spare,1+spare))
        for demands in work:
            todo=list(demands)
            if preserve and todo and todo[0] in visits[:-1]:
                todo.pop(0)
            route=[state]+todo
            travel=sum(hops(g,a,b) for a,b in zip(route,route[1:]))
            load.append((legs+travel,len(visits)+len(todo)+spare,len(demands)+1+spare))
    def account(x):
        trips,shots,sends=x
        motion=trips*opt["move_bound"]+opt["home_bound"]
        delay=sends*opt["service_bound"]+shots*opt["photo_bound"]
        reserve=(trips+shots+2*sends+2)*opt["check_bound"]
        return (motion+delay+reserve,motion,sends)
    return tuple(map(max,zip(*(account(v) for v in load))))


def reconstruct(n,row):
    cfg,_,_,_=setup(n)
    rules=(controls if n<81 else live.controls)(cfg)["policy"]
    path=root(n)/"flexed"
    goals=lines(path/"private/flight/flight.jsonl")[0]["goals"]
    t=next(q for q in lines(path/"private/robot/scheduler.jsonl")
           if q.get("stage")=="pending" and q.get("at")=="S4")
    v=t["incumbent"]
    pending=["D"+str(i+1) for i,c in enumerate(visible(n)) if c=="1"]
    goal=next(k for k in v["follow"] if k in pending)
    option=row["choice"]
    mode=option.split("-")[0]
    head={"W":(),"P":("D4",),"G":(goal,),"P+G":("D4",goal)}[mode]
    sequence=list(v["follow"])
    if option.endswith("-known") or mode.startswith("P") and rules.get("reopen_local"):
        k=head[0]
        sequence.remove(k)
        sequence.insert(0,k)
    active=[tuple(k for k in sequence if k in pending or admit and k=="D4") for admit in (False,True)]
    return goals,rules,head,active


def constraints():
    _,_,raw=history()
    for rec in raw:
        n=rec["group"]
        g,opt,head,active=reconstruct(n,rec)
        a=reference(g,opt,head,active,2)
        original=tuple(rec[k] for k in ("seconds","motion","sends"))
        if a!=original:
            raise ValueError(("Prior geometry or schedule differs",n,rec["choice"],a,original))
        for spare in (1,2):
            independent={k for r in active for k in r}
            together=reference(g,opt,head,active,spare)
            parts=[reference(g,opt,head,[(),(k,)],spare) for k in independent]
            single=tuple(map(max,zip(*parts)))
            lost=reference(g,opt,head,active,spare,preserve=False)
            envelope=tuple(map(max,zip(together,lost)))
            steps={tuple((k,) for k in ["S4",*route]) for route in active}
            plan=Prefix(rec["choice"].split("-")[0],head,True)
            for j,label in enumerate(("seconds","motion","sends")):
                for delta in (-1,0,1):
                    budget=list((720,240,14))
                    budget[j]=together[j]+delta
                    solo=all(a<=b for a,b in zip(single,budget))
                    joint=all(a<=b for a,b in zip(together,budget))
                    both=all(a<=b for a,b in zip(envelope,budget))
                    actual=reserve(steps,Window("S4",*budget,True,spare==2),g,opt,plan)
                    if actual["ok"]!=joint:
                        raise ValueError("Envelope not enforced by executor")
                    secure=reserve(steps,Window("S4",*budget,True,spare==2),g,
                                   dict(opt,cover_custody_loss=True),plan)
                    if secure["ok"]!=both or tuple(secure[k] for k in ("seconds","motion","sends"))!=envelope:
                        raise ValueError("Reacquisition pressure not preserved")
                    yield dict(group=n,choice=rec["choice"],repair=spare==2,dimension=label,
                         value=budget[j],offset=delta,individual=single[j],joint=together[j],
                         lost=lost[j],individual_ok=solo,joint_ok=joint,two_paths_ok=both,
                         missed=solo and not joint,at_risk=joint and not both,
                         admitted_after=secure["ok"],branches=secure["custody_branches"])


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("prefix",type=Path)
    opt=parser.parse_args()
    table=list(constraints())
    save(opt.prefix,"SCAN",table)
    print(len(table),Counter(r["dimension"] for r in table if r["missed"]),
                     Counter(r["dimension"] for r in table if r["at_risk"]))
