"""Run counterexamples with real request/flight bindings or labelled synthetic replies.

A plain historical attachment can be answered voluntarily. Never treat it as
a second requested field, or missing it as a failed replacement request.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_loop_contrast import Rejoin
from scripts.flexed_v8_prefix_clock import branch
from scripts.flexed_v8_pending_coverage import scan
from research.flexed_v8.history import digest
from scripts.flexed_v8_sweep_lab import trial,Respond,record,control
from scripts.flexed_v8_attached_controls import Camera
from research.flexed_v8.referee import read

def movement(h,p,first=3,mode="both",guard=True,*,extra=(),delay=.046,exclude=()):
    main,prev,current,sent=["D"+str(j) for j in range(first,first+4)]
    if first not in (1,2,3):
        raise ValueError("Unsupported control")
    class Actor(Respond):
        def __init__(self,*a,**kwargs):
            super().__init__(*a,**kwargs)
            self.scope.update(on_order="any_released",on_pair="released_pair",on_pair_leg="released_leg")
            self.found=False
        def request(self,prompt,data,images):
            here=data["geometry"]["station"]
            self.delay=delay if here in (prev,current) else 0.
            ans=super().request(prompt,data,images)
            if here=="S6" and main not in self.done:
                ans["action"]=dict(type="move",goal=main,immediate=True)
            if here==main and prev not in self.done:
                ans["action"]=dict(type="move",goal=prev)
            if here==prev and current not in self.done:
                ans["action"]=dict(type="move",goal=current)
                if mode=="withdraw":
                    ans["work"]=dict(self.scope,on_pair="cancel")
            if here==current and not self.found and not data.get("pending_details") and sent not in self.done:
                for name in control.shown_ids(data)[:-1]:
                    pic=read(self.directory/(name+".json"))
                    if pic["key"]!=sent:
                        continue
                    self.found=True
                    if mode in ("both","different"):
                        from hashlib import sha256
                        if pic["sha256"]!=sha256(images[control.shown_ids(data).index(name)]["data"]).hexdigest():
                            raise ValueError("Wrong attachment")
                        if self.done.get("S"+sent[1:]) is not True or pic["exposure"] in self.observed:
                            raise ValueError("Unauthorized or stale observation")
                        self.observed.add(pic["exposure"])
                        self.done[sent]="ID-4"+sent[1:]
                        self.issued[-1].append(sent)
                        ans["records"].append(record(sent,self.done[sent],name))
                        jobs=["D"+str(j) for j in range(first-1,0,-1) if "D"+str(j) not in self.done and self.done.get("S"+str(j)) is True]
                        if mode=="different":
                            jobs.reverse()
                        ans["action"]=dict(type="move",goal=jobs[0] if jobs else "H")
                    elif mode=="urgent":
                        ans["action"]=dict(type="move",goal=sent,immediate=True)
                    elif mode=="ignore":
                        ans["action"]=dict(type="move",goal=sent)
            return ans
    mask=tuple(i<=first+3 and i not in exclude for i in range(1,7))
    q=trial(h,bits=mask,actor_type=Actor,flight_type=Camera,missed=extra,**dict(p,pause_shown=guard))
    return dict(first=first,case=mode,guard=guard,complete=q["complete"],visits=q["order"],
                heard=q["questions"],sent=q["dispatches"],later=q["later"],fields=q["records"],
                stops=q["order"].count(sent),target=sent,
                paused=[e for e in q["packet_events"] if e.get("why")=="already-shown-unresolved"],
                planned=q["advances"],max_ms=max(q["checks"] or [0.]))


def sampled(group,source,policy):
    """Document the very first divergence. No input after it is supported."""
    ep=BASE/group/source
    requests=[]
    log=[]
    initial=Rejoin.move
    append=control.RowRobot.log
    def motion(obj,name,**kw):
        requests.append(dict(current=obj.active,to=name,after=obj.account.calls,position=obj.step))
        return initial(obj,name,**kw)
    def journal(robot,event,**kw):
        if event in ("selection","receipt","released-order"):
            log.append(dict(event=event,**kw))
        append(robot,event,**kw)
    with patch.object(Rejoin,"move",motion),patch.object(control.RowRobot,"log",journal):
        replay=branch(ep,"flexed",settings=policy)
    n=replay["calls"]
    visits=[v for v in requests if v["after"]==n]
    proposals=[v for v in log if v["event"]=="selection" and v.get("pending_source")]
    valid=[dict(call=v["call"],accepted=v["accepted"],remaining=v["remaining"])
           for v in log if v["event"]=="receipt"]
    if not replay["supported"] and len(valid)>n:
        raise ValueError("Received answer after an unmatched question")
    for paused in proposals:
        q=paused["step"]
        if q>n or not paused["proof"]["ok"] or paused["selected"]!="wait":
            raise ValueError("No supported hold")
        if paused["pending_source"]["site"] not in valid[q-2]["remaining"]:
            raise ValueError("No outstanding earlier evidence")
    return dict(replay=replay,receipts=valid,paused=proposals,next_attempt=visits[0] if visits else None)


def controls(root):
    reg=read(root/"registration.json")
    cfg=reg["config"]
    file=Path(cfg["history"])
    if digest(file)!=reg["files"][str(file)]:
        raise ValueError("Prior changed")
    p=cfg["policy"]
    h=read(file)
    simulated=[]
    for first,exclude in ((2,()),(3,()),(3,(1,)),(3,(1,2))):
        for mode in ("both","ignore","urgent","withdraw","different"):
            for enabled in (False,True):
                outcome=movement(h,p,first,mode,enabled,exclude=exclude)
                outcome.update(excluded=list(exclude))
                simulated.append(outcome)
    groups=["row-dev%02d"%n for n in range(1,21)]+["row-pressure%02d"%n for n in range(1,6)]
    prior=Counter()
    shown=[]
    for label in groups:
        group=BASE/label
        for arm in read(group/"registration.json")["config"]["order"]:
            ep=group/arm
            if not (ep/"digests.json").exists():
                if label!="row-dev01" or ep.exists():
                    raise ValueError("Missing signed history")
                continue
            n,hits=scan(ep)
            prior.update(n)
            shown.extend(v for v in hits if v["target"].startswith("D"))
    variants=[sampled(root.name,"flexed",dict(measured_approach=clock,pause_shown=pause))
              for clock,pause in ((False,False),(False,True),(True,False),(True,True))]
    donors=[sampled(root.name,arm,dict(measured_approach=True,pause_shown=True))
            for arm in ("fixed-separate","without-history")]
    return dict(program=digest(Path(__file__)),registration=digest(root/"registration.json"),
               prior_counts=dict(prior),seen_onsite=shown,variants=variants,other_tapes=donors,synthetic=simulated,
               scope="Sealed matching prefixes only. Controls with synthetic answers are not online calls. "
                     "Removing a flight during a request can delay a later recheck.")


if __name__=="__main__":
    arg=ArgumentParser()
    arg.add_argument("--out",type=Path,required=True)
    args=arg.parse_args()
    data=controls(BASE/"row-pressure05")
    write(args.out,data)
    print(data["prior_counts"])
    print(Counter((v["guard"],v["complete"],bool(v["paused"])) for v in data["synthetic"]))
    for q in data["variants"]+data["other_tapes"]:
        v=q["replay"]
        print(v["original"],v["policy_changes"],v["supported"],v["calls"],q["next_attempt"])
