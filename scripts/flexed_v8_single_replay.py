"""Recover exact decisions without asking for or simulating a new observation."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter

from research.flexed_v8.conditional_choice import select,role,post_write
from research.flexed_v8.dual_sensor import opposite
from research.flexed_v8.mobile import Costs
from research.flexed_v8.paired_choice import Plan,Window
from research.flexed_v8.single_pressure import bind,opinion,identity,supported
from scripts.flexed_v8_choice_history import records,lines
from scripts.flexed_v8_live_slots import snapshots,sources,controls
from scripts.flexed_v8_stage_bank import TEMPLATES,trial,controls as established,instruction
from scripts.flexed_v8_mixed_results import save


def instruments():
    mapping={}
    for _,item in TEMPLATES:
        schema=established(trial(item))["inspection"]
        if getattr(schema,"single_target",False):
            continue
        name=schema.name("S1")
        sig=instruction(schema)
        if mapping.setdefault(name,sig)!=sig:
            raise ValueError("Ambiguous primary instruction hash")
    return mapping


def history(h,b,cfg,schema):
    panel=bind(b,schema,instruments(),cfg["model"],cfg["effort"])
    return dict(h,exact_primary=panel)


def movement(costs,events,stop):
    origin="H"
    motion=0.
    active=None
    seen=set()
    for event in events:
        if event["t"]>stop:
            break
        tag=event["event"]
        if tag in ("move_start","camera_start"):
            if active:
                raise ValueError("Overlapping actions")
            active=event
        elif tag in ("move_end","camera_end"):
            if (not active or event["key"]!=active["key"]
                    or tag.replace("_end","_start")!=active["event"]):
                raise ValueError("Changed physical interval")
            t=event["t"]-active["t"]
            if tag=="move_end":
                costs.update(origin,event["key"],t)
                origin=event["key"]
                motion+=t
            else:
                if origin!=event["key"]:
                    raise ValueError("Changed camera viewpoint")
                seen.add(origin)
                costs.update(origin,origin,0.,t)
            active=None
    if active:
        raise ValueError("In-flight control outside an arrival")
    return motion,origin,seen


def recover(n,bank):
    folder,cfg,schema=records(n)
    where=folder/"flexed/private"
    f=lines(where/"flight/flight.jsonl")
    events=lines(where/"robot/scheduler.jsonl")
    calls=lines(where/"robot/model_calls.jsonl")
    spec,h,offer,_=sources(n,bank,None)
    if spec!=cfg or calls[0]["output"]!=offer or "after_survey" in offer["work"]:
        raise ValueError("Inconsistent initial plan")
    h=history(h,bank,cfg,schema)
    opt=controls(cfg)["policy"]
    accepted=set()
    for event in events:
        if event["event"]=="receipt":
            if event["conflict"] or event["violations"]:
                raise ValueError("A raw reply did not pass the receiver")
            accepted.update(event["accepted"])
        if event.get("stage")!="pending" or "incumbent" not in event:
            continue
        i=event["incumbent"]
        group=tuple(i["group"])
        known=i["visible"]
        if len(group)!=1 or set(i["order"])-set(known)!=set(group):
            continue
        if set(known)!=accepted or i["batch"] or i["combine"] or i["priority"] or i["immediate_follow"]:
            raise ValueError("Not the final isolated primary")
        if any(k not in i["order"] for k in known):
            raise ValueError("Different camera program")
        j=event["step"]
        now=calls[j-1]
        stamp=now["connection_phase_seconds"]["submitted"]
        if abs(event["setup_s"]-stamp)>1.e-6 or now["instructions_sha256"]!=identity(schema):
            raise ValueError("The signed question or local write changed")
        if event["age_from"] not in ("reservation","local-write"):
            raise ValueError("Unknown service origin")
        elapsed=event["elapsed"]
        age=elapsed-(stamp if event["age_from"]=="reservation" else 0.)
        at=now["dispatched_monotonic_seconds"]+stamp+age
        if age<0 or abs(event["t"]-event["compute_s"]-at)>.01:
            raise ValueError("Inconsistent decision clock")
        costs=Costs(f[0]["goals"],h)
        motion,here,seen=movement(costs,f,at)
        if (here!=group[0] or not set(i["order"])<=seen or here!=event["at"]
                or [v["view"] for v in now["input"]["question_photos"]]!=[here]):
            raise ValueError("A later exposure entered the state")
        p=Plan(tuple(i["order"]),tuple(i["follow"]),False,False,True,True,True,False,
               tuple(offer["work"].get("keep_if",{}).items()),f[0]["epoch"],
               gated=not getattr(schema,"pair_sources",False),follow_implicit=True,width_implicit=True)
        allowed={k for k in p.follow if getattr(schema,"pair_sources",False)
                 or known.get(opposite(k)) is True or (getattr(schema,"precollect",False)
                 and opposite(k) in seen and opposite(k) not in known)}
        w=Window(here,f[0]["until"]-at,cfg["motion_budget"]-motion,cfg["per_arm"]-j+1,True)
        if role(p,schema,group)!=event["field"] or p.next(known,i["delayed"])!=group:
            raise ValueError("The question no longer binds the current pose")
        first=select(p,known,i["delayed"],w,schema,costs,opt,elapsed,allowed)
        second=opinion(p,known,i["delayed"],w,schema,costs,opt,age,allowed,perf_counter()+1.)
        label="P-defer" if i["delayed"] else "P"
        def price(x):
            return x["scores"][label].get("gain_s")
        if (first["checks"]!=event["checks"] or second["checks"]!=first["checks"]
                or first["selected"]!=event["selected"] or abs(price(first)-price(event))>1.e-6
                or second["age_from"]!="local-write"):
            raise ValueError(("Recorded price or continuation changed",n,j))
        applies=supported(p,known,group,here,first)
        veto=applies and second["selected"]!=first["selected"]
        rows=h["exact_primary"].rows
        past=[v for v in h["two_views"] if v["n"]==1 and v["field"]==event["field"]]
        yield dict(task=n,step=j,raw_label=schema.name(here),clock=event["age_from"],submitted_s=stamp,
                   from_send=stamp+age,from_write=age,prior_n=len(past),exact_n=len(rows),
                   exact_failures=sum(v["status"]!="complete" for v in rows),
                   exact_layouts=second["blocks"],prior_p=price(first),exact_p=price(second),
                   prior=first["selected"],exact_only=second["selected"],
                   both="W" if veto else first["selected"],unchanged_permissions=True)


def recovered():
    bank=next(snapshots())[1]
    return [r for n in (82,85,86) for r in recover(n,bank)]


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    data=recovered()
    save(p.parse_args().prefix,"DECISIONS",data)
    print("Recovered",len(data),Counter((r["prior"],r["both"]) for r in data))
