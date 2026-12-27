"""Replay a conditional two-visit offer through the real launch gate, never a model."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from unittest.mock import patch
import json

from research.flexed_v8 import material_execution as work
from research.flexed_v8.pending_slot import EventBounds
from research.flexed_v8.paired_choice import steps
from scripts.flexed_v8_integrated_trials import trial,jobs,Camera,GROUPS,digest,lines
from scripts.flexed_v8_receipt_harness import Charge

LOCK="32dd41f295fec56d79a5da1665a3285ef5b18f0bfd75d9d15d80730f53b8b62a"
BOUND=EventBounds(9.,6.,48.)
# (First movement, shutter cost, remaining service after writing)
FIXED={"shutter-close":(4.,1.,5.04),"second-priced":(4.,1.,5.06),
       "departed":(4.,1.,5.1),"long":(4.,1.,14.),"debit":(9.,1.,18.)}
TACTICS=("recorded","refused",*FIXED)


class Priced(Exception):
    pass


def conditions():
    if digest(Path("docs/FLEXED_V8_SECOND_COMMIT.md"))!=LOCK:
        raise ValueError("Changed admission")
    visible=set()
    for job in jobs():
        n,m,f,t,arm=job
        if n not in (82,83) or t!="long" or arm!="flexed" or (n,m[0]) in visible:
            continue
        visible.add((n,m[0]))
        for tag in TACTICS:
            yield job,tag


def install(stack,robot,tag,log):
    flight=robot.flight
    flight.event_bounds=BOUND
    sensor=Camera.slot
    action=flight.action_clock
    launch=robot.single_leg
    def gate(k):
        ok=launch(k)
        if tag=="refused" and flight.active=="D1" and k=="S2":
            log["map_blocked"]=True
            return False
        return ok
    def clock(kind,a,b):
        elapsed=action(kind,a,b)
        if tag in FIXED and a=="S1" and b=="D1" and kind=="move":
            elapsed=FIXED[tag][0]
        if tag in FIXED and a=="D1" and kind=="photo":
            elapsed=FIXED[tag][1]
        cap=6 if kind=="photo" else 22 if b=="H" else 9*steps(flight.goals,a,b)
        if elapsed<0 or elapsed>cap:
            raise ValueError("Event clock not covered")
        return elapsed
    def slot(cam):
        if tag in FIXED and cam.calls==2:
            old=cam.periods
            try:
                cam.periods=(1.+FIXED[tag][2],1.)+old[2:]
                until=sensor(cam)
            finally:
                cam.periods=old
        else:
            until=sensor(cam)
        if not cam.env.now<=until<=cam.env.now+BOUND.service:
            raise ValueError("Service exceeded the specified envelope")
        return until
    if tag in FIXED:
        post=Charge.post
        def debit(c,k,value):
            # Reserve the full on-device allowance in these deadline probes.
            if k=="pending" and flight.active in ("S1","D1"):
                with patch.object(c,"fixed_ms",40.):
                    return post(c,k,value)
            return post(c,k,value)
        stack.enter_context(patch.object(Charge,"post",debit))
    stack.enter_context(patch.object(robot,"single_leg",gate))
    stack.enter_context(patch.object(flight,"action_clock",clock))
    stack.enter_context(patch.object(Camera,"slot",slot))


def episode(job,tag,bounded=True):
    notes=dict(case=tag,limited=bounded)
    chosen=[]
    physical=[]
    original=work.select
    def setup(stack,robot):
        if bounded:
            install(stack,robot,tag,notes)
        observe=robot.log
        def event(kind,**fields):
            if fields.get("step")==2 and kind in ("advance","advance-photo","advance-withdrawn","selection"):
                physical.append(dict(kind=kind,site=fields.get("site"),select=fields.get("selected"),
                                     cause=fields.get("why"),stamp=robot.flight.now,
                                     release=fields.get("local_write")))
            return observe(kind,**fields)
        def pick(p,f,l,window,s,c,o,age,allowed,*,stored=(),until=None,remote=None):
            q=original(p,f,l,window,s,c,o,age,allowed,stored=stored,until=until,remote=remote)
            if f or tag!="estimate" and window.at not in (p.order[0],"D"+p.order[0][1:]):
                return q
            key="G" if stored else "P+G"
            proof=q["checks"].get(key) or {}
            mark=dict(at=window.at,before=window.seconds,quoted=q["selected"],proven=bool(proof.get("ok")),
                reason=q["why"],proof=proof.get("reason"),sends=proof.get("sends"),
                time=proof.get("seconds"),motion=proof.get("motion"),slot=proof.get("slot_until"),
                forecast=q.get("scores",{}).get(key,{}).get("excluded"),
                second=q.get("after_local",{}).get("why"))
            chosen.append(mark)
            if tag=="estimate":
                raise Priced
            if not proof.get("ok") or key not in q["alternatives"]:
                return dict(q,selected="W",why="control-no-certificate",pivot=None)
            if not q["checks"].get("W",{}).get("ok"):
                raise ValueError("No continued authority")
            # Use the offer list and a fresh feasibility proof on BOTH
            # entries. The hypothesis does not grant the second departure.
            first="D"+p.order[0][1:]
            visits=(p.order[1],) if stored else (first,p.order[1])
            if stored and tuple(stored)!=(first,) or not set(visits)<=set(allowed):
                raise ValueError("Different forward path")
            return dict(q,selected=key,why="control-certified-offer",pivot=None,target=visits[0],
                   proof=proof,delayed=l,visits=visits,return_order=())
        stack.enter_context(patch.object(work,"select",pick))
        stack.enter_context(patch.object(robot,"log",event))
    try:
        value=trial(job,None,observe=setup)
    except Priced:
        if len(chosen)!=1:
            raise ValueError("No first decision")
        return dict(notes,task=job[0],**chosen[0])
    if tag=="estimate":
        raise ValueError("Lost first decision")
    return dict(value,diagnostic=notes,actual=physical,quotes=chosen)


def plan():
    for n in GROUPS:
        base=next(v for v in jobs() if v[0]==n and v[-1]=="flexed" and v[3]=="ordinary")
        for flag in (False,True):
            yield base,"estimate",flag
    for task,name in conditions():
        yield task,name,True


def run(path,resume):
    agenda=list(plan())
    old=lines(path) if resume else []
    if ([v["index"] for v in old]!=list(range(len(old))) or len(old)>len(agenda)
            or any(r["task"]!=j[0] or r.get("diagnostic",r)["case"]!=t or
               r.get("diagnostic",r)["limited"]!=b for r,(j,t,b) in zip(old,agenda))):
        raise ValueError("Changed trial prefix")
    if len(old)<len(agenda):
        with path.open("a" if resume else "x") as out:
            for i,item in enumerate(agenda[len(old):],len(old)):
                result=episode(*item)
                print(json.dumps(dict(result,index=i),allow_nan=False),file=out,flush=True)
    records=lines(path)
    print(digest(path),len(records),Counter(r.get("reason") for r in records if r.get("complete") is False))


STUDY="0e093ab462a0ef5daa4659787665c2a3bfbb6cd9314ca1c1ddf924f95db4c6f1"


def summary(path,prefix):
    from scripts.flexed_v8_context_measure import save
    if digest(path)!=STUDY:
        raise ValueError("Changed appointment record")
    data=lines(path)
    base=[]
    controls=[]
    jobs=list(plan())
    if len(jobs)!=len(data):
        raise ValueError("Incomplete experiment")
    for (job,case,enabled),v in zip(jobs,data):
        if job[0]!=v["task"] or v.get("diagnostic",v)["case"]!=case:
            raise ValueError("Wrong role or opening")
        if case=="estimate":
            base.append({k:val for k,val in v.items() if k not in ("index","slot")})
            continue
        marks=v["quotes"]
        q=marks[0]
        second=marks[1] if len(marks)>1 else {}
        flown=[w for w in v["actual"] if w["kind"]=="advance"]
        images=[w["site"] for w in v["actual"] if w["kind"]=="advance-photo"]
        expected=case in ("departed","long","recorded")
        if (not enabled or not v["reviewed"] or not v["complete"] or v["missing"] or v["thin"]
            or v["clipped"] or v["actual_requests"] or v["legs"][-1]!="H" or q["time"]!=700.
            or len(marks)!=1+(case!="shutter-close") or len(flown)!=1+expected
            or images!=["D1"]+["S2"]*(case=="long") or flown[0]["site"]!="D1"
            or expected and (flown[1]["site"]!="S2" or flown[1]["stamp"]>=q["slot"]
                or flown[0]["release"]!=flown[1]["release"] or not second["proven"])
            or bool(v["diagnostic"].get("map_blocked"))!=(case=="refused")
            or v["used"]!=int(job[1][0]) or v["timely"]!=int(job[1][0]=="1" and case!="shutter-close")
            or bool(second) and (second["time"]!=699.5 or second["proven"]==(case=="debit"))):
            raise ValueError("Failed control")
        controls.append(dict(task=v["task"],case=case,release=job[1][0],choice=q["quoted"],
             first_proof_s=q["time"],balance_s=second.get("before"),after_s=second.get("time"),
             second_choice=second.get("quoted"),proof=second.get("proven"),
             flight=len(flown)==2,photos=len(images),
             departure_offset_s=flown[1]["stamp"]-flown[0]["release"] if expected else None,
             **{k:v[k] for k in ("calls","travel","shots","elapsed","wait",
                                "timely","used","complete","cpu_ms","peak_ms")}))
    save(prefix,"QUOTES",base)
    save(prefix,"STOPS",controls)
    print(len(base),len(controls),"max quote ms",max(q["peak_ms"] for q in controls))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("path",type=Path)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--read",type=Path)
    args=parser.parse_args()
    if args.read:
        summary(args.path,args.read)
    else:
        run(args.path,args.resume)
